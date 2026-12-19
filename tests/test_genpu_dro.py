"""Unit tests for the restored GenPU and spatio-temporal DRO implementation.

Run (from repo root):
    python -m pytest tests/test_genpu_dro.py
"""
import importlib.util
import pathlib
import sys
import types
from types import SimpleNamespace

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_subproject(subproject: str):
    """Load `src.models.genpu`, `src.models.stop`, and `src.engines.stop_engine` in isolation."""
    sub_root = ROOT / subproject
    for key in list(sys.modules):
        if key == "src" or key.startswith("src."):
            del sys.modules[key]
    sys.path.insert(0, str(sub_root))
    try:
        from src.models import genpu, stop
        from src.engines import stop_engine
        return genpu, stop, stop_engine
    finally:
        sys.path.remove(str(sub_root))


def test_genpu_mask_properties():
    genpu, _, _ = _load_subproject("LargeST")
    torch.manual_seed(0)
    N, K, M = 20, 4, 3
    mod = genpu.GenPU(num_nodes=N, num_cores=K, num_units=M, drop_ratio=0.2)
    assert mod.num_keep == 16  # 20% masked -> 16 kept (Eq. 13, Table 15)

    masks, g_tildes, log_probs = mod()
    assert len(masks) == M
    assert len(g_tildes) == M
    assert log_probs.shape == (M,)
    assert log_probs.requires_grad

    for G, gt in zip(masks, g_tildes):
        assert G.shape == (K, N)
        assert gt.shape == (N,)
        # Binary mask with exact l0 norm s
        assert torch.all((gt == 0) | (gt == 1))
        assert int(gt.sum().item()) == mod.num_keep
        # Eq. 10: entries strictly in {0, -inf} and replicated across all K ConAUs
        kept = gt > 0.5
        assert torch.all(G[:, kept] == 0.0)
        assert torch.all(torch.isneginf(G[:, ~kept]))


def test_genpu_exact_num_keep_and_edge_cases():
    genpu, _, _ = _load_subproject("KnowAir")
    g = genpu.GenPU(num_nodes=10, num_cores=2, num_units=2, num_keep=7)
    _, g_tildes, _ = g()
    for gt in g_tildes:
        assert int(gt.sum().item()) == 7

    with pytest.raises(ValueError):
        genpu.GenPU(num_nodes=10, num_cores=2, num_units=2, num_keep=0)
    with pytest.raises(ValueError):
        genpu.GenPU(num_nodes=10, num_cores=2, num_units=2, drop_ratio=1.0)


@pytest.mark.parametrize("subproject", ["KnowAir", "LargeST", "TrafficStream"])
def test_core_adaptive_masks_only_aggregation_and_forward_backward(subproject):
    genpu, stop_mod, _ = _load_subproject(subproject)
    torch.manual_seed(1)
    N, K, d, H = 12, 4, 16, 2
    if subproject == "TrafficStream":
        core = stop_mod.Core_Adaptive(d, d, d, core_num=K, head=H, nndropout=0.0).eval()
    else:
        core = stop_mod.Core_Adaptive(d, d, d, ssie_dim=None, core_num=K, head=H, nndropout=0.0).eval()

    x = torch.randn(2, 3, N, d, requires_grad=True)
    # Capture softmax tensors produced inside Core_Adaptive.forward (Eq. 11)
    seen = []
    orig_softmax = torch.softmax

    def spy_softmax(tensor, dim=-1):
        out = orig_softmax(tensor, dim=dim)
        seen.append((dim, out.detach()))
        return out

    torch.softmax = spy_softmax
    try:
        g_mod = genpu.GenPU(num_nodes=N, num_cores=K, num_units=1, drop_ratio=0.25)
        masks, g_tildes, _ = g_mod()
        G, gt = masks[0], g_tildes[0]
        y_masked = core(x, ssie=None, s_mask=G)
    finally:
        torch.softmax = orig_softmax

    assert y_masked.shape == x.shape
    assert torch.isfinite(y_masked).all()

    # First softmax is aggregation (dim=-1): masked nodes must receive exact 0 weight.
    agg_dim, agg_w = seen[0]
    diff_dim, diff_w = seen[1]
    assert agg_dim == -1 and diff_dim == -2
    masked_cols = gt < 0.5
    assert masked_cols.any()
    assert torch.all(agg_w[..., masked_cols] == 0.0)
    torch.testing.assert_close(agg_w.sum(dim=-1), torch.ones_like(agg_w.sum(dim=-1)))
    # Diffusion weights (ConAU -> node) remain untouched and sum to 1 over K.
    torch.testing.assert_close(diff_w.sum(dim=-2), torch.ones_like(diff_w.sum(dim=-2)))

    y_masked.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Unmasked (s_mask=None) produces exact same output as all-zero mask.
    y_none = core(x.detach(), ssie=None, s_mask=None)
    y_zero = core(x.detach(), ssie=None, s_mask=torch.zeros(K, N))
    torch.testing.assert_close(y_none, y_zero)


def test_dro_select_and_reinforce_direction():
    genpu, _, _ = _load_subproject("LargeST")
    losses = [torch.tensor(1.5, requires_grad=True), torch.tensor(3.2, requires_grad=True), torch.tensor(2.0, requires_grad=True)]
    idx, worst = genpu.dro_select(losses)
    assert idx == 1
    assert worst is losses[1]

    torch.manual_seed(2)
    mod = genpu.GenPU(num_nodes=8, num_cores=2, num_units=3, drop_ratio=0.25)
    masks, g_tildes, log_probs = mod()
    old_p = torch.softmax(mod.logits[1].detach(), dim=-1)
    loss_val = torch.tensor(5.0, requires_grad=True)
    g_loss = genpu.genpu_loss(log_probs[1], loss_val)
    g_loss.backward()
    # Non-worst units must receive zero gradient; worst unit performs ascent on log_p.
    assert mod.logits.grad[0].abs().sum().item() == 0.0
    assert mod.logits.grad[2].abs().sum().item() == 0.0
    opt = torch.optim.SGD(mod.parameters(), lr=0.1)
    opt.step()
    new_p = torch.softmax(mod.logits[1].detach(), dim=-1)
    kept = g_tildes[1] > 0.5
    # Gradient ascent increases total probability mass assigned to the worst-case kept nodes.
    assert new_p[kept].sum() > old_p[kept].sum()
    # Model loss tensor should stay detached from GenPU gradient path.
    assert loss_val.grad is None


class _DummyScaler:
    def inverse_transform(self, x):
        return x


class _DummyLoader:
    def __init__(self, batches):
        self._batches = batches

    def shuffle(self):
        pass

    def get_iterator(self):
        return iter(self._batches)


class _DummyLogger:
    def info(self, msg):
        pass


@pytest.mark.parametrize("device_name", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_engine_alternating_genpu_dro_and_eval_unmasked(device_name):
    genpu, stop_mod, eng_mod = _load_subproject("LargeST")
    from src.utils.metrics import masked_mae

    torch.manual_seed(3)
    device = torch.device(device_name)
    N, T, H, K, M = 10, 6, 4, 2, 3
    model_args = {"extra_type": 1, "same": 1, "hid_dim": 16, "horizon": H}
    base = stop_mod.MLP(
        input_dim=3, output_dim=1, seq_len=T, horizon=H,
        num_layer=1, model_dim=16, prompt_dim=8, tod_size=8, kernel_size=3,
    )
    model = stop_mod.STOP(
        input_dim=3, output_dim=1, seq_len=T, horizon=H,
        model_args=model_args, stmodel=base, dim=[32, 32], core=K, ssie_dim=None, head=2,
    ).to(device)
    s_mask = genpu.GenPU(num_nodes=N, num_cores=K, num_units=M, drop_ratio=0.2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    opt_s = torch.optim.Adam(s_mask.parameters(), lr=1e-2)

    X = torch.rand(2, T, N, 3) * 0.99
    Y = torch.rand(2, H, N, 1)
    # 2 batches per epoch so mask_patience=2 triggers on batch 2.
    loader = _DummyLoader([(X.numpy(), Y.numpy()), (X.numpy(), Y.numpy())])
    args = SimpleNamespace(
        lrate=1e-3, clip_grad_value=5.0, max_epochs=1, patience=5, mask_patience=2,
        alpha=0.8, beta=1.0, seed=0, years="2017", max_increase_ratio=0.3,
        c=1, core=K, head=2, bs=2, seq_len=T, horizon=H, tood=0, checkall=0,
    )
    engine = eng_mod.Engine(
        device=device, model=model, optimizer=opt, scheduler=None,
        s_mask=s_mask, optimizer_s=opt_s, scheduler_s=None,
        node_training=list(range(N)), node_test=list(range(N)), node_frechet=list(range(N)),
        node_sood_num=0, ssie=None,
        dataloader={"train_loader": loader, "val_loader": loader},
        scaler=[_DummyScaler()], sampler=None, loss_fn=masked_mae,
        log_dir=".", logger=_DummyLogger(), args=args,
    )

    init_logits = s_mask.logits.detach().clone()
    init_core = model.backcast.cores.detach().clone()
    # One call to train_batch runs 2 batches -> STOP updates twice, GenPU updates once on step 2.
    m_loss, m_mae, m_mape, m_rmse = engine.train_batch()
    assert m_loss > 0 and torch.isfinite(torch.tensor(m_loss))
    assert not torch.allclose(model.backcast.cores.detach(), init_core)
    assert not torch.allclose(s_mask.logits.detach(), init_logits)
    assert engine._mask_cnt == 0

    # Validation / test phase never calls s_mask (Algorithm 1).
    called = []
    orig_fwd = s_mask.forward
    s_mask.forward = lambda: (called.append(1), orig_fwd())[1]
    val_loss, *_ = engine.evaluate("val")
    assert len(called) == 0
    assert val_loss > 0 and torch.isfinite(torch.tensor(val_loss))
