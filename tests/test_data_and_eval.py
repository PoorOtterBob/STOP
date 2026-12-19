"""Tests for restored STOP data/dataset scripts and eval bug fixes."""
import importlib.util
import json
import pathlib
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_knowair_scaler_and_timestamp():
    sub = ROOT / "KnowAir"
    for k in list(sys.modules):
        if k == "src" or k.startswith("src."):
            del sys.modules[k]
    sys.path.insert(0, str(sub))
    try:
        from src.utils import dataset as ds
    finally:
        sys.path.remove(str(sub))

    scaler = ds.StandardScaler(mean=10.0, std=2.0)
    x = torch.tensor([10.0, 14.0])
    torch.testing.assert_close(scaler.inverse_transform(scaler.transform(x)), x)

    class _ArrowProp:
        timestamp = 123.5

    class _ArrowMethod:
        def timestamp(self):
            return 456.5

    assert ds._arrow_timestamp(_ArrowProp()) == 123.5
    assert ds._arrow_timestamp(_ArrowMethod()) == 456.5


@pytest.mark.parametrize("subproject", ["LargeST", "TrafficStream"])
def test_generate_data_and_idx(subproject):
    mod = _load_file(f"{subproject}_gen", ROOT / subproject / "data" / "generate_data_for_training_ood.py")
    idx_time = pd.date_range("2020-01-01", periods=60, freq="5min")
    df = pd.DataFrame(np.arange(60 * 4, dtype=np.float32).reshape(60, 4), index=idx_time)
    x_offsets = np.arange(-11, 1, 1)
    y_offsets = np.arange(1, 13, 1)
    data, idx = mod.generate_data_and_idx(df, x_offsets, y_offsets, add_time_of_day=1, add_day_of_week=1)
    assert data.shape == (60, 4, 3)
    assert idx[0] == 11 and idx[-1] == 47
    assert np.all((data[..., 1] >= 0.0) & (data[..., 1] < 1.0))
    assert np.all((data[..., 2] >= 0.0) & (data[..., 2] < 1.0))


def test_trafficstream_notebook_valid_and_modern_freq():
    nb = json.loads((ROOT / "TrafficStream/data/generate_ts.ipynb").read_text())
    src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "freq='5min'" in src
    assert "freq='5T'" not in src


def test_eval_fix_metrics_uses_labels_not_preds():
    """Regression test: when node_sood_num == 0, Fix metrics must use labels (not preds)."""
    sub = ROOT / "LargeST"
    for k in list(sys.modules):
        if k == "src" or k.startswith("src."):
            del sys.modules[k]
    sys.path.insert(0, str(sub))
    try:
        from src.engines import stop_engine
        from src.utils.metrics import masked_mae
    finally:
        sys.path.remove(str(sub))

    class _ConstantModel(torch.nn.Module):
        horizon = 4
        def param_num(self):
            return 0
        def forward(self, x, s_mask=None):
            return torch.full((x.shape[0], self.horizon, x.shape[2], 1), 10.0, device=x.device)

    class _Scaler:
        def inverse_transform(self, x):
            return x

    class _Loader:
        def get_iterator(self):
            return iter([(np.zeros((2, 6, 5, 3), dtype=np.float32), np.full((2, 4, 5, 1), 2.0, dtype=np.float32))])

    msgs = []
    class _Logger:
        def info(self, msg):
            msgs.append(str(msg))

    args = SimpleNamespace(
        lrate=1e-3, clip_grad_value=5.0, max_epochs=1, patience=5, mask_patience=2,
        alpha=0.8, beta=1.0, seed=0, years="2017", max_increase_ratio=0.3,
        c=1, core=2, head=2, bs=2, seq_len=6, horizon=4, tood=0, checkall=0,
    )
    eng = stop_engine.Engine(
        device=torch.device("cpu"), model=_ConstantModel(), optimizer=None, scheduler=None,
        s_mask=None, optimizer_s=None, scheduler_s=None,
        node_training=list(range(5)), node_test=list(range(5)), node_frechet=list(range(5)),
        node_sood_num=0, ssie=None,
        dataloader={"val_loader": _Loader(), "test_loader": _Loader()},
        scaler=[_Scaler()], sampler=None, loss_fn=masked_mae,
        log_dir=".", logger=_Logger(), args=args,
    )
    eng.load_model = lambda path: None
    eng.evaluate("test")
    fix_avg = [m for m in msgs if m.startswith("Fix Average Test MAE:")][0]
    assert "8.0000" in fix_avg, f"Expected MAE 8.0000, got: {fix_avg}"
