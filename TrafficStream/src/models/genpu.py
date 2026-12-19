"""Generalized Perturbation Units (GenPU) and spatio-temporal DRO utilities.

Re-implementation of Section 3.2.2 (Eq. 10-13) and Algorithm 2 of:

    Robust Spatio-Temporal Centralized Interaction for OOD Learning (STOP),
    ICML 2025 (PMLR v267, ma25s).

Overview:
    * Maintains M learnable perturbation vectors g_1, ..., g_M in R^N.
    * For each branch j, normalizes g'_j = softmax(g_j) and draws s distinct
      kept nodes g_tilde_j in {0, 1}^N (||g_tilde_j||_0 = s, Eq. 13).
    * Builds the K x N additive log-mask G_j = log([g_tilde_j, ..., g_tilde_j]^T)
      with entries in {-inf, 0} (Eq. 10), applied inside Core_Adaptive's
      aggregation softmax (Eq. 11) during training only (Algorithm 1).
    * Spatio-temporal DRO (Eq. 12) optimizes the STOP parameters against the
      worst-case branch L* = max_j L_j. Every `mask_patience` (P) steps, the
      worst-case GenPU g_{i*} is updated by REINFORCE gradient ascent using
      `log_p` so as to maximize E[L*].
      Note: Algorithm 2 in the paper writes the GenPU update line with a
      notation typo ((1 - g_tilde_i) g_i^T - log ||exp g_i||_1); here we use
      the exact differentiable multinomial/categorical log-probability
      `log_softmax(g_i)[keep_idx].sum()`, matching the repository's original
      `s_mask, log_p_s = self.s_mask()` interface.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GenPU(nn.Module):
    """Learnable message perturbation units for STOP's centralized interaction."""

    def __init__(
        self,
        num_nodes: int,
        num_cores: int,
        num_units: int = 3,
        drop_ratio: float = 0.2,
        num_keep: int = None,
    ):
        super().__init__()
        if num_nodes < 1:
            raise ValueError(f"num_nodes must be >= 1, got {num_nodes}")
        if num_cores < 1:
            raise ValueError(f"num_cores must be >= 1, got {num_cores}")
        if num_units < 1:
            raise ValueError(f"num_units (M) must be >= 1, got {num_units}")

        if num_keep is None:
            if not (0.0 <= drop_ratio < 1.0):
                raise ValueError(f"drop_ratio must be in [0, 1), got {drop_ratio}")
            if num_nodes == 1:
                num_keep = 1
            elif drop_ratio == 0.0:
                num_keep = num_nodes
            else:
                # Paper Table 15 masks `drop_ratio` (e.g. 20%) of training nodes.
                num_drop = max(1, int(round(num_nodes * drop_ratio)))
                num_keep = max(1, min(num_nodes - 1, num_nodes - num_drop))
        else:
            if not (1 <= num_keep <= num_nodes):
                raise ValueError(f"num_keep (s) must be in [1, {num_nodes}], got {num_keep}")

        self.num_nodes = num_nodes
        self.num_cores = num_cores
        self.num_units = num_units
        self.num_keep = num_keep
        self.drop_ratio = drop_ratio

        # G = {g_1, ..., g_M}, each g_j in R^N.
        self.logits = nn.Parameter(torch.zeros(num_units, num_nodes))

    def sample_branch(self, idx: int):
        """Sample one GenPU mask G_j (Eq. 10), binary g_tilde_j, and log_p."""
        g = self.logits[idx]
        probs = F.softmax(g, dim=-1)
        if self.num_keep == self.num_nodes:
            keep_idx = torch.arange(self.num_nodes, device=g.device)
        else:
            keep_idx = torch.multinomial(probs, num_samples=self.num_keep, replacement=False)

        g_tilde = torch.zeros_like(g)
        g_tilde.scatter_(0, keep_idx, 1.0)

        # Eq. 10: log(1) = 0 (kept), log(0) = -inf (masked), replicated K times.
        neg_inf = torch.full_like(g, float("-inf"))
        log_vec = torch.where(g_tilde > 0.5, torch.zeros_like(g), neg_inf)
        mask = log_vec.unsqueeze(0).expand(self.num_cores, -1)

        log_p = F.log_softmax(g, dim=-1).index_select(0, keep_idx).sum()
        return mask, g_tilde, log_p

    def forward(self):
        """Sample all M GenPU branches in parallel.

        Returns:
            masks: list of M tensors of shape (K, N) with entries in {-inf, 0}.
            g_tildes: list of M binary tensors of shape (N,) with ||g_tilde||_0 = s.
            log_probs: tensor of shape (M,) carrying gradients w.r.t. `self.logits`.
        """
        masks, g_tildes, log_probs = [], [], []
        for idx in range(self.num_units):
            mask, g_tilde, log_p = self.sample_branch(idx)
            masks.append(mask)
            g_tildes.append(g_tilde)
            log_probs.append(log_p)
        return masks, g_tildes, torch.stack(log_probs)


def dro_select(losses):
    """Select the worst-case environment branch i* = argmax_j L_j (Eq. 12)."""
    if len(losses) == 0:
        raise ValueError("losses must be non-empty")
    detached = torch.stack([loss.detach() for loss in losses])
    worst_idx = int(torch.argmax(detached).item())
    return worst_idx, losses[worst_idx]


def genpu_loss(log_prob: torch.Tensor, worst_loss: torch.Tensor) -> torch.Tensor:
    """REINFORCE surrogate whose minimization performs ascent on E[L*]."""
    return -(log_prob * worst_loss.detach())
