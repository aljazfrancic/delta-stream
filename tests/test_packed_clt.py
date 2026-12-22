"""The packed CLT is the padded one with the empty slots left out."""

from __future__ import annotations

import torch

from layer_dynamics.clt import PackedResidualWriteCLT, ResidualWriteCLT

L, D, M, R = 5, 7, 9, 3
WIDTHS = [0, 4, 9, 6, 2]


def _codes(n: int) -> torch.Tensor:
    u = torch.randn(n, L, M, generator=torch.Generator().manual_seed(1))
    for s, w in enumerate(WIDTHS):
        u[:, s, w:] = 0
    return u


def test_same_function_and_same_gradients_on_the_kept_slots():
    pad = ResidualWriteCLT(L, D, M, R, seed=3)
    pack = PackedResidualWriteCLT(L, D, WIDTHS, R, seed=3)
    u, d = _codes(16), torch.randn(16, L, D)
    ya, yb = pad(u), pack(u)
    assert torch.allclose(ya, yb, atol=1e-6)
    ((d - ya) ** 2).sum().backward()
    ((d - yb) ** 2).sum().backward()
    for i, (s, t) in enumerate(pad.pairs):
        assert torch.allclose(pad.U.grad[i], pack.U[t].grad[s], atol=1e-5)
        assert torch.allclose(pad.V.grad[i, :WIDTHS[s]], pack.V[s].grad[:, t - s], atol=1e-5)


def test_penalty_and_count():
    pack = PackedResidualWriteCLT(L, D, WIDTHS, R, seed=0)
    full = PackedResidualWriteCLT(L, D, [M] * L, R, seed=0)
    pad = ResidualWriteCLT(L, D, M, R, seed=0)
    assert torch.isclose(full.operator_fro2(), pad.operator_fro2(), rtol=1e-5)
    assert full.n_params() == pad.n_params()
    want = sum((L - s) * w * R for s, w in enumerate(WIDTHS)) + L * (L + 1) // 2 * D * R + L * D
    assert pack.n_params() == want
