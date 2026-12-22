"""The depth-split forwards must equal the per-layer-indexed ones bit for bit.

Every recorded run used the indexed form; the split form replaced it in v1.1 for speed.
"""

from __future__ import annotations

import pytest
import torch

from layer_dynamics.clt import ResidualWriteCLT
from layer_dynamics.ssm import LowRankSSM, SSMDims


def _indexed_ssm(m, u):
    n_l = m.dims.n_layers
    if not m.use_state:
        return torch.stack([m.b[k] + (u[:, k] @ m.D2[k]) @ m.D1[k].T for k in range(n_l)], dim=1)
    z, out = m._z0(u.shape[0]), []
    for k in range(n_l):
        out.append(m.b[k] + (z @ m.C2[k]) @ m.C1[k].T + (u[:, k] @ m.D2[k]) @ m.D1[k].T)
        if k < n_l - 1:
            z = (z @ m.A2[k]) @ m.A1[k].T + (u[:, k] @ m.B2[k]) @ m.B1[k].T
    return torch.stack(out, dim=1)


def _indexed_clt(m, u):
    out = m.b[None].expand(u.shape[0], m.L, m.D).clone()
    for k, sl in m._tgt_slices:
        proj = torch.einsum("bsm,smr->bsr", u[:, m.src_index[sl], :], m.V[sl])
        out[:, k] = out[:, k] + torch.einsum("bsr,sdr->bd", proj, m.U[sl])
    return out


@pytest.mark.parametrize("kind", ["state", "no-state", "clt"])
def test_split_forward_is_bit_identical(kind):
    if kind == "clt":
        m, old = ResidualWriteCLT(5, 12, 9, 3, seed=0), _indexed_clt
    else:
        m = LowRankSSM(SSMDims(5, 12, 9, 4, 3), use_state=kind == "state", seed=0)
        old = _indexed_ssm
    g = torch.Generator().manual_seed(0)
    u, d = torch.randn(16, 5, 9, generator=g), torch.randn(16, 5, 12, generator=g)
    got = []
    for fwd in (lambda v, m=m: old(m, v), m):
        m.zero_grad(set_to_none=True)
        v = u.clone().requires_grad_(True)
        y = fwd(v)
        ((d - y) ** 2).sum().backward()
        got.append([y.detach(), v.grad, *[p.grad for p in m.parameters()]])
    for a, b in zip(*got, strict=True):
        assert (a is None and b is None) or torch.equal(a, b)
