"""Residual-write Cross-Layer Transcoder baseline (Phase 4 Step-1 Baseline D(b)).

The *primary* conceptual comparison of [proposal §4.2]: CLT places a **free** decoder
matrix at every (source, target) layer pair ``ℓ' ≤ ℓ`` — the unconstrained ``O(L²)``
parameterisation our Branch-B state-space model is meant to be a parsimonious
reparameterisation of. Here we fit the **residual-write variant** — decoder
contributions summed into ``Δ_ℓ`` rather than into MLP outputs — on the *same cached
per-layer sparse sources* the SSM uses, so the only thing that differs is the decoder
parameterisation (free per-pair vs propagated low-rank state):

    Δ̂_ℓ = b_ℓ + Σ_{ℓ' = max(0, ℓ-reach)}^{ℓ}  U^{ℓ'→ℓ} (V^{ℓ'→ℓ})ᵀ u_{ℓ'}

with each ``W^{ℓ'→ℓ} = U^{ℓ'→ℓ} (V^{ℓ'→ℓ})ᵀ`` low-rank (rank ``r``, matched to the SSM).
``reach = L-1`` gives the full lower-triangular CLT; ``reach = 0`` gives the per-layer
(diagonal-only) baseline, which is the same family with no cross-layer term.

This lives entirely on cached sources (no transformer forward), so it fits the 3 GB
dev box: it is a linear low-rank ridge in ``u`` solved by gradient descent.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class ResidualWriteCLT(nn.Module):
    """Unconstrained ``O(L²)`` residual-write CLT over fixed per-layer sources.

    Parameters are stacked rank-``r`` factor tensors ``U[P, D, r]`` and ``V[P, M, r]``
    over the ``P`` causal (source ≤ target) pairs, plus a per-layer bias ``b[L, D]``
    that absorbs the per-depth mean ``Δ̄_ℓ`` (same role as the SSM's ``b_ℓ``).
    """

    def __init__(self, n_layers: int, d_model: int, n_sources: int, rank: int,
                 *, reach: int | None = None, init_scale: float = 0.01, seed: int = 0):
        super().__init__()
        L = n_layers
        self.L, self.D, self.M, self.r = L, d_model, n_sources, rank
        self.reach = L - 1 if reach is None else reach
        pairs = [(lp, t) for t in range(L) for lp in range(max(0, t - self.reach), t + 1)]
        self.pairs = pairs
        p = len(pairs)
        g = torch.Generator().manual_seed(seed)
        self.U = nn.Parameter(torch.randn(p, d_model, rank, generator=g) * init_scale)
        self.V = nn.Parameter(torch.randn(p, n_sources, rank, generator=g) * init_scale)
        self.b = nn.Parameter(torch.zeros(L, d_model))
        # Pairs are generated target-major, so each target's sources are a contiguous
        # block of the pair axis: store (target, slice) and the source index per pair.
        self.register_buffer("src_index", torch.tensor([lp for lp, _ in pairs], dtype=torch.long))
        self._tgt_slices: list[tuple[int, slice]] = []
        i = 0
        for ell in range(L):
            n = sum(1 for _, t in pairs if t == ell)
            self._tgt_slices.append((ell, slice(i, i + n)))
            i += n

    def forward(self, u: Tensor) -> Tensor:
        """``u[B, L, M]`` → ``Δ̂[B, L, D]``.

        ``U``/``V`` are split into their target-major blocks once; slicing them per target
        would allocate a full-size zero gradient each time (bit-identical, tested).
        """
        sizes = [sl.stop - sl.start for _, sl in self._tgt_slices]
        U, V = self.U.split(sizes), self.V.split(sizes)
        out = self.b[None].expand(u.shape[0], self.L, self.D).clone()
        for ell, sl in self._tgt_slices:
            srcs = self.src_index[sl]                                   # [S]
            us = u[:, srcs, :]                                          # [B, S, M]
            proj = torch.einsum("bsm,smr->bsr", us, V[ell])             # [B, S, r]
            out[:, ell] = out[:, ell] + torch.einsum("bsr,sdr->bd", proj, U[ell])
        return out

    def operator_fro2(self) -> Tensor:
        """Exact ``Σ ‖U Vᵀ‖_F² = Σ ⟨UᵀU, VᵀV⟩`` — never materialises a ``D×M`` block."""
        utu = torch.einsum("pdr,pds->prs", self.U, self.U)             # [P, r, r]
        vtv = torch.einsum("pmr,pms->prs", self.V, self.V)
        return (utu * vtv).sum()

    def n_params(self) -> int:
        return self.U.numel() + self.V.numel() + self.b.numel()


class PackedResidualWriteCLT(nn.Module):
    """:class:`ResidualWriteCLT` without the padding: only slots that hold a latent.

    Same decoders, same initial draws for the slots kept, same penalty over them. The padded
    module stores a row for every slot up to the widest layer; rows of empty slots never see
    an input and only decay. Leaving them out and doing one product per *source* layer (all
    its targets at once) makes a step about 4x faster at 2.7x fewer stored weights.
    ``widths[ℓ']`` is the number of latents of source layer ``ℓ'``, stored first.
    """

    def __init__(self, n_layers: int, d_model: int, widths: list[int], rank: int, *,
                 init_scale: float = 0.01, seed: int = 0):
        super().__init__()
        L, m = n_layers, max(widths)
        self.L, self.D, self.r, self.widths = L, d_model, rank, list(widths)
        pairs = [(lp, t) for t in range(L) for lp in range(t + 1)]          # target-major
        g = torch.Generator().manual_seed(seed)
        u_full = torch.randn(len(pairs), d_model, rank, generator=g) * init_scale
        v_full = torch.randn(len(pairs), m, rank, generator=g) * init_scale
        of = {pair: i for i, pair in enumerate(pairs)}
        # U by target [ℓ+1, D, r]; V by source [m_ℓ', targets, r]
        self.U = nn.ParameterList(
            nn.Parameter(u_full[[of[s, t] for s in range(t + 1)]].clone()) for t in range(L))
        self.V = nn.ParameterList(
            nn.Parameter(v_full[[of[s, t] for t in range(s, L)], :widths[s]]
                         .transpose(0, 1).clone(memory_format=torch.contiguous_format))
            for s in range(L))
        self.b = nn.Parameter(torch.zeros(L, d_model))

    def forward(self, u: Tensor) -> Tensor:
        """``u[B, L, M]`` → ``Δ̂[B, L, D]``."""
        n = u.shape[0]
        proj = [(u[:, s, :w] @ self.V[s].flatten(1)).view(n, -1, self.r).unbind(1)
                for s, w in enumerate(self.widths)]                  # [source][target − source]
        out = []
        for t in range(self.L):
            p = torch.cat([proj[s][t - s] for s in range(t + 1)], dim=1)        # [B, (t+1)·r]
            out.append(self.b[t] + p @ self.U[t].transpose(1, 2).flatten(0, 1))
        return torch.stack(out, dim=1)

    def operator_fro2(self) -> Tensor:
        """``Σ ‖U Vᵀ‖_F²`` over the pairs, exact."""
        utu = [torch.einsum("sdr,sdq->srq", x, x).unbind(0) for x in self.U]     # [t][s]
        vtv = [torch.einsum("mtr,mtq->trq", x, x).unbind(0) for x in self.V]     # [s][t − s]
        a = torch.stack([utu[t][s] for t in range(self.L) for s in range(t + 1)])
        c = torch.stack([vtv[s][t - s] for t in range(self.L) for s in range(t + 1)])
        return (a * c).sum()

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class PackedPerLayer(nn.Module):
    """The per-layer decoder ``b_ℓ + D_ℓ u_ℓ`` of a no-state ``LowRankSSM`` without its empty
    slots: the same initial draws for the slots kept, about 3x fewer weights."""

    def __init__(self, n_layers: int, d_model: int, widths: list[int], rank: int, *, seed: int = 0):
        super().__init__()
        from layer_dynamics.ssm import LowRankSSM, SSMDims

        full = LowRankSSM(SSMDims(n_layers, d_model, max(widths), rank, rank),
                          use_state=False, seed=seed)
        self.widths = list(widths)
        self.D1 = nn.ParameterList(nn.Parameter(x.detach().clone()) for x in full.D1)
        self.D2 = nn.ParameterList(nn.Parameter(x.detach()[:w].clone())
                                   for x, w in zip(full.D2, widths, strict=True))
        self.b = nn.Parameter(torch.zeros(n_layers, d_model))

    def forward(self, u: Tensor) -> Tensor:
        return torch.stack([self.b[ell] + (u[:, ell, :w] @ self.D2[ell]) @ self.D1[ell].T
                            for ell, w in enumerate(self.widths)], dim=1)

    def operator_fro2(self) -> Tensor:
        return sum(((a.T @ a) * (b.T @ b)).sum() for a, b in zip(self.D1, self.D2, strict=True))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
