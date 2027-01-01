"""Solve the held-out LASSO to a certified tolerance (v1.1 post-hoc check E).

The recorded evaluation infers codes with a *fixed budget*: 100 FISTA steps started at the
SAE codes (:func:`layer_dynamics.decompose.infer_inputs`). That is an early-stopped
refinement, not a LASSO solution. This module solves the same problem

    min_u  ‖Δ − model(u)‖² + λ‖u‖₁        (operators frozen, one problem per example)

until a duality gap says it is solved, so that "how much does the step budget matter" can
be answered instead of assumed.

Three reductions make that affordable; none changes the problem:

* the model is affine in ``u`` and reaches ``Δ_ℓ`` only through the columns of ``C_ℓ`` and
  ``D_ℓ``, so targets are projected onto an orthonormal basis of that span per layer. The
  part of the residual outside it does not depend on ``u`` and is carried as a constant;
* everything between the rank-``r`` images of the codes and those projected outputs is one
  dense matrix ``G``, built once by pushing basis vectors through the state recursion;
* slots that hold no SAE latent (padding to the widest layer, all of ``u_0``) are left out.
  They are zero in every recorded code.

The solver is FISTA with a fixed step ``1/L``, ``L`` from power iteration, and
per-example adaptive restart (O'Donoghue & Candès 2015).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from layer_dynamics.ssm import LowRankSSM


@dataclass
class SolveInfo:
    """What a solve reached. Sums are over examples."""

    steps: int
    objective: float
    rel_duality_gap: float
    lipschitz: float


class ReducedLasso:
    """The held-out LASSO of one fitted model, reduced to its alive slots.

    ``alive`` is ``[L, M]`` boolean: the slots that hold a dictionary latent.
    """

    def __init__(self, model: LowRankSSM, alive: Tensor):
        with torch.no_grad():
            dims, dev = model.dims, model.b.device
            self.model, self.dev = model, dev
            self.L, self.M, self.D = dims.n_layers, dims.d_input, dims.d_model
            self.slots = [torch.nonzero(alive[ell].to(dev)).squeeze(1) for ell in range(self.L)]
            self.sizes = [int(s.numel()) for s in self.slots]
            state = model.use_state
            r = dims.rank
            self.w = 2 * r if state else r          # width of a layer's rank-r image
            # per-layer maps alive codes -> image [m_ℓ, w]
            self.maps = []
            for ell in range(self.L):
                parts = [model.D2[ell][self.slots[ell]]]
                if state:
                    parts.append(model.B2[ell][self.slots[ell]] if ell < self.L - 1
                                 else torch.zeros(self.sizes[ell], r, device=dev))
                self.maps.append(torch.cat(parts, dim=1))
            out_cols = torch.cat([model.C1, model.D1], dim=2) if state else model.D1
            self.Q = torch.linalg.qr(out_cols)[0]                       # [L, D, q]
            self.q = self.Q.shape[2]
            zero = torch.zeros(1, self.L, self.w, device=dev)
            self.offset = self._image_to_output(zero)                   # [1, L, q]
            eye = torch.eye(self.L * self.w, device=dev).reshape(-1, self.L, self.w)
            self.G = (self._image_to_output(eye) - self.offset).reshape(self.L * self.w, -1)
            self.lipschitz = 1.02 * self._power_iteration()

    def _image_to_output(self, f: Tensor) -> Tensor:
        """Rank-r images ``[n, L, w]`` -> projected predictions ``[n, L, q]``, without ``b``."""
        m, r = self.model, self.model.dims.rank
        out = []
        z = m._z0(f.shape[0]) if m.use_state else None
        for ell in range(self.L):
            y = (f[:, ell, :r] @ m.D1[ell].T) @ self.Q[ell]
            if m.use_state:
                y = y + ((z @ m.C2[ell]) @ m.C1[ell].T) @ self.Q[ell]
                if ell < self.L - 1:
                    z = (z @ m.A2[ell]) @ m.A1[ell].T + f[:, ell, r:] @ m.B1[ell].T
            out.append(y)
        return torch.stack(out, dim=1)

    def compress(self, u: Tensor) -> Tensor:
        """``[n, L, M]`` codes -> ``[n, Σ alive]``."""
        u = u.to(self.dev)
        return torch.cat([u[:, ell][:, s] for ell, s in enumerate(self.slots)], dim=1)

    def expand(self, x: Tensor) -> Tensor:
        """Inverse of :meth:`compress`; every slot without a latent is zero."""
        u = torch.zeros(x.shape[0], self.L, self.M, device=self.dev)
        for ell, part in enumerate(x.split(self.sizes, dim=1)):
            u[:, ell][:, self.slots[ell]] = part
        return u

    def _image(self, x: Tensor) -> Tensor:
        parts = x.split(self.sizes, dim=1)
        return torch.cat([p @ m for p, m in zip(parts, self.maps, strict=True)], dim=1)

    def apply(self, x: Tensor) -> Tensor:
        """The linear part ``J x``: alive codes -> projected predictions, flat."""
        return self._image(x) @ self.G

    def adjoint(self, y: Tensor) -> Tensor:
        """``Jᵀ y``."""
        f = (y @ self.G.T).split(self.w, dim=1)
        return torch.cat([p @ m.T for p, m in zip(f, self.maps, strict=True)], dim=1)

    def _power_iteration(self, n: int = 100) -> float:
        g = torch.Generator().manual_seed(0)
        v = torch.randn(1, sum(self.sizes), generator=g).to(self.dev)
        lam = 0.0
        for _ in range(n):
            v = v / v.norm()
            v = self.adjoint(self.apply(v))
            lam = float(v.norm())
        return 2.0 * lam

    @torch.no_grad()
    def targets(self, delta: Tensor) -> tuple[Tensor, Tensor]:
        """Projected targets ``[n, L·q]`` and the per-example constant outside the span."""
        t = delta.to(self.dev) - self.model.b
        tq = torch.einsum("nld,ldq->nlq", t, self.Q)
        const = (t ** 2).sum((1, 2)) - (tq ** 2).sum((1, 2))
        return (tq - self.offset).reshape(t.shape[0], -1), const.clamp_min(0.0)

    def duality_gap(self, x: Tensor, tgt: Tensor, const: Tensor, lam: float
                    ) -> tuple[Tensor, Tensor]:
        """Per-example ``(primal objective, duality gap)``; the gap is an upper bound on the
        distance to the optimum."""
        res = tgt - self.apply(x)
        rss = (res ** 2).sum(1)
        primal = rss + lam * x.abs().sum(1)
        corr = (2.0 * self.adjoint(res)).abs().amax(1)
        s = (lam / corr.clamp_min(1e-30)).clamp_max(1.0)
        dual = 2.0 * s * (res * tgt).sum(1) - s ** 2 * rss
        return primal + const, primal - dual

    @torch.no_grad()
    def solve(self, u0: Tensor, delta: Tensor, lam: float, *, max_steps: int = 20_000,
              tol: float | None = 1e-3, check_every: int = 100, batch_size: int = 311,
              lipschitz: float | None = None,
              marks: tuple[int, ...] = (), on_mark=None) -> tuple[Tensor, SolveInfo]:
        """FISTA from ``u0`` until the summed duality gap is ``≤ tol`` of the objective.

        ``tol=None`` runs exactly ``max_steps``. The step is ``1/lipschitz``, by default the
        exact one of these operators. ``on_mark(steps, rows, u)`` is called with the expanded
        codes at every step count in ``marks`` (0 is the start).
        """
        lip, out = self.lipschitz if lipschitz is None else lipschitz, []
        worst = 0
        obj_sum = gap_sum = 0.0
        for i in range(0, u0.shape[0], batch_size):
            rows = slice(i, min(i + batch_size, u0.shape[0]))
            tgt, const = self.targets(delta[rows])
            x = self.compress(u0[rows])
            y, t = x.clone(), torch.ones(x.shape[0], 1, device=self.dev)
            if 0 in marks and on_mark is not None:
                on_mark(0, rows, self.expand(x))
            step = 0
            while step < max_steps:
                grad = -2.0 * self.adjoint(tgt - self.apply(y))
                nxt = y - grad / lip
                nxt = nxt.sign() * (nxt.abs() - lam / lip).clamp_min(0.0)
                move = nxt - x
                restart = ((y - nxt) * move).sum(1, keepdim=True) > 0
                t = torch.where(restart, torch.ones_like(t), t)
                t_next = 0.5 * (1.0 + torch.sqrt(1.0 + 4.0 * t * t))
                y = nxt + ((t - 1.0) / t_next) * move
                x, t = nxt, t_next
                step += 1
                if step in marks and on_mark is not None:
                    on_mark(step, rows, self.expand(x))
                if tol is not None and step % check_every == 0:
                    obj, gap = self.duality_gap(x, tgt, const, lam)
                    if float(gap.sum()) <= tol * float(obj.sum()):
                        break
            obj, gap = self.duality_gap(x, tgt, const, lam)
            obj_sum += float(obj.sum())
            gap_sum += float(gap.sum())
            worst = max(worst, step)
            out.append(self.expand(x).cpu())
        rel = gap_sum / obj_sum if obj_sum > 0 else math.nan
        return torch.cat(out), SolveInfo(worst, obj_sum, rel, lip)
