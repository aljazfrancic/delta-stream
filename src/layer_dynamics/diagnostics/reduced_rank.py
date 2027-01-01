"""Ridge regression uncut, and with its rank cut in the fitted values (v1.1 check JJ).

A fitted map ``W`` (inputs in rows, outputs in columns) can be cut to rank ``r`` in two ways.

* **In the coefficients** — keep the ``r`` largest singular values of ``W``. That is the best
  approximation of the matrix, and the best predictor only if all inputs have the same variance. A
  layer's input and the updates before it are far from that: most of their variance lies in a few
  directions, whose coefficients are small. What the cut costs then grows with the number of inputs,
  so it cannot be used to compare fits with different numbers of lags. The registered low-rank
  ridge and the registered autoregression were cut this way.
* **In the fitted values** — reduced-rank regression: of all maps of rank ``r``, the one with the
  smallest penalised squared error on the rows of the fit. Rescaling the inputs does not change
  which directions survive, apart from the penalty.

Either way an intercept belongs to the map it was computed with. After a cut it is
``ȳ − x̄ W_r`` and no longer that of the full map; here rows are centred by the caller, which
amounts to the same.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg

CUTS = ("coefficients", "fitted values")


def svd(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thin SVD; LAPACK's slower routine where the fast one does not converge."""
    try:
        return np.linalg.svd(a, full_matrices=False)
    except np.linalg.LinAlgError:
        return scipy.linalg.svd(a, full_matrices=False, lapack_driver="gesvd")


@dataclass
class RidgePath:
    """Ridge fits of centred rows ``y ≈ x W`` for every penalty and rank.

    ``w`` and ``v`` are the eigenvalues and eigenvectors of ``xᵀx`` and ``b = vᵀxᵀy``, so that
    ``W(α) = v · b / (w + α)``.
    """

    w: np.ndarray                   # [m]
    v: np.ndarray                   # [inputs, m]
    b: np.ndarray                   # [m, outputs]

    @classmethod
    def from_moments(cls, gram: np.ndarray, cross: np.ndarray) -> RidgePath:
        """From ``xᵀx`` and ``xᵀy``, which can be summed over blocks of rows."""
        w, v = np.linalg.eigh(gram)
        return cls(np.maximum(w, 0.0), v, v.T @ cross)

    @classmethod
    def from_rows(cls, x: np.ndarray, y: np.ndarray) -> RidgePath:
        """From the rows themselves, by way of ``xxᵀ`` if there are more inputs than rows."""
        if x.shape[1] <= x.shape[0]:
            return cls.from_moments(x.T @ x, x.T @ y)
        w, u = np.linalg.eigh(x @ x.T)
        keep = w > w[-1] * 1e-12
        root = np.sqrt(w[keep])
        u = u[:, keep]
        return cls(w[keep], (x.T @ u) / root, root[:, None] * (u.T @ y))

    def coef(self, alpha: float) -> np.ndarray:
        """The uncut map ``[inputs, outputs]``."""
        return self.v @ (self.b / (self.w + alpha)[:, None])

    def directions(self, alpha: float) -> np.ndarray:
        """Output directions ``[m, outputs]`` in the order in which reduced-rank regression
        keeps them: right singular vectors of the (penalty-augmented) fitted values."""
        return svd(self.b / np.sqrt(self.w + alpha)[:, None])[2]

    def at_ranks(self, alpha: float, ranks: tuple, cut: str) -> dict:
        """``{rank: map}``; rank ``None`` is the uncut map."""
        if cut not in CUTS:
            raise ValueError(f"cut must be one of {CUTS}")
        full = self.coef(alpha)
        if all(r is None for r in ranks):
            return dict.fromkeys(ranks, full)
        if cut == "coefficients":
            u, s, vt = svd(full)
            return {r: full if r is None or r >= len(s) else (u[:, :r] * s[:r]) @ vt[:r]
                    for r in ranks}
        vt = self.directions(alpha)
        return {r: full if r is None or r >= len(vt) else (full @ vt[:r].T) @ vt[:r]
                for r in ranks}
