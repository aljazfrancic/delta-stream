"""Shared, table-driven figure functions (pure ``data -> matplotlib Figure``).

Every plot the analysis scripts emit is also expressible here from the numbers
already saved under a run's ``tables/`` (CSV/JSON) — no model, no GPU. Two drivers
consume this module:

- ``scripts/replot.py``        — walk run dirs and re-emit each figure as SVG in place.
- ``scripts/make_paper_figures.py`` — the curated headline set, combined across runs.

Design: functions take already-loaded data (a ``DataFrame``, dict, or array) and
return a ``Figure``. IO + SVG writing live in :func:`save_svg`. Styling (SVG with
selectable text, tight layout, no overlaps) is centralised in :func:`apply_style`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator  # noqa: E402

_STYLED = False


def apply_style() -> None:
    """Idempotent global style: keep SVG text selectable, sane sizes, tight bbox."""
    global _STYLED
    if _STYLED:
        return
    matplotlib.rcParams.update({
        "svg.fonttype": "none",       # text stays text in the SVG (editable, crisp)
        "svg.hashsalt": "delta-stream",  # stable element IDs -> byte-reproducible SVGs
        "savefig.bbox": "tight",      # crop to content -> no clipped labels/legends
        "figure.max_open_warning": 0,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 110,
    })
    _STYLED = True


def save_svg(fig: plt.Figure, path: str | Path) -> Path:
    """Write ``fig`` as SVG (coercing any ``.png`` suffix) and close it."""
    path = Path(path).with_suffix(".svg")
    path.parent.mkdir(parents=True, exist_ok=True)
    # metadata Date=None drops the render timestamp so re-renders are byte-identical.
    fig.savefig(path, format="svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    return path


# --- small shared helpers ---------------------------------------------------

#: Drawing width in inches of a figure that fills the text block (6.5 in). The paper's figures are
#: drawn about as wide as they are printed, so the font sizes below are the printed ones.
FULL = 7.0

def _rank_cols(df: pd.DataFrame) -> list[str]:
    import re
    return [c for c in df.columns if re.fullmatch(r"r\d+", str(c))]


def _int_ticks(ax, *, x: bool = True, y: bool = False) -> None:
    """Integer major ticks for axes indexing whole quantities (layer ℓ, depth L,
    AR order k, lag j, m) — the default locator happily emits 2.5/7.5 there."""
    if x:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if y:
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))


# NB annotations sit inside the axes; a translucent pad keeps curves from
# striking through the text (fig01/fig02 overlapped their reference lines).
_NOTE_BBOX = {"boxstyle": "round,pad=0.25", "facecolor": "white",
              "edgecolor": "none", "alpha": 0.75}


def _annot_heatmap(ax, mat, *, cmap="viridis", vmin=None, vmax=None, fmt="{:.2f}",
                   annot=True):
    im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    if annot:
        thr = np.nanmin(mat) + 0.6 * (np.nanmax(mat) - np.nanmin(mat))
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                if np.isfinite(v):
                    ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                            color="w" if v < thr else "k")
    return im


# --- Phase 1: predictability + AR + Granger ---------------------------------

def ridge_by_layer(df: pd.DataFrame) -> plt.Figure:
    """A run's own table, for ``replot.py``. The paper's Figure 1 is :func:`ridge_cuts`, which
    shows the recorded low-rank scores beside the ones without our error in them (check JJ)."""
    fig, ax = plt.subplots(figsize=(FULL, 3.3))
    ax.plot(df["layer"], df["best_r2"], "-o", ms=3, label="ridge (best rank)")
    if "tuned_lens" in df:
        ax.plot(df["layer"], df["tuned_lens"], "-s", ms=3, color="tab:red",
                label="Tuned-Lens implied (gate baseline)")
    if "zero" in df:
        ax.plot(df["layer"], df["zero"], "--", color="grey", label="zero-pred")
    ax.axhline(0, color="k", lw=0.6, label="mean-pred ($R^2$=0)")
    ax.set_xlabel(r"layer pair $\ell$"); ax.set_ylabel(r"pooled $R^2$ on $\Delta_\ell$")
    ax.set_title(r"Depth-local predictability of $\Delta_\ell$ (ridge vs Tuned Lens)")
    _int_ticks(ax)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def ridge_heatmap(df: pd.DataFrame) -> plt.Figure:
    cols = _rank_cols(df) + (["full"] if "full" in df else [])
    mat = df[cols].to_numpy().T
    fig, ax = plt.subplots(figsize=(9, 3.2))
    im = ax.imshow(mat, aspect="auto", cmap="viridis", origin="lower", vmin=0)
    ax.set_yticks(range(len(cols)), [c.lstrip("r") for c in cols])
    ax.set_xlabel(r"layer pair $\ell$"); ax.set_ylabel("rank")
    ax.set_title(r"$\Delta_\ell$ ridge held-out $R^2(\ell,\, \mathrm{rank})$")
    _int_ticks(ax)
    fig.colorbar(im, ax=ax, label="pooled $R^2$")
    fig.tight_layout()
    return fig


def cca_by_layer(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(df["layer"], df["te1"], "-o", ms=3, label="held-out c1")
    if "tr1" in df:
        ax.plot(df["layer"], df["tr1"], "--", color="grey", label="in-sample c1")
    if "mean_te_top3" in df:
        ax.plot(df["layer"], df["mean_te_top3"], "-s", ms=3, color="tab:green",
                label="held-out mean(c1..c3)")
    if "null_te1" in df:
        ax.plot(df["layer"], df["null_te1"], "-^", ms=3, color="tab:red",
                label="scrambled-null c1")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"layer pair $\ell$"); ax.set_ylabel("canonical correlation")
    ax.set_title("Leading canonical correlation by depth"); ax.legend(fontsize=8)
    _int_ticks(ax)
    fig.tight_layout()
    return fig


def cca_heatmap(df: pd.DataFrame) -> plt.Figure:
    import re
    te_cols = [c for c in df.columns if re.fullmatch(r"te\d+", str(c))]
    mat = df[te_cols].to_numpy().T
    fig, ax = plt.subplots(figsize=(9, 3.2))
    im = ax.imshow(mat, aspect="auto", cmap="viridis", origin="lower", vmin=0, vmax=1)
    ax.set_yticks(range(len(te_cols)), [c.replace("te", "c") for c in te_cols])
    ax.set_xlabel(r"layer pair $\ell$"); ax.set_ylabel("canonical component")
    ax.set_title(r"Held-out canonical correlation between $v_\ell$ and $\Delta_\ell$")
    _int_ticks(ax)
    fig.colorbar(im, ax=ax, label="held-out corr")
    fig.tight_layout()
    return fig


def ar_r2_vs_k(df: pd.DataFrame) -> plt.Figure:
    """A run's own sweep, for ``replot.py``: every curve is cut to a rank, which costs more with
    every lag. The paper's figure is :func:`lag_curves`, which has the uncut fits too (check JJ)."""
    # pandas parses the CSV string "null" as NaN by default, so a round-trip through
    # ar_r2.csv turns the null rows' label into NaN — normalise before filtering
    # (found 2026-07-05: fig02's scrambled-null line had been silently empty).
    lab = df["label"].fillna("null")
    real = df[lab == "real"]; null = df[lab == "null"]
    fig, ax = plt.subplots(figsize=(5.8, 3.7))
    # A rank curve equal to the best-rank envelope at every k (r128 here) is fully
    # overplotted by the bold line, leaving a legend entry that points at nothing —
    # fold the winning rank into the bold label instead (11th-pass review).
    hidden = [c for c in _rank_cols(df) if real[c].equals(real["best_r2"])]
    for c in _rank_cols(df):
        if c in hidden:
            continue
        ax.plot(real["k"], real[c], "-", lw=0.8, alpha=0.5, label=f"real {c}")
    best_label = "real (best rank" + (f" = {hidden[0]}" if len(hidden) == 1 else "") + ")"
    ax.plot(real["k"], real["best_r2"], "-o", color="tab:blue", lw=2, label=best_label)
    ax.plot(null["k"], null["best_r2"], "--s", color="tab:red", lw=1.5, label="scrambled null")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("AR order $k$"); ax.set_ylabel(r"held-out pooled $R^2$ on $\Delta_\ell$")
    ax.set_title(r"AR($k$) depth-local predictability of $\Delta$"); ax.legend(fontsize=7.5, ncol=2)
    _int_ticks(ax)
    fig.tight_layout()
    return fig


def ridge_cuts(recorded: pd.DataFrame, cuts: pd.DataFrame, *, rank: int = 128) -> plt.Figure:
    """Ridge from a layer's input (fig01): the recorded scores (``ridge_r2.csv``), the same cut
    with its own intercept and the uncut map (``ridge_cut.csv`` of check JJ), and the lens."""
    if not np.array_equal(recorded["layer"], cuts["layer"]):
        raise ValueError("the two tables do not cover the same layers")
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.7))
    for y, style, color, label in (
            (cuts["uncut"], "-o", "tab:blue", "ridge, uncut"),
            (cuts[f"refit_{rank}"], "--^", "tab:orange",
             f"cut to rank {rank}"),
            (recorded[f"r{rank}"], ":s", "0.45",
             f"as registered: rank {rank}, intercept of the uncut map"),
            (recorded["tuned_lens"], "-D", "tab:red", "implied by the Tuned Lens")):
        for ax in axes:
            ax.plot(cuts["layer"], y, style, color=color, ms=3, lw=1.3, label=label)
    for ax, title in zip(axes, ("A: the ridge fits", "B: the same, full range"), strict=True):
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlabel(r"layer $\ell$")
        ax.set_title(title, fontsize=9)
        _int_ticks(ax)
        ax.grid(alpha=0.3)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel(r"held-out $R^2$ on $\Delta_\ell$")
    h, names = axes[0].get_legend_handles_labels()
    fig.legend([h[i] for i in (0, 2, 1, 3)], [names[i] for i in (0, 2, 1, 3)],
               loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    return fig


def lag_curves(pooled: list[dict], null: pd.DataFrame) -> plt.Figure:
    """One kernel for all layers against the number of lags (fig02), cut as registered and uncut.

    ``pooled``: the rows of one part of ``lag_order.json`` (check JJ), ``null`` the recorded
    scrambled sweep. Left: each number of lags on the layers that have that many before them.
    Right: every number of lags on the layers that the longest one leaves.
    """
    t = pd.DataFrame(pooled)
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.65), sharey=True)
    for ax, which, title in (
            (axes[0], "own", "every $k$ on the layers it can score"),
            (axes[1], "last", "every $k$ on the same last layers")):
        c = t[t["set"] == which].sort_values("k")
        ax.plot(c["k"], c["uncut"], "-o", color="tab:blue", ms=4, label="uncut")
        ax.plot(c["k"], c["cut"], ":s", color="0.45", ms=4,
                label="cut by the size of the coefficients (as registered)")
        ax.set_xlabel("number of lags $k$")
        ax.set_title(title, fontsize=9)
        ax.axhline(0, color="k", lw=0.6)
        _int_ticks(ax)
        ax.grid(alpha=0.3)
    axes[0].plot(null["k"], null["full"], "--^", color="tab:red", ms=4, label="scrambled null")
    axes[0].set_ylabel(r"held-out pooled $R^2$ on $\Delta_\ell$")
    h, names = axes[0].get_legend_handles_labels()
    fig.legend(h, names, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    return fig


def order_by_depth(t: pd.DataFrame, recorded: pd.DataFrame) -> plt.Figure:
    """What further lags add at each layer, a fit per layer and nothing cut (fig05).

    ``t``: one network's rows of ``per_layer.csv`` (check JJ) for the uncut fits, raw and within
    templates; ``recorded``: the registered ``per_depth_kstar.csv``, from cut kernels.
    """
    raw, within = (t[t["part"] == p].sort_values("layer") for p in ("updates", "within templates"))
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.6), width_ratios=(1.25, 1))
    ax = axes[0]
    for d, color, name in ((raw, "tab:blue", "raw updates"),
                           (within, "tab:green", "within templates")):
        ax.plot(d["layer"], d["best"], "-o", color=color, ms=3,
                label=f"{name}, best number of lags")
        ax.plot(d["layer"], d["one lag"], ":s", color=color, ms=2.5, label=f"{name}, one lag")
    ax.set_ylabel(r"held-out $R^2$ on $\Delta_\ell$")
    ax.set_ylim(0, 1)
    ax.set_title("A: what further lags add", fontsize=9)
    ax.legend(loc="lower right", fontsize=7)
    ax = axes[1]
    ax.step(within["layer"], within["k*"], where="mid", color="tab:green", lw=1.2,
            label="within templates")
    ax.step(raw["layer"], raw["k*"], where="mid", color="tab:blue", lw=1.6, label="raw updates")
    ax.plot(recorded["depth"], recorded["kstar"], "s", color="0.45", ms=2.5,
            label="raw, kernels cut (as registered)")
    ax.set_ylabel("$k^*$")
    ax.set_ylim(0, 1.45 * within["k*"].max())           # room for the legend above the steps
    ax.set_title("B: number of lags needed", fontsize=9)
    ax.legend(loc="upper left", frameon=False, fontsize=7.5)
    _int_ticks(ax, y=True)
    for ax in axes:
        ax.set_xlabel(r"layer $\ell$")
        _int_ticks(ax)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def granger_heatmap(df: pd.DataFrame, *, title: str, vmax: float | None = None,
                    thr: float | None = None) -> plt.Figure:
    piv = df.pivot(index="lag", columns="depth", values="neg_log10_p")
    fig, ax = plt.subplots(figsize=(FULL, 2.7))
    im = ax.imshow(piv.to_numpy(), aspect="auto", cmap="magma", origin="lower",
                   vmin=0, vmax=vmax,
                   extent=[piv.columns.min() - 0.5, piv.columns.max() + 0.5,
                           -0.5, len(piv.index) - 0.5])
    ax.set_yticks(range(len(piv.index)), [str(j) for j in piv.index])
    ax.set_xlabel(r"target depth $\ell$"); ax.set_ylabel("lag $j$")
    ttl = title + (f"  [Bonferroni thr={thr:.1f}]" if thr else "")
    ax.set_title(ttl)
    _int_ticks(ax)
    cb = fig.colorbar(im, ax=ax, label=r"$-\log_{10}\, p$")
    if thr:
        # Mark the significance cut on the colour bar: the deepest lag-20 cells are
        # near-black on this scale, and without the line "dark" reads as "null".
        cb.ax.axhline(thr, color="tab:cyan", lw=1.4)
    fig.tight_layout()
    return fig


# --- Phase 2: stationarity, effective depth, position ------------------------

_DIVERGING = ["#8f1f1f", "#e34948", "#f0efec", "#2a78d6", "#184f95"]


def cross_band_panels(panels: dict[str, dict[str, dict[str, float]]]) -> plt.Figure:
    """Cross-band tables side by side (v1.1 check Y4): ``title -> {fit band: {scored band: R²}}``.

    One diverging scale around zero, the value at which a kernel does no better than the target
    band's mean; colours saturate at ±1 and every cell carries its number. Rows and columns run
    in depth order whatever order the tables come in (saved JSON is sorted by name).
    """
    bands = ("early", "middle", "late")
    cmap = LinearSegmentedColormap.from_list("signed_r2", _DIVERGING)
    fig, axes = plt.subplots(1, len(panels), figsize=(FULL, 2.75),
                             sharey=True, layout="constrained")
    for ax, (title, table) in zip(np.atleast_1d(axes), panels.items(), strict=True):
        mat = np.array([[table[a][b] for b in bands] for a in bands])
        im = ax.imshow(mat, cmap=cmap, vmin=-1, vmax=1)
        for i in range(len(bands)):
            for j in range(len(bands)):
                ax.text(j, i, f"{mat[i, j]:+.2f}".replace("-", "−"), ha="center", va="center",
                        fontsize=8, color="w" if abs(mat[i, j]) > 0.4 else "0.1")
        ax.set_xticks(range(len(bands)), bands)
        ax.set_yticks(range(len(bands)), bands)
        ax.set_xticks(np.arange(len(bands) - 1) + 0.5, minor=True)
        ax.set_yticks(np.arange(len(bands) - 1) + 0.5, minor=True)
        ax.grid(which="minor", color="w", lw=2)
        ax.tick_params(which="both", length=0)
        ax.set_xlabel("evaluated on band")
        ax.set_title(title, fontsize=9)
    np.atleast_1d(axes)[0].set_ylabel("kernel fit on band")
    fig.colorbar(im, ax=axes, label="held-out $R^2$", extend="min", shrink=0.9)
    return fig


def cross_band(df: pd.DataFrame, *, title="Cross-band held-out R²") -> plt.Figure:
    bands = [c.replace("eval_", "") for c in df.columns if c.startswith("eval_")]
    mat = df[[f"eval_{b}" for b in bands]].to_numpy()
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = _annot_heatmap(ax, mat, cmap="viridis", vmax=float(mat.max()), fmt="{:.3f}")
    ax.set_xticks(range(len(bands)), bands); ax.set_yticks(range(len(bands)), bands)
    ax.set_xlabel("evaluated on band"); ax.set_ylabel("kernel fit on band")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="held-out $R^2$")
    fig.tight_layout()
    return fig


def kstar_vs_depth(kdf: pd.DataFrame, *, granger_reach: int | None = None,
                   spike_note: tuple[int, str] | None = None) -> plt.Figure:
    """A run's own k*, for ``replot.py``, from kernels cut to one rank for every number of lags.
    The paper's figure is :func:`order_by_depth` (check JJ). ``spike_note=(depth, text)``
    annotates one bar."""
    fig, ax = plt.subplots(figsize=(FULL, 3.4))
    ax.bar(kdf["depth"], kdf["kstar"], color="tab:blue", label="reconstruction $k^*$")
    if "max_feasible_k" in kdf:
        ax.plot(kdf["depth"], kdf["max_feasible_k"], "k:", lw=0.8, label="max feasible $k$")
    if granger_reach is not None:
        ax.axhline(granger_reach, color="tab:red", lw=1.5, ls="--",
                   label=f"Granger reach (lag {granger_reach})")
    if spike_note is not None:
        dep, text = spike_note
        row = kdf[kdf["depth"] == dep]
        if not row.empty:
            # sit the note in the open centre-right band (where the legend used to
            # land) and point back to the ℓ=17 bar; legend moves to the empty top-left.
            ax.annotate(text, xy=(dep, float(row["kstar"].iloc[0])),
                        xytext=(dep + 1.5, 0.42 * ax.get_ylim()[1]), fontsize=7.5,
                        color="dimgray", ha="center", bbox=_NOTE_BBOX,
                        arrowprops={"arrowstyle": "->", "color": "dimgray", "lw": 0.8})
    ax.set_xlabel(r"target depth $\ell$"); ax.set_ylabel("$k$")
    ax.set_title(r"Effective depth $k^*(\ell)$, kernels cut to one rank, and Granger reach")
    _int_ticks(ax, y=True)
    handles, labels = ax.get_legend_handles_labels()
    if "r2_lag1" in kdf:  # the per-depth lag-1 R² the k* rule keys off (right axis)
        ax2 = ax.twinx()
        ax2.plot(kdf["depth"], kdf["r2_lag1"], ".-", color="tab:purple", lw=1.1,
                 ms=4, alpha=0.85, label="lag-1 held-out $R^2$ (right)")
        ax2.set_ylabel("lag-1 held-out $R^2$", color="tab:purple")
        ax2.tick_params(axis="y", labelcolor="tab:purple")
        ax2.set_ylim(0, 1.0)
        h2, l2 = ax2.get_legend_handles_labels()
        handles, labels = handles + h2, labels + l2
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.88))
    fig.tight_layout()
    return fig


def kstar_r2_heatmap(cdf: pd.DataFrame) -> plt.Figure:
    piv = cdf.pivot(index="k", columns="depth", values="r2_real")
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    im = ax.imshow(piv.to_numpy(), aspect="auto", origin="lower", cmap="magma",
                   extent=[piv.columns.min() - 0.5, piv.columns.max() + 0.5,
                           -0.5, len(piv.index) - 0.5])
    ax.set_yticks(range(len(piv.index)), [str(k) for k in piv.index])
    ax.set_xlabel(r"target depth $\ell$"); ax.set_ylabel("AR order $k$")
    ax.set_title(r"Held-out $R^2$(depth, $k$) — value concentrated at $k$=1")
    _int_ticks(ax)
    fig.colorbar(im, ax=ax, label="held-out $R^2$")
    fig.tight_layout()
    return fig


def kstar_r2_vs_k(cdf: pd.DataFrame) -> plt.Figure:
    depths = sorted(cdf["depth"].unique())
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, ell in enumerate(depths):
        sub = cdf[cdf["depth"] == ell].sort_values("k")
        ax.plot(sub["k"], sub["r2_real"], "-", lw=0.8, alpha=0.7,
                color=cmap(i / max(1, len(depths) - 1)))
    nm = cdf.groupby("k")["r2_null"].mean()
    ax.plot(nm.index, nm.to_numpy(), "k--", lw=1.5, label="scrambled null (mean)")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xlabel("AR order $k$")
    ax.set_ylabel(r"held-out $R^2$ on $\Delta_\ell$ (single depth)")
    ax.set_title(r"Reconstruction $R^2(k)$ per depth — saturates at $k\approx$1; null≈0")
    _int_ticks(ax)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(min(depths), max(depths)))
    fig.colorbar(sm, ax=ax, label=r"target depth $\ell$"); ax.legend()
    fig.tight_layout()
    return fig


def cca_vs_r2(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    sc = ax.scatter(df["ridge_best_r2"], df["mean_te_top3"], c=df["layer"], cmap="plasma")
    for _, r in df.iterrows():
        ax.annotate(int(r["layer"]), (r["ridge_best_r2"], r["mean_te_top3"]),
                    fontsize=6, xytext=(2, 2), textcoords="offset points")
    ax.axvline(0.5, color="grey", lw=0.6, ls=":"); ax.axhline(0.5, color="grey", lw=0.6, ls=":")
    ax.set_xlabel("ridge held-out $R^2$ (best rank)")
    ax.set_ylabel("mean held-out canonical corr (c1..c3)")
    ax.set_title("Interpretation key: predictability vs shared subspace")
    fig.colorbar(sc, ax=ax, label=r"layer $\ell$")
    fig.tight_layout()
    return fig


def pressure_t2_t3(t1: pd.DataFrame, t2: dict, t3: dict) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(t1["m_removed"], t1["real_best_r2"], "-o", label="real")
    axes[0].plot(t1["m_removed"], t1["scramble_null_r2"], "--s", label="scramble null")
    axes[0].axhline(0, color="k", lw=0.6)
    axes[0].set_xlabel("# top state directions removed ($m$)")
    axes[0].set_ylabel(r"best held-out AR $R^2$ on $\Delta$")
    axes[0].set_title("T1 · persistence-stratified AR"); axes[0].legend(fontsize=8)
    _int_ticks(axes[0])
    if "state_var_removed" in t1:
        sx = axes[0].twiny(); sx.set_xlim(axes[0].get_xlim())
        sx.set_xticks(t1["m_removed"], [f"{v:.2f}" for v in t1["state_var_removed"]],
                      fontsize=7)
        sx.set_xlabel("state variance removed", fontsize=8)
    labels = ["real", "surrogate\n(T2)", "scramble"]
    vals = [t2["real_best_r2"], t2["surrogate_r2"], t2["scramble_r2"]]
    axes[1].bar(labels, vals, color=["tab:blue", "tab:orange", "tab:red"])
    axes[1].axhline(0, color="k", lw=0.6)
    axes[1].set_ylabel(r"best held-out AR $R^2$ on $\Delta$")
    axes[1].set_title(f"T2 nulls + T3 lag≥2 Granger: {t3['lagge2_sig']}/{t3['lagge2_total']} sig")
    fig.tight_layout()
    return fig


def confusion(df: pd.DataFrame, *, title: str) -> plt.Figure:
    names = list(df.columns)
    mat = df.to_numpy(dtype=float)
    n = len(names)
    fig, ax = plt.subplots(figsize=(0.9 * n + 2.5, 0.9 * n + 2))
    im = _annot_heatmap(ax, mat, cmap="viridis", vmin=min(0.0, float(mat.min())),
                        vmax=float(mat.max()), fmt="{:.2f}")
    ax.set_xticks(range(n), names, rotation=30, ha="right")
    ax.set_yticks(range(n), names)
    ax.set_xlabel("evaluated on"); ax.set_ylabel("kernel fit on")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="held-out $R^2$")
    fig.tight_layout()
    return fig


# --- Phase 3 / 4: decomposition, baselines, causal ---------------------------

def pareto(df: pd.DataFrame, *,
           title="Gate-3 Pareto: Branch B vs per-layer baseline") -> plt.Figure:
    styles = {"ssm": ("o-", "C0", "Branch B SSM (with state)"),
              "baseline": ("s--", "C1", "per-layer dict (no state)")}
    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    for vname, (st, col, label) in styles.items():
        pts = df[df["variant"] == vname].sort_values("test_l0")
        if pts.empty:
            continue
        ax.plot(pts["test_l0"], pts["test_r2"], st, color=col, label=label)
        for _, p in pts.iterrows():
            ax.annotate(rf"$\lambda$={p['lambda_l1']:g}", (p["test_l0"], p["test_r2"]),
                        fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("held-out input density (L0 fraction)")
    ax.set_ylabel("held-out reconstruction $R^2$")
    ax.set_title(title); ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def altmin_curves(df: pd.DataFrame) -> plt.Figure:
    its = df["iter"] if "iter" in df else range(len(df))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    axes[0].plot(its, df["loss"], "o-", color="C0"); axes[0].set_yscale("log")
    axes[0].set_title("loss"); axes[0].set_xlabel("outer iter")
    axes[1].plot(its, df["r2"], "o-", color="C2"); axes[1].axhline(0, ls=":", c="grey")
    axes[1].set_title("train reconstruction $R^2$"); axes[1].set_xlabel("outer iter")
    axes[2].plot(its, df["l0"], "o-", color="C3")
    axes[2].set_title("input density (L0 fraction)"); axes[2].set_xlabel("outer iter")
    for a in axes:
        _int_ticks(a)
    fig.tight_layout()
    return fig


def _pareto_frontier(rows: list[dict]) -> list[dict]:
    """Non-dominated subset of a λ-sweep trace (lower L0 or higher R², sorted by L0).

    At extreme λ the held-out inferred L0 *saturates* (more penalty buys no sparsity,
    only destroys R²), so the raw trace folds back on itself — e.g. the λ=30 point is
    strictly worse than λ=10 on both axes. Connecting the raw trace by L0 then draws a
    spurious dip (and can make the two methods' polylines cross inside a regime no one
    would operate at). The frontier keeps only points not dominated by any other.
    """
    pts = sorted(rows, key=lambda r: (r["l0"], -r["r2"]))
    front: list[dict] = []
    for p in pts:
        if not front or p["r2"] > front[-1]["r2"]:
            front.append(p)
    return front


def baseline_pareto(js: dict[str, Any], *, slots_per_latent: float = 1.0) -> plt.Figure:
    """Sparsity–reconstruction Pareto. The tables record L0 per stored slot;
    ``slots_per_latent`` rescales it to a fraction of the slots that hold a latent."""
    def rescale(row):
        return {**row, "l0": row["l0"] * slots_per_latent} if "l0" in row else row

    js = {k: [rescale(x) for x in v] if isinstance(v, list) else
          rescale(v) if isinstance(v, dict) else v for k, v in js.items()}
    ssm = sorted(js["ssm"], key=lambda r: r["l0"])
    base = sorted(js["baseline_A_perlayer_dict"], key=lambda r: r["l0"])
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    any_dom = False
    for rows, color, marker in ((ssm, "C0", "o"), (base, "C1", "s")):
        dom = [r for r in rows if r not in _pareto_frontier(rows)]
        if dom:  # dominated λ points: shown, not connected (L0-saturated regime)
            any_dom = True
            ax.scatter([r["l0"] for r in dom], [r["r2"] for r in dom], marker=marker,
                       facecolors="none", edgecolors=color, s=36, alpha=0.6, zorder=2)
    if any_dom:  # one neutral legend entry for both hollow-marker sets
        ax.scatter([], [], marker="o", facecolors="none", edgecolors="gray",
                   label=r"dominated $\lambda$ point (off frontier)")
    ssm_f, base_f = _pareto_frontier(ssm), _pareto_frontier(base)
    ax.plot([r["l0"] for r in ssm_f], [r["r2"] for r in ssm_f], "o-", color="C0",
            label="SSM (ours)")
    ax.plot([r["l0"] for r in base_f], [r["r2"] for r in base_f], "s--", color="C1",
            label=r"Baseline A: per-layer dict on $\Delta$")
    mlsae = js.get("baseline_B_mlsae_implied_delta")
    if isinstance(mlsae, dict) and "l0" in mlsae:
        ax.scatter([mlsae["l0"]], [mlsae["r2"]], marker="*", s=160, color="C3", zorder=5,
                   label=r"Baseline B: MLSAE implied $\Delta$")
    ax.axhline(0.0, color="gray", lw=0.8, ls=":")
    ax.annotate("$R^2$ = 0 (per-depth mean)", (0.02, 0.0), xycoords=("axes fraction", "data"),
                va="bottom", fontsize=7, color="gray")
    # The CLT has numbers since E3/R2, but under the FROZEN-SOURCE protocol
    # (no code re-inference), so it has no L0 coordinate on these axes — the
    # footnote says why that baseline is absent and where it lives.
    # Placed under the legend so it reads as a footnote, not an axis-line label.
    ax.annotate("CLT: frozen-source protocol,\nno comparable L0 — "
                "see the three-axis CLT figure",
                (0.97, 0.34), xycoords="axes fraction", ha="right", va="top",
                fontsize=7, color="gray")
    ax.set_xscale("log")
    ax.set_xlabel("active fraction of the alive latents, held out ($L_0$)")
    ax.set_ylabel(r"held-out $\Delta$ reconstruction $R^2$")
    ax.set_title(r"$\Delta$ reconstruction vs sparsity (re-inference protocol)")
    ax.legend(loc="center right"); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def sweep_pareto(sweeps: dict[str, pd.DataFrame], *, implied_r2: float,
                 ylim: tuple[float, float] = (0.55, 0.93)) -> plt.Figure:
    """fig07: held-out R² against L0 along the λ sweep, SSM and per-layer decoder.

    ``sweeps``: dictionary -> rows ``lambda_l1, arm, codes, r2, l0_of_alive``. Left panel:
    codes stopped at the protocol's 100 steps. Right: the same fits with solved codes.
    Points below the axis are drawn on its lower edge with their value.
    """
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 3.9), sharey=True)
    arms = (("ssm_r32", "C0", "o", "SSM"), ("base_r32", "C1", "s", "Baseline A: per-layer"))
    for ax, codes, title in ((axes[0], "recorded", "codes after 100 steps (the protocol)"),
                             (axes[1], "solved", "codes solved")):
        below = []
        for (name, df), ls in zip(sweeps.items(), ("-", "--"), strict=False):
            for arm, c, m, label in arms:
                d = df[(df["arm"] == arm) & (df["codes"] == codes)].sort_values("lambda_l1")
                x, y = 100 * d["l0_of_alive"].to_numpy(), d["r2"].to_numpy()
                ax.plot(x, y, ls=ls, color=c, marker=m, ms=5,
                        mfc=c if ls == "-" else "white", label=f"{label}, {name}")
                below += [(xi, yi, c) for xi, yi in zip(x, y, strict=True) if yi < ylim[0]]
        for i, (xi, yi, c) in enumerate(sorted(below, reverse=True)):
            ax.annotate(f"{yi:.2f}", (xi, ylim[0]), xytext=(4, 6 + 11 * i),
                        textcoords="offset points", fontsize=7.5, color="dimgray")
            ax.plot([xi], [ylim[0] + 0.006], marker="v", ms=7, color=c, clip_on=False)
        ax.set_title(title)
        ax.set_xscale("log")
        ax.set_xlabel("active share of the alive latents (%)")
        ax.set_xticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
        ax.minorticks_off()
        ax.grid(alpha=0.25)
    axes[0].set_ylim(*ylim)
    axes[0].set_ylabel(r"held-out $R^2$ on $\Delta$")
    axes[0].annotate(f"Baseline B, implied update: $R^2 = {implied_r2:+.2f}$ (off scale)",
                     (0.02, 0.96), xycoords="axes fraction", va="top", fontsize=7.5,
                     color="dimgray")
    fig.legend(*axes[1].get_legend_handles_labels(), frameon=False, fontsize=7.5, ncol=2,
               loc="lower center")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    return fig


def clt_three_axis(
    budget: dict[str, list[tuple[float, float, int]]],
    model_gaps: list[tuple[str, float, float, float, bool]],
    n_curve: list[tuple[int, float, float, float]],
) -> plt.Figure:
    """The R1/R2/R3 reframe of the CLT comparison (replaces the retired
    "depth-graded tie" fig08): free per-pair decoders vs the state-space form
    along the three axes that actually decide it.

    ``budget``: family -> [(params_M, test_r2, rank)] — the param-budget Pareto.
    ``model_gaps``: [(label, gap, lo, hi, filled)] — SSM−CLT with paired CIs per
      model at rank 32 (open marker = pre-review reg grid, no CI).
    ``n_curve``: [(n_train, gap, lo, hi)] — SSM−CLT vs training-set size (410m).
    """
    fig, grid = plt.subplot_mosaic("AA;BC", figsize=(FULL, 6.2), height_ratios=(1.1, 1))
    axA, axB, axC = (grid[k] for k in "ABC")

    styles = {"per_layer": ("s", "C1", "per-layer (no cross-layer)"),
              "ssm": ("o", "C0", "state-space SSM"),
              "clt_full": ("D", "C2", "free per-pair CLT")}
    pts_all = [(fam, pm, r2) for fam, pts in budget.items() for pm, r2, _ in pts]
    xmax = max(p[1] for p in pts_all)

    def _upper_of_cluster(fam: str, pm: float, r2: float) -> bool:
        """Is this point the upper one of a near-coincident cross-family pair?
        (ssm/per_layer land on ~the same (params, R²) at matched budget — the R9
        result — so same-side labels there collide with the other family's marker.)"""
        return any(f2 != fam and abs(np.log(pm / pm2)) < 0.1 and 0 < r2 - r22 < 0.02
                   for f2, pm2, r22 in pts_all)

    for fam, pts in budget.items():
        m, c, lab = styles[fam]
        pts = sorted(pts)
        axA.plot([p[0] for p in pts], [p[1] for p in pts], marker=m, color=c, label=lab)
        for pm, r2, rk in pts:
            # All three curves rise monotonically, so below-right and above-left are
            # the quadrants a label can occupy without sitting on a line segment.
            # Above-left for the rightmost point (stays inside the axes) and for the
            # upper point of a coincident pair; below-right otherwise.
            al = pm == xmax or _upper_of_cluster(fam, pm, r2)
            axA.annotate(f"r{rk}", (pm, r2), textcoords="offset points",
                         xytext=(-4, 5) if al else (4, -10), fontsize=7.5, color=c,
                         ha="right" if al else "left")
    # annotations don't autoscale: widen the y-margins so the labels hanging off
    # the extreme points (green r64 above, orange r16 below) stay inside the axes
    axA.margins(y=0.12)
    axA.set_xscale("log")
    axA.xaxis.set_major_locator(FixedLocator([2, 4, 8, 16, 32]))
    axA.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axA.xaxis.set_minor_locator(NullLocator())
    axA.set_xlabel("parameters over alive latents (millions, log)")
    axA.set_ylabel(r"held-out $\Delta$ reconstruction $R^2$")
    # Neutral title (4th-pass review): with the R9 param-matched per_layer points
    # (r64 ≈ ssm r32's budget, r128 ≈ ssm r64's) the "SSM Pareto-dominates" reading
    # no longer holds against per_layer — let the frontier speak.
    axA.set_title(r"A: held-out $R^2$ against total parameters")
    axA.legend(fontsize=8, loc="lower right"); axA.grid(alpha=0.3)

    ys = range(len(model_gaps))
    for y, (_label, gap, lo, hi, filled) in zip(ys, model_gaps, strict=True):
        kw = {"color": "C0"} if filled else {"markerfacecolor": "none", "color": "gray"}
        axB.errorbar([gap], [y], xerr=[[gap - lo], [hi - gap]] if filled else None,
                     fmt="o", capsize=4, **kw)
    axB.set_yticks(list(ys), [g[0] for g in model_gaps])
    axB.axvline(0, color="k", lw=0.8)
    axB.set_xlabel(r"SSM − CLT held-out $R^2$ (rank 32, 95% CI)")
    axB.xaxis.set_major_locator(MaxNLocator(5))
    axB.set_title("B: equal rank 32, first fit per model")
    axB.grid(alpha=0.3)

    axC.axhline(0, color="k", lw=0.8)
    axC.errorbar([p[0] for p in n_curve], [p[1] for p in n_curve],
                 yerr=[[p[1] - p[2] for p in n_curve], [p[3] - p[1] for p in n_curve]],
                 fmt="o-", color="C0", capsize=4)
    axC.set_xlabel("training examples $N$")
    axC.set_ylabel(r"SSM − CLT held-out $R^2$ (95% CI)")
    axC.set_title("C: less data narrows the CLT's lead")
    lo, hi = min(p[2] for p in n_curve), max(p[3] for p in n_curve)
    pad = 0.35 * (max(hi, 0) - min(lo, 0))
    axC.set_ylim(min(lo, 0) - pad, max(hi, 0) + pad)  # both corners stay free for the arrows
    _int_ticks(axC)
    # The y-axis is the paired gap, so sign = winner: above 0 the SSM reconstructs
    # better, below 0 the CLT does. Arrows + family colors (SSM C0 / CLT C2, as in
    # panel A) sit in the two empty corners: the data runs upper-left→lower-right.
    axC.annotate("SSM better", (0.945, 0.96), xycoords="axes fraction", fontsize=8,
                 color="C0", ha="right", va="top", fontweight="bold")
    axC.annotate("", xy=(0.97, 0.985), xytext=(0.97, 0.80),
                 xycoords="axes fraction", textcoords="axes fraction",
                 arrowprops={"arrowstyle": "->", "color": "C0", "lw": 1.4})
    axC.annotate("CLT better", (0.085, 0.04), xycoords="axes fraction", fontsize=8,
                 color="C2", ha="left", va="bottom", fontweight="bold")
    axC.annotate("", xy=(0.055, 0.015), xytext=(0.055, 0.20),
                 xycoords="axes fraction", textcoords="axes fraction",
                 arrowprops={"arrowstyle": "->", "color": "C2", "lw": 1.4})
    axC.grid(alpha=0.3)

    fig.tight_layout()
    return fig


def clt_vs_ssm(rows: list[dict], *, title="Residual-write CLT vs state-space SSM") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for row in rows:
        p = row.get("n_params", row.get("n_params_M", 0) * 1e6) / 1e6
        ax.scatter(p, row["test_r2"], s=80)
        ax.annotate(f"{row['model']}\n({p:.1f}M, train {row['train_r2']:.3f})",
                    (p, row["test_r2"]), textcoords="offset points", xytext=(6, 6),
                    fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("effective parameters (millions, log)")
    ax.set_ylabel(r"held-out $\Delta$ reconstruction $R^2$")
    ax.set_title(title); ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def distributed_control(js: dict[str, Any], *, title="Distributed-code control") -> plt.Figure:
    ks = np.asarray(js["ks"], dtype=float)
    fig, ax = plt.subplots(figsize=(6.0, 4.4))

    def _band(y, sd, style, color, label, ms=5):
        y = np.asarray(y, dtype=float)
        ax.plot(ks, y, style, color=color, ms=ms, label=label)
        if sd is not None:
            sd = np.asarray(sd, dtype=float)
            ax.fill_between(ks, y - sd, y + sd, color=color, alpha=0.15)

    _band(js["top_drop_mean"], js.get("top_drop_sd"), "-o", "C3", "top-k co-firing")
    _band(js["random_drop_mean"], js.get("random_drop_sd"), "-s", "C0",
          "matched-random (count)")
    if "normrand_iso_drop_mean" in js:
        _band(js["normrand_iso_drop_mean"], js.get("normrand_iso_drop_sd"), "-D", "C1",
              "norm-matched random dir (isotropic)", ms=4)
    if "normrand_shaped_drop_mean" in js:
        _band(js["normrand_shaped_drop_mean"], js.get("normrand_shaped_drop_sd"), "-v", "C4",
              "norm-matched random dir (shaped)", ms=4)
    if "mass_match_k" in js and "massmatched_drop_mean" in js:
        ax.plot([js["mass_match_k"]], [js["massmatched_drop_mean"]], "^", color="C2",
                ms=10, ls="", label=f"matched-random (mass, ≈top-{js['mass_match_k']})")
    ax.axhline(0.20, ls="--", color="0.4", lw=1, label="0.20 threshold")
    ax.set_xscale("log")
    ax.set_xlabel("group size $k$ (features ablated per example)")
    ax.set_ylabel("mean drop in answer prob")
    ax.set_title(title); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def group_ablation(cells: pd.DataFrame, fits: dict[str, str], clean: dict[str, float], *,
                   threshold: float = 0.20) -> plt.Figure:
    """Group ablation against its controls on two scales, one column per fit (repo fig09).

    ``cells``: table of check GG1 (``fit``, ``size``, ``scale``, ``what`` and a mean with its
    interval over answers); ``fits``: fit -> title; ``clean``: mean clean probability of a fit's
    prompts, the most any ablation can take away. Near that line two drops look alike, whatever
    they are on the log scale below.
    """
    arms = (("cofiring", "-o", "C3", "top-$k$ co-firing features"),
            ("isotropic", "-D", "C1", "random direction, same length (isotropic)"),
            ("shaped", "-v", "C4", "random direction, same length (shaped)"),
            ("same_number", "-s", "C0", "$k$ random features"),
            ("same_activation", "-^", "C2", "random features, same total activation"))
    scales = (("drop", "mean drop in\nanswer probability"),
              ("own", "mean fall in answer\nlog-probability (nats)"))
    fig, axes = plt.subplots(len(scales), len(fits), figsize=(FULL / 2 * len(fits), 4.8),
                             squeeze=False, sharex=True, sharey="row")
    for col, (fit, title) in enumerate(fits.items()):
        for ax, (scale, ylabel) in zip(axes[:, col], scales, strict=True):
            c = cells[(cells["fit"] == fit) & (cells["scale"] == scale)]
            for what, style, color, label in arms:
                s = c[c["what"] == what].sort_values("size")
                ax.plot(s["size"], s["value"], style, color=color, ms=3.2, lw=1.2, label=label)
                ax.fill_between(s["size"], s["ci_lo"], s["ci_hi"], color=color, alpha=0.15, lw=0)
            ax.set_xscale("log")
            if col == 0:
                ax.set_ylabel(ylabel)
        axes[0, col].axhline(threshold, ls="--", color="0.4", lw=1,
                             label=f"{threshold:.2f} threshold")
        axes[0, col].axhline(clean[fit], ls=":", color="k", lw=1, label="mean clean probability")
        axes[0, col].set_title(title)
        axes[-1, col].set_xlabel("group size $k$ (features removed per prompt)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, fontsize=7.5, ncol=2,
               loc="lower center")
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    return fig


def output_dimension(cells: dict[str, dict[str, float]],
                     points: list[dict[str, Any]]) -> plt.Figure:
    """What the equal-rank gain is made of (repo fig18, v1.1 check N).

    Left: held-out R² per fit of the per-layer decoder, the SSM, the SSM whose state must write
    through the per-layer decoder's own output factor, and the per-layer decoder of twice the
    rank. Right: the SSM's gain against what 32 more principal components are worth per layer.
    """
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(FULL, 4.0), width_ratios=(1.15, 1))
    arms = (("base", "s", "C0", "per-layer, rank 32 (32 output dims)", -0.12),
            ("tied", "D", "C3", "SSM, state in the same 32 dims", 0.0),
            ("ssm", "o", "C2", "SSM (32 + 32 output dims)", 0.12),
            ("base64", "^", "0.45", "per-layer, rank 64", 0.24))
    x = np.arange(len(cells))
    for key, marker, color, label, dx in arms:
        ax.plot(x + dx, [c[key] for c in cells.values()], marker, color=color, ms=7, label=label)
    ax.set_xticks(x, list(cells), fontsize=8)
    ax.set_xlim(-0.5, len(cells) - 0.3)
    lo = min(min(c[k] for k, *_ in arms) for c in cells.values())
    hi = max(max(c[k] for k, *_ in arms) for c in cells.values())
    ax.set_ylim(lo - 0.012, hi + 0.012)
    ax.set_ylabel(r"held-out $R^2$")
    ax.set_title("Re-inference protocol: a tied state\nscores like the per-layer decoder")
    ax.legend(frameon=False, fontsize=7.5, loc="upper center",
              bbox_to_anchor=(0.5, -0.17))
    ax.grid(axis="y", alpha=0.3)
    top = 1.12 * max(max(q["x"], q["y"]) for q in points)
    bx.plot([0, top], [0, top], ":", color="0.5", lw=1, label="equal")
    for q in points:
        bx.errorbar(q["x"], q["y"], yerr=q.get("sd"), fmt="o", ms=6, capsize=2, color="C2",
                    mfc="C2" if q["trained"] else "white")
        bx.annotate(q["label"], (q["x"], q["y"]), textcoords="offset points",
                    xytext=q.get("offset", (7, -4)), fontsize=7.5, ha=q.get("ha", "left"))
    bx.set_xlim(0, top); bx.set_ylim(0, top)
    bx.set_xlabel("$R^2$ gained by 32 more components")
    bx.set_ylabel("SSM $-$ per-layer decoder, equal rank")
    bx.set_title("The gain follows what more\noutput dimensions are worth")
    bx.grid(alpha=0.3)
    fig.tight_layout()
    return fig


_L1_NOTE = ("NB: per-feature instability is TopK-dictionary-specific —\n"
            "trained-L1 sources reach match@0.7 = 1.00 (all 3 dictionary seeds)")


def _gauge_bar_ax(ax, summary: dict[str, float], *,
                  spectrum_reldiff: float | None = None, l1_note: str = _L1_NOTE) -> None:
    # The gauge run's own eig_spectrum_mean_cos (0.96) is NOT plotted: R12 showed
    # cosine-of-sorted-spectrum statistics are near-vacuous (random spectra score
    # 0.999), and the paper retires them. The honest cross-seed agreement is
    # 1 − the median relative modulus difference (R12 aL_stats.json), passed in
    # by the caller; with no value the spectrum bar is omitted rather than faked.
    labels = ["raw-D\nper-dir", "Δ-contrib\nper-dir", "raw-D\nsubspace",
              "Δ-contrib\nsubspace"]
    keys = ["raw_D_match@0.7", "impulse_match@0.7", "raw_D_subspace_overlap_mean",
            "impulse_subspace_overlap_mean"]
    vals = [summary[k] for k in keys]
    colors = ["tab:red", "tab:blue", "tab:red", "tab:blue"]
    if spectrum_reldiff is not None:
        labels.append("modulus,\n1−rel.diff")
        vals.append(1.0 - spectrum_reldiff)
        colors.append("tab:green")
    ax.bar(labels, vals, color=colors, alpha=0.8)
    ax.tick_params(axis="x", labelsize=7)
    # The pre-registered 0.7 bar is defined on the match@0.7 statistics only;
    # spanning the whole axis made the overlap and 1−rel.diff. bars read as
    # "failing" a threshold that does not apply to them (11th-pass review).
    ax.plot([-0.5, 1.5], [0.7, 0.7], color="k", ls=":", lw=1,
            label="0.7 bar (match@0.7)")
    ax.set_ylim(0, 1.3)
    ax.set_ylabel("stability")
    # "statistics", not "invariants": the modulus spectrum is seed-stable but
    # gauge-dependent (R12), so only the fitted-gauge property is claimed here.
    # Neutral title: the first two bars are the per-feature statistics shown for
    # contrast, so "system-level ... are seed-stable" overtitled the panel.
    # "refit", not "seed" (v1.1): the SSM is refit over one fixed dictionary; the
    # dictionaries themselves do not reproduce across training seeds (v1.1 E1).
    ax.set_title("Per feature and at system level")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    # E2 (2026-06-30) closed the per-feature story: instability is a property of the
    # TopK dictionary, not the model — keep that scope attached to the low red/blue bars.
    # v1.1 E2 (2026-11-16): holds over three dictionary seeds per mechanism.
    ax.annotate(l1_note,
                xy=(0.02, 0.87), xycoords="axes fraction", ha="left", va="top",
                fontsize=7.5, color="dimgray", bbox=_NOTE_BBOX)
    ax.legend(loc="upper left", fontsize=7.5)


def gauge_bars(summary: dict[str, float], *,
               spectrum_reldiff: float | None = None) -> plt.Figure:
    """Summary-only (1-panel) — used when per-feature cosine arrays aren't on disk."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    _gauge_bar_ax(ax, summary, spectrum_reldiff=spectrum_reldiff)
    fig.tight_layout()
    return fig


def gauge_full(summary: dict[str, float], raw_cos: np.ndarray,
               imp_cos: np.ndarray, *,
               spectrum_reldiff: float | None = None, l1_note: str = _L1_NOTE) -> plt.Figure:
    """Full 2-panel: per-feature cosine histogram + the system-level bars."""
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 3.9), width_ratios=(1, 1.25))
    ax, bins = axes[0], np.linspace(-1, 1, 41)
    ax.hist(raw_cos, bins=bins, alpha=0.6, color="tab:red",
            label=f"raw D[:,j]  (match@0.7 {summary['raw_D_match@0.7']:.2f})")
    ax.hist(imp_cos, bins=bins, alpha=0.6, color="tab:blue",
            label=f"gauge-inv Δ-contrib  (match@0.7 {summary['impulse_match@0.7']:.2f})")
    ax.axvline(0.7, color="k", ls=":", lw=1, label="0.7 threshold")
    ax.set_xlabel("cross-refit cosine"); ax.set_ylabel("# features")
    ax.set_title("Per-feature refit stability")
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    _gauge_bar_ax(axes[1], summary, spectrum_reldiff=spectrum_reldiff, l1_note=l1_note)
    fig.tight_layout()
    return fig


def aL_spectrum(spec_df: pd.DataFrame, decay_df: pd.DataFrame | None = None, *,
                paths: list[tuple[str, list[float], str, str]] | None = None) -> plt.Figure:
    """Left panel is gauge-dependent, right panel is invariant — the titles say so,
    because the depth-indexed SSM's per-layer gauge rescales ρ(A_ℓ) freely.

    ``paths``: (label, norm at gap 1, 2, … over gap 1, line style, colour) per fit. When given,
    the right panel compares fits on a log axis instead of showing one (v1.1 check V)."""
    n = 1 if decay_df is None and paths is None else 2
    fig, axes = plt.subplots(1, n, figsize=(FULL / 2 * n, 3.5), squeeze=False)
    ax = axes[0][0]
    ax.plot(spec_df["layer"], spec_df["rho"], "-o", color="tab:red",
            label=r"$\rho(A_\ell)$")
    ax.axhline(1.0, color="k", lw=0.8, ls="--", label=r"unit circle ($\rho$=1)")
    ax.set_xlabel(r"layer $\ell$"); ax.set_ylabel(r"spectral radius $\rho(A_\ell)$")
    ax.set_title(r"$\rho(A_\ell)<1$ everywhere" "\n" r"(fitted gauge — not invariant)")
    ax.legend()
    _int_ticks(ax)
    if paths is not None:
        ax2 = axes[0][1]
        for label, ratio, style, color in paths:
            ax2.semilogy(np.arange(1, len(ratio) + 1), ratio, style, color=color, ms=4, label=label)
        ax2.set_xlabel("depth gap (layers)")
        ax2.set_ylabel(r"$\|$state-path kernel$\|_F$ over gap 1")
        ax2.set_title("State path by depth gap\n(gauge-invariant)")
        ax2.legend(fontsize=7.5)
        _int_ticks(ax2)
    elif decay_df is not None:
        ax2 = axes[0][1]
        ax2.plot(decay_df["gap"], decay_df["mean_fro"], "-o", color="tab:purple")
        ax2.set_xlabel("depth gap (layers)")
        ax2.set_ylabel(r"$\|$state-path kernel$\|_F$")
        ax2.set_title("State path by depth gap\n(gauge-invariant)")
        _int_ticks(ax2)
    fig.tight_layout()
    return fig


def source_prefix(js: dict[str, Any], *, notes: bool = False,
                  recorded: dict[str, Any] | None = None,
                  carry_cutoffs: tuple[int, ...] | None = None) -> plt.Figure:
    """Left: the prefix sweep. Right: per-layer R² (endpoints, or carry-forward rows).

    ``js`` is the sweep the figure is about. ``recorded`` (optional) is an earlier
    sweep drawn dashed beside it on the left — repo fig13 overlays the recorded
    zero-initialised-bias sweep under the mean-initialised rerun (v1.1 check B).
    ``carry_cutoffs`` switches the right panel from the two endpoints to the full
    source set plus the rows with sources withheld after each listed cutoff (how far
    a refit state carries withheld sources). ``notes=True`` annotates the ℓ=17
    answer-promotion write, where the full arm's per-layer reconstruction dips — a
    feature of the right panel, not of the left panel's prefix curve.
    """
    rows = js["rows"]
    cut = [r["cutoff"] for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULL, 3.5))
    if recorded is not None:
        rrows = recorded["rows"]
        ax1.plot([r["cutoff"] for r in rrows], [r["test_r2"] for r in rrows], "--s",
                 color="gray", ms=4, label="recorded sweep (bias starts at 0)")
        ax1.plot(cut, [r["test_r2"] for r in rows], "-o", color="tab:blue",
                 label="rerun, bias starts at the per-depth mean")
        ax1.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.16),
                   frameon=False)
    else:
        ax1.plot(cut, [r["test_r2"] for r in rows], "-o", color="tab:blue")
    ax1.axhline(0, color="k", lw=0.6)
    ax1.set_xlabel(r"source-prefix cutoff $\ell_{\max}$ ")
    ax1.set_ylabel(r"held-out $\Delta$ reconstruction $R^2$")
    ax1.set_title("Sources added layer by layer")
    ax1.grid(alpha=0.3)
    _int_ticks(ax1)
    tpl = js.get("test_per_layer_r2_by_cutoff") or {}
    if tpl:
        keys = sorted(tpl, key=int)
        full_pl = tpl[keys[-1]]
        ax2.plot(range(len(full_pl)), full_pl, "-o", color="tab:blue", ms=4,
                 label="full (all sources)")
        if carry_cutoffs:
            styles = [("tab:green", "-^"), ("tab:orange", "-s"), ("tab:red", "-d")]
            for (color, style), c in zip(styles, sorted(carry_cutoffs, reverse=True),
                                         strict=False):
                pl = tpl[str(c)]
                ax2.plot(range(len(pl)), pl, style, color=color, ms=4,
                         label=rf"sources up to $\ell$={c}")
                ax2.axvline(c + 0.5, color=color, lw=0.6, ls=":", alpha=0.8)
            ax2.set_title(r"Sources withheld after $\ell_{\max}$")
            ax2.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.16),
                       frameon=False, ncol=2)
        else:
            embed_pl = tpl[keys[0]]
            ax2.plot(range(len(embed_pl)), embed_pl, "-s",
                     label=r"embedding-only ($\ell_{\max}$=0)")
            ax2.set_title(r"Per-layer $R^2$: endpoints")
            ax2.legend(loc="lower left")
        ax2.axhline(0, color="k", lw=0.6)
        ax2.set_xlabel(r"layer $\ell$"); ax2.set_ylabel(r"held-out $\Delta_\ell$ $R^2$")
        _int_ticks(ax2)
        if notes:
            i17 = int(np.argmin(full_pl[1:])) + 1  # interior minimum of the full arm
            ax2.annotate(rf"$\ell$={i17}: answer-promotion write —"
                         "\nper-layer $R^2$ dips here",
                         xy=(i17, full_pl[i17]), xytext=(i17 - 1.5, 1.02), fontsize=7.5,
                         color="dimgray", ha="center", va="bottom", bbox=_NOTE_BBOX,
                         arrowprops={"arrowstyle": "->", "color": "dimgray", "lw": 0.8})
            ax2.set_ylim(top=1.22)
    fig.tight_layout()
    return fig


def solver_budget(panels: dict[str, tuple[pd.DataFrame, dict]]) -> plt.Figure:
    """fig17: held-out R² and the SSM's gap as the test codes are solved further (v1.1 check E).

    ``panels``: title -> (``solver_path.csv``, ``gaps`` of ``solver_budget.json``). The x
    axis is ordinal: the step marks every arm reached, then the certified solution, which
    each arm reaches after its own number of steps.
    """
    fig, axes = plt.subplots(2, len(panels), figsize=(FULL / 2 * len(panels), 4.8), sharex="col",
                             sharey="row", squeeze=False)
    arms = (("ssm_r32", "C0", "-", "o", "SSM, rank 32"),
            ("base_r64", "C1", "-", "s", "per-layer, rank 64 (same parameters)"),
            ("base_r32", "C1", "--", "s", "per-layer, rank 32 (same rank)"))
    for (top, bottom), (title, (path, gaps)) in zip(axes.T, panels.items(), strict=True):
        steps = sorted(int(k.split("/")[1]) for k in gaps
                       if k.startswith("param_matched/") and k.split("/")[1].isdigit())
        stages = [*map(str, steps), "solved"]
        for arm, c, ls, m, label in arms:
            rows = path[path["arm"] == arm]
            on_path = rows[rows["codes"] == "path"].set_index("steps")["r2"]
            y = [on_path[s] for s in steps] + [rows[rows["codes"] == "solved"]["r2"].iloc[0]]
            top.plot(range(len(y)), y, ls=ls, color=c, marker=m, ms=4.5, label=label,
                     mfc="white" if ls == "--" else c)
        for key, ls, fc in (("param_matched", "-", "C1"), ("rank_matched", "--", "white")):
            g = [gaps[f"{key}/{s}"]["answer"] for s in stages]
            y = np.array([x["value"] for x in g])
            err = np.array([[x["value"] - x["ci_lo"] for x in g],
                            [x["ci_hi"] - x["value"] for x in g]])
            bottom.errorbar(range(len(y)), y, yerr=err, ls=ls, color="C1", marker="s", ms=4.5,
                            mfc=fc, capsize=2.5, elinewidth=1)
        for ax in (top, bottom):
            if "100" in stages:
                ax.axvline(stages.index("100"), color="grey", lw=0.8, ls=":", zorder=0)
            ax.grid(alpha=0.25)
        bottom.axhline(0, color="k", lw=0.8)
        top.set_title(title)
        bottom.set_xticks(range(len(stages)), stages)
        bottom.set_xlabel("proximal steps from the SAE codes")
    axes[0, 0].set_ylabel(r"held-out $R^2$ on $\Delta$")
    axes[1, 0].set_ylabel(r"SSM $-$ per-layer $R^2$")
    axes[0, 0].legend(fontsize=7.5, loc="best")
    axes[0, 0].annotate("recorded\nbudget", (1, 0.02), xycoords=("data", "axes fraction"),
                        xytext=(3, 0), textcoords="offset points", fontsize=7.5, color="dimgray")
    fig.tight_layout()
    return fig


def direct_effects(layers: dict[str, tuple[pd.DataFrame, str, str]], pairs: pd.DataFrame,
                   cells: dict[str, dict[str, dict]]) -> plt.Figure:
    """What layers pass on, measured in the network, against the sizes of the updates and the
    scores (repo fig19, checks Z1, AA1, BB1, CC1).

    ``layers``: network -> (``layers.csv`` with ``context_share``, style, colour). ``pairs``: one
    network's merged pair table: the reference in ``query``, the ratio of variances in ``size``,
    the aligned map in ``clt``. ``cells``: network -> predictor (``size`` and the scores ``clt``,
    ``ssm``, ``lag``, ``unique``) -> ``distance`` (its rank correlation with the reference minus
    that of distance, with interval) and, for a score, ``beyond`` (agreement once the sizes and
    the distance are taken out, with both intervals of :func:`v11_size.two_intervals`).
    """
    fig = plt.figure(figsize=(FULL, 5.7))
    top, bottom = fig.add_gridspec(2, 1, height_ratios=(1, 1.5), hspace=0.42)
    top = top.subgridspec(1, 6, width_ratios=(1.15, 0.3, 1, 1, 1, 0.07), wspace=0.14)
    bottom = bottom.subgridspec(1, 2, wspace=0.08)
    ax = fig.add_subplot(top[0])
    for label, (t, style, color) in layers.items():
        depth = t["layer"] / (len(t) - 1)
        ax.plot(depth, t["context_share"], style, color=color, ms=3, lw=1.2, label=label)
    ax.set_xlabel("relative depth")
    ax.set_ylabel(r"share of the variance of $\Delta_\ell$", fontsize=8.5)
    ax.set_title("A: other positions", fontsize=9)
    ax.set_ylim(0, 0.62)                                 # room for the legend above the peak
    ax.legend(fontsize=7, frameon=False, loc="upper left", borderpad=0.1, handlelength=1.6)
    ax.grid(alpha=0.3)
    maps = [fig.add_subplot(top[k]) for k in (2, 3, 4)]
    common = pairs[pairs["clt"].notna()]                 # one set of pairs, so one scale of ranks
    for ax, col, title in zip(maps, ("query", "size", "clt"), (
            "B: direct effect", "C: ratio of sizes", "D: transcoder"), strict=True):
        m = common.assign(r=common[col].rank(pct=True)).pivot(
            index="source", columns="target", values="r")
        im = ax.imshow(m, origin="lower", cmap="viridis", vmin=0, vmax=1, aspect="auto",
                       extent=[m.columns.min() - 0.5, m.columns.max() + 0.5,
                               m.index.min() - 0.5, m.index.max() + 0.5])
        ax.set_xlabel(r"target layer $\ell$")
        ax.set_title(title, fontsize=9)
        ax.set_xticks(range(5, int(m.columns.max()) + 1, 5))
        ax.set_yticks(range(0, int(m.index.max()) + 1, 5))
        if ax is not maps[0]:
            ax.set_yticklabels([])
    maps[0].set_ylabel("source block $j$", labelpad=1)
    fig.colorbar(im, cax=fig.add_subplot(top[5]), label="rank over pairs", ticks=[0, 0.5, 1])

    y = np.arange(len(cells))[::-1]
    axes = [fig.add_subplot(bottom[k]) for k in (0, 1)]
    for m, dy, marker, color, label in (
            ("size", 0.36, "*", "k", "ratio of sizes"),
            ("clt", 0.18, "D", "C2", "transcoder"), ("ssm", 0, "o", "C0", "state-space model"),
            ("lag", -0.18, "s", "C1", "$R^2$ of one lag"),
            ("unique", -0.36, "^", "C4", "$R^2$ added to the other lags")):
        for ax, key, mid in ((axes[0], "distance", "difference"), (axes[1], "beyond", "value")):
            c = [cell[m][key] for cell in cells.values() if key in cell[m]]
            if not c:
                continue
            x = np.array([v[mid] for v in c])
            err = np.array([[v[mid] - v["ci_lo"], v["ci_hi"] - v[mid]] for v in c]).T
            ax.errorbar(x, y + dy, xerr=np.maximum(err, 0), fmt=marker, color=color, lw=1.3,
                        ms=8 if marker == "*" else 5, capsize=2, label=label)
            if key == "beyond":
                ax.hlines(y + dy, [v["layer_lo"] for v in c], [v["layer_hi"] for v in c],
                          color=color, lw=0.7, alpha=0.6)
    for ax, title, label in (
            (axes[0], "E: agreement with B, minus distance's", "difference in rank correlation"),
            (axes[1], "F: agreement with B beyond sizes and distance", "correlation")):
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(label)
        ax.set_ylim(-0.55, len(cells) - 0.45)
        ax.grid(axis="x", alpha=0.3)
        for k in y[:-1]:
            ax.axhline(k - 0.5, color="0.85", lw=0.8)
    axes[0].set_yticks(y, list(cells))
    axes[1].set_yticks(y, [])
    axes[1].set_xlim(-1.03, 1.03)
    axes[1].set_xticks([-1, -0.5, 0, 0.5, 1])
    h, names = axes[0].get_legend_handles_labels()
    fig.legend(h, names, fontsize=7.5, frameon=False, ncol=5, loc="lower center",
               bbox_to_anchor=(0.5, -0.02), columnspacing=1.2, handletextpad=0.4)
    return fig


def _by_removed(sweeps: dict[str, dict], parts: dict[str, tuple[str, str]], ylabel: str,
                title: str) -> plt.Figure:
    """Curves over the number of state directions: a colour per part, a line style per kernel."""
    fig, ax = plt.subplots(figsize=(FULL / 2, 2.8))
    styles = {"one kernel for all depths": "-o", "one kernel per depth": ":s"}
    for part, (color, label) in parts.items():
        for name, style in styles.items():
            curve = sweeps[name][part]
            ax.plot(list(curve), list(curve.values()), style, color=color, ms=3,
                    label=label if style == "-o" else None)
    for name, style in styles.items():
        ax.plot([], [], style, color="0.4", ms=3, label=name)
    ax.set_xlabel("state directions $m$")
    ax.set_ylabel(ylabel)
    ax.set_ylim(-0.02, 1.28)                             # room for the legend above the curves
    ax.set_yticks(np.arange(0, 1.1, 0.2))
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=6.5, loc="upper center", ncol=2, frameon=False, columnspacing=0.9,
              handlelength=1.5, handletextpad=0.5)
    ax.grid(alpha=0.3)
    _int_ticks(ax)
    fig.tight_layout()
    return fig


def stripped_scores(sweeps: dict[str, dict]) -> plt.Figure:
    """fig14, T1: AR(1) after the top ``m`` state directions are removed, nothing cut.
    ``sweeps[kernel][store]`` maps ``m`` to the held-out R² within what is left."""
    return _by_removed(sweeps, {"factual": ("tab:blue", "factual prompts"),
                                "generic": ("tab:green", "generic text")},
                       r"held-out $R^2$ within what is left", "T1: $m$ directions removed")


def split_scores(sweeps: dict[str, dict]) -> plt.Figure:
    """fig15, T5: the explained share of all update variance, inside and outside the top ``m``
    state directions, nothing cut. ``sweeps[kernel][part]`` maps ``m`` to the share."""
    return _by_removed(sweeps, {"persistent": ("tab:red", "inside the $m$ directions"),
                                "complement": ("tab:blue", "outside them")},
                       r"explained share of $\Delta$ variance", "T5: the score split")


def t5_floor(df: pd.DataFrame, *, r2_full: float | None = None, label="") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.8, 3.5))
    ax.plot(df["m"], df["frac_par"], "-o", color="tab:red",
            label="persistent share (top-$m$ state directions)")
    ax.plot(df["m"], df["frac_perp"], "-s", color="tab:blue",
            label="complement share")
    if r2_full is not None:
        ax.axhline(r2_full, color="k", lw=0.8, ls="--",
                   label=rf"$R^2_{{\mathrm{{full}}}}$ = {r2_full:.3f}")
    ax.set_xlabel("# persistent state directions $m$")
    ax.set_ylabel(r"share of total $\Delta$ variance (additive)")
    ax.set_title(f"T5 · persistent vs complement share{(' — ' + label) if label else ''}")
    ax.legend(fontsize=8)
    _int_ticks(ax)
    fig.tight_layout()
    return fig


def crossclass(js: dict[str, Any]) -> plt.Figure:
    """Class-to-class transfer of the decomposition. With a refit table (v1.1 check Q1), a second
    panel shows the same operators after only the intercept is refit on the target class."""
    classes = js["classes"]
    panels = {"matrix": "intercept of the training class"}
    if "matrix_bias_refit" in js:
        panels["matrix_bias_refit"] = "intercept refit on the target class"
    mats = {k: np.array([[js[k][a][b] for b in classes] for a in classes]) for k in panels}
    lo, hi = min(0.0, *(m.min() for m in mats.values())), max(m.max() for m in mats.values())
    side = 0.85 * len(classes)
    fig, axes = plt.subplots(1, len(panels), figsize=(side * len(panels) + 2.0, side + 1.5),
                             squeeze=False, sharey=True, layout="constrained")
    for ax, (k, m) in zip(axes[0], mats.items(), strict=True):
        # 3 decimals so the displayed cells recompute to the quoted means
        im = _annot_heatmap(ax, m, cmap="viridis", vmin=float(lo), vmax=float(hi), fmt="{:.3f}")
        ax.set_xticks(range(len(classes)), classes, rotation=25, ha="right")
        ax.set_xlabel("evaluated on class")
        ax.set_title(panels[k], fontsize=9)
    axes[0][0].set_yticks(range(len(classes)), classes)
    axes[0][0].set_ylabel("operators fit on class")
    fig.colorbar(im, ax=axes[0].tolist(), label="held-out $R^2$")
    return fig


def rho_by_depth(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(df["layer"], df["rho"], "-o", color="tab:red", label=r"$\rho(A_\ell)$")
    if "mean_mod" in df:
        ax.plot(df["layer"], df["mean_mod"], "-s", color="tab:blue", ms=3,
                label=r"mean $|\lambda|$")
    ax.axhline(1.0, color="k", lw=0.8, ls="--", label=r"unit circle ($\rho$=1)")
    ax.set_xlabel(r"layer $\ell$"); ax.set_ylabel(r"spectral radius $\rho(A_\ell)$")
    ax.set_title(r"$A_\ell$ is contractive at every depth"); ax.legend()
    _int_ticks(ax)
    fig.tight_layout()
    return fig


def state_decay(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(df["gap"], df["mean_fro"], "-o", color="tab:purple")
    ax.set_xlabel("depth gap (layers)")
    ax.set_ylabel(r"$\|C(\prod A)B\|_F$  (state-path kernel)")
    ax.set_title(r"State-path kernel by depth gap")
    ax.grid(alpha=0.3)
    _int_ticks(ax)
    fig.tight_layout()
    return fig


def per_lag_frobenius(df: pd.DataFrame) -> plt.Figure:
    pairs = list(dict.fromkeys(df["pair"]))
    lags = sorted(df["lag"].unique())
    width = 0.8 / max(1, len(pairs))
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, pair in enumerate(pairs):
        sub = df[df["pair"] == pair].sort_values("lag")
        ax.bar([x + (i - (len(pairs) - 1) / 2) * width for x in sub["lag"]],
               sub["rel_frobenius"], width=width, label=pair)
    ax.set_xlabel("lag $j$"); ax.set_ylabel(r"relative $\|W_j^A - W_j^B\|_F$")
    ax.set_xticks(list(lags))
    ax.set_title("Per-lag kernel-block distance between bands"); ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def principal_angles(angles: dict, *, space: str = "output") -> plt.Figure:
    pairs = list(angles)
    means = [angles[p][space]["mean_deg"] for p in pairs]
    maxes = [angles[p][space]["max_deg"] for p in pairs]
    xs = np.arange(len(pairs))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(xs, means, width=0.5, color="tab:purple", alpha=0.8, label="mean angle")
    ax.plot(xs, maxes, "k_", ms=18, label="max angle")
    ax.set_xticks(xs, pairs, rotation=15, ha="right")
    ax.set_ylabel("principal angle (deg)"); ax.set_ylim(0, 92)
    ax.axhline(90, color="grey", lw=0.6, ls=":")
    ax.set_title("Output-subspace principal angles between bands (≈orthogonal)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def bootstrap_violin(spreads: dict[str, np.ndarray], between: dict[str, float]) -> plt.Figure:
    """Full within-band bootstrap distributions (violin) vs between-band distances."""
    bands = ("early", "middle", "late")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.violinplot([spreads[nm] for nm in bands], showmeans=True)
    ax.set_xticks(range(1, 4), [f"within-{nm}" for nm in bands])
    colors = {"early-middle": "tab:blue", "middle-late": "tab:orange", "early-late": "tab:green"}
    for key, c in colors.items():
        if key in between:
            ax.axhline(between[key], color=c, lw=1.6, ls="--",
                       label=f"between {key}={between[key]:.3f}")
    ax.set_ylabel("relative Frobenius distance")
    ax.set_title("Within-band bootstrap spread vs between-band distance")
    ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def bootstrap_bars(df: pd.DataFrame) -> plt.Figure:
    """Bootstrap separation as bars (p95 within vs between) — summary fallback."""
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(df))
    within = df[["within_a_p95", "within_b_p95"]].max(axis=1)
    ax.bar(x - 0.2, within, 0.4, color="tab:grey", label="within-band p95 spread")
    ax.bar(x + 0.2, df["between"], 0.4, color="tab:purple", label="between-band distance")
    ax.set_xticks(x, df["pair"], rotation=15, ha="right")
    ax.set_ylabel("relative Frobenius distance")
    ax.set_title("Within-band spread vs between-band distance (bands separated)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def within_vs_cross(conf: pd.DataFrame) -> plt.Figure:
    names = list(conf.columns)
    mat = conf.to_numpy(dtype=float)
    within = np.diag(mat)
    cross = [np.mean([mat[i, j] for j in range(len(names)) if j != i])
             for i in range(len(names))]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x = np.arange(len(names))
    ax.bar(x - 0.2, within, 0.4, label="within-position (diagonal)")
    ax.bar(x + 0.2, cross, 0.4, label="mean cross-position")
    ax.set_xticks(x, names, rotation=20, ha="right"); ax.set_ylabel("held-out $R^2$")
    ax.set_title("Within- vs cross-position reconstruction"); ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def depth_scaling(rows: list[dict], extra_seed_pts: list[dict] | None = None, *,
                  stability: bool = True) -> plt.Figure:
    """The gain against depth; ``stability=False`` leaves out the refit-stability panel."""
    # Prefer the robust λ-knee gap (raw same-λ SSM−baseline difference; review
    # 2026-07-02: gap_max's matched-L0 interpolation is fragile on the saturated
    # Pareto tail — the 160m ±0.015 error bar was that artifact, not seed noise).
    # Falls back to the gap_max stats for pre-review JSONs.
    knee = "knee_mean" in rows[0]
    gm, gs = ("knee_mean", "knee_sd") if knee else ("gap_mean", "gap_sd")
    fig, axes = plt.subplots(1, 2 if stability else 1, squeeze=False,
                             figsize=(12 if stability else 5.8, 4.4))
    axL = axes[0, 0]
    pyth = [r for r in rows if r["family"] == "Pythia"]
    # NB: the Pythia line mixes two TopK suites (70m = eleuther-32k, 160m/410m = mlsae)
    # and depth is confounded with width/params in-family — caption must carry both.
    axL.errorbar([r["L"] for r in pyth], [r[gm] for r in pyth],
                 yerr=[r[gs] for r in pyth], fmt="-o", color="tab:blue", capsize=4,
                 label="Pythia / TopK suites (mean±sd)", zorder=3)
    has_param = "param_mean" in rows[0]
    if has_param:  # v1.1: the same SSM against a per-layer decoder of its own size
        axL.errorbar([r["L"] for r in pyth], [r["param_mean"] for r in pyth],
                     yerr=[r["param_sd"] for r in pyth], fmt="--o", color="tab:blue",
                     markerfacecolor="white", capsize=4, zorder=3,
                     label="open markers: against equal parameters")
    xcol = {"GPT-2": "tab:orange", "Qwen": "tab:green"}
    # the two share their depth and nearly their values: one to either side of it
    beside = {"GPT-2": -0.3, "Qwen": 0.3}
    for r in rows:
        if r["family"] != "Pythia":
            x = r["L"] + beside.get(r["family"], 0)
            axL.scatter([x], [r[gm]], marker="D", s=70,
                        color=xcol.get(r["family"], "tab:orange"), zorder=4,
                        label=f"{r['family']} / {r['suite']}")
            if has_param:
                axL.scatter([x], [r["param_mean"]], marker="D", s=50, facecolors="white",
                            edgecolors=xcol.get(r["family"], "tab:orange"), zorder=4)
    xmax = max(r["L"] for r in rows)
    for r in rows:
        tag = (f"{r[gm]:+.3f}±{r[gs]:.3f}" if r["n_seeds"] > 1 else f"{r[gm]:+.3f}")
        # Qwen's Phase-3 runs on the 12L SAE-coverage prefix of a 24-layer model — its
        # x-position is modeled-prefix length, not model depth (4th-pass review).
        if r["family"] == "Qwen":
            tag += "\n(12L prefix of a 24L model)"
        # rightmost point: label to the left or it clips outside; GPT-2 too, because it
        # shares its depth and nearly its value with the Qwen prefix
        left = r["L"] == xmax or r["family"] == "GPT-2"
        dy = -2 if left else -16
        axL.annotate(f"{r['label']}\n{tag}", (r["L"] + beside.get(r["family"], 0), r[gm]),
                     textcoords="offset points", xytext=(-8, dy) if left else (8, dy),
                     ha="right" if left else "left", fontsize=8)
    axL.axhline(0, color="k", lw=0.8)
    axL.set_xlabel("depth $L$ (layers)")
    axL.set_ylabel(
        rf"SSM − per-layer-baseline $R^2$ gap at $\lambda_{{L1}}$={rows[0].get('knee_lambda', 1):g}"
        if knee else r"max SSM − per-layer-baseline $R^2$ gap")
    # The title makes no claim: growth is a within-Pythia statement (depth is confounded with
    # width/params in-family, and 12L points of other families reach the 24L level).
    axL.set_title("The SSM's gain over a per-layer decoder, against depth")
    axL.margins(y=0.10)
    axL.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    axL.grid(alpha=0.3)
    # tick exactly the depths that exist (6/12/24) — the auto locator puts ticks
    # at 7.5/12.5 on this axis, which reads as non-integer layer counts.
    for a in axes[0]:
        a.set_xticks(sorted({r["L"] for r in rows}))
    if not stability:
        fig.tight_layout()
        return fig

    axR = axes[0, 1]
    for sae_type, color in (("TopK", "tab:blue"), ("L1", "tab:orange")):
        pts = [r for r in rows if r.get("sae_type") == sae_type]
        axR.scatter([r["L"] for r in pts], [r["seed"] for r in pts], s=70, color=color,
                    label=f"{sae_type} SAEs")
    for r in rows:
        left = r["L"] == xmax
        axR.annotate(f"{r['label']}\n{r['seed']:.2f}", (r["L"], r["seed"]),
                     textcoords="offset points", xytext=(-6, -4) if left else (6, -4),
                     ha="right" if left else "left", fontsize=8)
    if extra_seed_pts:
        # E2's within-model contrast (trained dictionaries on the primary model's own
        # activations): the zoo suites alone confound dictionary type with model
        # family, so the controlled pair is starred in (10th-pass review).
        for r in extra_seed_pts:
            color = {"TopK": "tab:blue", "L1": "tab:orange"}[r["sae_type"]]
            axR.scatter([r["L"]], [r["seed"]], marker="*", s=170, color=color,
                        edgecolor="k", linewidth=0.6, zorder=4)
            axR.annotate(f"{r['label']}\n{r['seed']:.2f}", (r["L"], r["seed"]),
                         textcoords="offset points", xytext=(-9, -4),
                         ha="right", fontsize=8)
        # No run codenames in figure text ("E2" is defined nowhere in the paper);
        # the E2 provenance lives in this comment and the tracker (11th-pass review).
        axR.scatter([], [], marker="*", s=110, color="lightgray", edgecolor="k",
                    linewidth=0.6, label="trained on own activations")
    axR.axhline(0.7, color="tab:red", ls="--", lw=1, label="0.7 bar")
    axR.set_xlabel("depth $L$ (layers)"); axR.set_ylabel("refit match@0.7")
    # "not depth" is the honest half; "source type" would overclaim — the 6L
    # EleutherAI TopK point sits at 0.99 (stable), so stability tracks the
    # specific source dictionary, not TopK-vs-L1 as a class (7th-pass review).
    axR.set_ylim(0, 1.05); axR.set_title("Refit stability tracks the source dictionary, not depth")
    axR.legend(fontsize=8, loc="center left"); axR.grid(alpha=0.3)
    fig.tight_layout()
    return fig


_PROBE_ARMS = [  # fixed order + style per arm; identity never rides on color alone
    ("state", "tab:blue", "-o", r"SSM state $z_\ell$"),
    ("code_pca", "tab:orange", "-s", r"PCA-32($u_\ell$) per-layer code"),
    ("code_prefix_pca", "tab:green", "-^", r"PCA-32($u_{\leq\ell}$) prefix superset"),
    ("resid_pca", "gray", "--", r"PCA-32($v_\ell$) raw residual (reference)"),
]


_PROBE_CAUSAL_ARMS = [  # (arm, color, style, width, alpha, label); see state_probe_causal
    ("state", "tab:blue", "-", 1.0, 0.45,
     r"state $z_\ell$ — whole-trajectory codes"),
    ("feed_image", "tab:orange", "-", 1.0, 0.45,
     r"feedthrough image of $u_\ell$ — whole-trajectory codes"),
    ("state_causal", "tab:blue", "-o", 1.6, 1.0,
     r"state $z_\ell$ — codes from $\Delta_{<\ell}$"),
    ("feed_prev_causal", "tab:orange", "-s", 1.6, 1.0,
     r"feedthrough image of $u_{\ell-1}$ — codes from $\Delta_{<\ell}$"),
    ("prefix_pca_causal", "tab:green", "-^", 1.6, 1.0,
     r"PCA-32 of $u_{<\ell}$ — codes from $\Delta_{<\ell}$"),
    ("resid_pca", "gray", "--", 1.1, 0.8, r"PCA-32($v_\ell$) raw residual (reference)"),
]


def state_probe_causal(dfs: dict[str, pd.DataFrame], *, majority: float | None = None,
                       notes: dict[str, str] | None = None) -> plt.Figure:
    """The state probe with depth-causal codes, one panel per dictionary (repo fig16).

    v1.1 check A: thick lines use codes inferred against Δ_0 … Δ_{ℓ-1} only, so no
    arm sees the write it should precede; thin lines are the recorded probe (codes fit
    to the whole trajectory). ``dfs``: panel title -> ``state_probe_causal.csv``
    frame. ``notes``: panel title -> in-panel text (the CI'd mid-band contrasts).
    """
    n = len(dfs)
    fig, axes = plt.subplots(1, n, figsize=(FULL / 2 * n, 4.9), squeeze=False, sharey=True)
    for i, (ax, (title, df)) in enumerate(zip(axes[0], dfs.items(), strict=True)):
        for arm, color, style, lw, alpha, label in _PROBE_CAUSAL_ARMS:
            sub = df[df["arm"] == arm].sort_values("layer")
            ax.plot(sub["layer"], sub["object_top1"], style, color=color, ms=3.5,
                    lw=lw, alpha=alpha, label=label)
        if majority is not None:
            ax.axhline(majority, color="k", lw=0.7, ls=":",
                       label=f"majority class ({majority:.2f})")
        ax.set_xlabel(r"layer $\ell$")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.set_ylim(0.05, 1.1)                  # the notes sit above the curves
        _int_ticks(ax)
        if i == 0:
            st = df[df["arm"] == "state"].sort_values("layer")["object_top1"].to_numpy()
            ax.annotate(r"$\ell$=17: the whole-trajectory state's jump" "\n"
                        "is look-ahead to the write at $\\ell$=17",
                        xy=(17, st[17]), xytext=(13.5, 0.22), fontsize=7.5,
                        color="dimgray", ha="center", bbox=_NOTE_BBOX,
                        arrowprops={"arrowstyle": "->", "color": "dimgray", "lw": 0.8})
        if notes and title in notes:
            ax.text(0.02, 0.97, notes[title], transform=ax.transAxes, fontsize=7.5,
                    color="dimgray", ha="left", va="top", bbox=_NOTE_BBOX)
    axes[0][0].set_ylabel("answer identity top-1 (205-way, test)")
    fig.legend(*axes[0][0].get_legend_handles_labels(), frameon=False, fontsize=7.5, ncol=2,
               loc="lower center")
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    return fig


def state_probe(dfs: dict[str, pd.DataFrame], *, majority: float | None = None,
                mid_notes: dict[str, str] | None = None) -> plt.Figure:
    """R7 state-probe panels, one per source dictionary (repo fig16).

    Per-layer 205-way answer-identity top-1 accuracy of the identical linear probe
    on four dimension-matched (d=32) arms. ``dfs``: panel title -> state_probe.csv
    frame. ``mid_notes``: panel title -> the CI'd mid-band state−code contrast.
    """
    n = len(dfs)
    fig, axes = plt.subplots(1, n, figsize=(5.6 * n, 4.2), squeeze=False, sharey=True)
    for i, (ax, (title, df)) in enumerate(zip(axes[0], dfs.items(), strict=True)):
        for arm, color, style, label in _PROBE_ARMS:
            sub = df[df["arm"] == arm].sort_values("layer")
            ax.plot(sub["layer"], sub["object_top1"], style, color=color, ms=4,
                    lw=1.4 if arm != "resid_pca" else 1.1, label=label,
                    alpha=1.0 if arm != "resid_pca" else 0.8)
        if majority is not None:
            ax.axhline(majority, color="k", lw=0.7, ls=":",
                       label=f"majority class ({majority:.2f})")
        ax.set_xlabel(r"layer $\ell$")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        _int_ticks(ax)
        if i == 0:  # the jump is in both panels; one note is enough (clutter)
            st = df[df["arm"] == "state"].sort_values("layer")["object_top1"].to_numpy()
            ax.annotate(r"$\ell$=17: answer-promotion write",
                        xy=(17, st[17]), xytext=(10.5, 0.72), fontsize=7,
                        color="dimgray", ha="center", bbox=_NOTE_BBOX,
                        arrowprops={"arrowstyle": "->", "color": "dimgray", "lw": 0.8})
        if mid_notes and title in mid_notes:
            # upper-left is the one region the (low-starting) curves never reach
            ax.text(0.02, 0.97, mid_notes[title], transform=ax.transAxes, fontsize=7,
                    color="dimgray", ha="left", va="top", bbox=_NOTE_BBOX)
    axes[0][0].set_ylabel("answer identity top-1 (205-way, test)")
    axes[0][0].legend(fontsize=7, loc="lower right")  # empty in both panels
    # "mid-depth", not "early/mid": the early-band edge is significant only under
    # the L1 source (null under MLSAE) — the caption carries the split (10th pass).
    fig.suptitle("The 32-dim SSM state out-decodes dimension-matched code summaries "
                 "at mid-depth", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig
