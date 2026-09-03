import matplotlib.colors as mcolors
import numpy as np
import matplotlib.pyplot as plt


def plot_fisher_heatmap(
    sensitivity,
    param_names,
    instrument_names,
    normalise="column",       # "column", "row", "total", or None
    log_scale=False,
    vmin=None,
    figsize=None,
    cmap="viridis",
    title=None,
    param_labels=None,
    instrument_labels=None,
):
    """
    Plot a heatmap of per-instrument, per-parameter log-likelihood variance.

    Parameters
    ----------
    sensitivity : np.ndarray, shape (n_params, n_instruments)
        Raw variance of log-likelihood per parameter (rows) and instrument (cols).
    param_names : list of str
    instrument_names : list of str
    normalise : "column" | "row" | "total" | None
        column : each instrument sums to 1 — "which param drives this detector?"
        row    : each param sums to 1    — "which detector constrains this param?"
        total  : global sum = 1
        None   : raw values
    log_scale : bool
        Use LogNorm for the colormap.
    vmin : float or None
        Minimum value for LogNorm (e.g. 1e-3). Ignored if log_scale=False.
    """
    data = sensitivity.copy().astype(float)

    # ── normalise ─────────────────────────────────────────────────────────────
    if normalise == "column":
        col_sums = data.sum(axis=0, keepdims=True)
        col_sums[col_sums == 0] = 1
        data /= col_sums
        cbar_label = "Fraction of column (per instrument)"
    elif normalise == "row":
        row_sums = data.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        data /= row_sums
        cbar_label = "Fraction of row (per parameter)"
    elif normalise == "total":
        total = data.sum()
        data /= total if total > 0 else 1
        cbar_label = "Fraction of total variance"
    else:
        cbar_label = "Var(log L)"

    # ── color norm ────────────────────────────────────────────────────────────
    _vmin = 0
    if log_scale:
        _vmin = vmin if vmin is not None else max(data[data > 0].min() * 0.1, 1e-6)
        _vmax = data.max()
        norm = mcolors.LogNorm(vmin=_vmin, vmax=_vmax)
    else:
        norm = None

    # ── labels ────────────────────────────────────────────────────────────────
    xlabels = instrument_labels if instrument_labels is not None else instrument_names
    ylabels = param_labels      if param_labels      is not None else param_names

    n_params, n_inst = data.shape
    if figsize is None:
        figsize = (max(6, n_inst * 0.9), max(4, n_params * 0.7))

    fig, ax = plt.subplots(figsize=figsize)

    im = ax.imshow(data, aspect="auto", cmap=cmap, norm=norm)

    # ── axes ──────────────────────────────────────────────────────────────────
    ax.set_xticks(np.arange(n_inst))
    ax.set_yticks(np.arange(n_params))
    ax.set_xticklabels(xlabels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(ylabels, fontsize=9)
    ax.set_xlabel("Instrument")
    ax.set_ylabel("Parameter")

    # ── annotations ───────────────────────────────────────────────────────────
    thresh = data.max() / 2.0
    for i in range(n_params):
        for j in range(n_inst):
            val = data[i, j]
            color = "white" if (not log_scale and val < thresh) else "black"
            if log_scale:
                visible = val > _vmin
                text = f"{val:.2e}" if visible else ""
                color = "white" if (val > np.sqrt(_vmin)) else "black"

            else:
                text = f"{val:.2f}"
            ax.text(j, i, text, ha="center", va="center",
                    fontsize=7, color=color)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label(cbar_label, fontsize=9)

    if title:
        ax.set_title(title, fontsize=11)

    fig.tight_layout()
    return fig, ax