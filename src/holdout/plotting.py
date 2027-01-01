"""Chart style following the dataviz skill: thin marks, hairline grid, text tokens, validated palette."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"   # validated categorical slots 1-3


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.size": 11,
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": GRID, "grid.linewidth": 1.0, "axes.axisbelow": True,
        "xtick.major.size": 0, "ytick.major.size": 0, "lines.linewidth": 2,
        "legend.frameon": False, "axes.titlelocation": "left", "axes.titleweight": "semibold",
        "axes.titlesize": 13,
    })


def new_fig(w: float = 8.0, h: float = 4.6):
    style()
    fig, ax = plt.subplots(figsize=(w, h))
    return fig, ax


def finish(fig, path, title: str, subtitle: str | None = None, note: str | None = None, wrap: int = 60) -> None:
    """Left-aligned wrapped title + subtitle above the plot, optional source note below."""
    import textwrap

    lines = textwrap.wrap(title, wrap)
    h = fig.get_size_inches()[1]
    y = 0.99
    fig.text(0.01, y, "\n".join(lines), ha="left", va="top", fontsize=14, fontweight="bold", color=INK, linespacing=1.25)
    top_in = 0.12 + 0.27 * len(lines)
    if subtitle:
        fig.text(0.01, 1 - top_in / h, subtitle, ha="left", va="top", fontsize=10.5, color=INK2)
        top_in += 0.34
    if note:
        fig.text(0.01, 0.01, note, ha="left", va="bottom", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.05 if note else 0, 1, 1 - (top_in + 0.1) / h))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
