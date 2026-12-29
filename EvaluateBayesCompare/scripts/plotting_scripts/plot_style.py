import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

# ── Canvas & axes ──────────────────────────────────────────────
FIGURE_WIDTH = 7.0  # 7.0 / 2  # 3.5 inches (single column); use 7.0 for double
FIGURE_HEIGHT = 3  # inches
AXIS_LINEWIDTH = 1.0  # pt — all four spines

# ── Typography ─────────────────────────────────────────────────
FONT_FAMILY = "sans-serif"
FONT_SIZE_LABEL = 12  # axis labels (x/y)
FONT_SIZE_TICK = 10  # tick labels
FONT_SIZE_TITLE = 14
FONT_SIZE_LEGEND = 12

# ── Lines & markers ────────────────────────────────────────────
LINE_WIDTH = 2
MARKER_SIZE = 4
CAP_SIZE = 3  # error bar cap size

# ── Color palette ──────────────────────────────────────────────
first_colors = ["#D6D69B", "#F0CE71", "#E09851", "#E26038", "#C92A22", "#8C011F"]
second_colors = [
    "#7BB9C9",
    "#61D0F8",
    "#02B9FC",
    "#097AC5",
    "#043F86",
    "#03063B",
    "#404386",
    "#6456A6",
]
PALETTE = np.hstack([first_colors, second_colors])


def apply_style(
    font_size=FONT_SIZE_TICK,
    labelsize=FONT_SIZE_LABEL,
    titlesize=FONT_SIZE_TITLE,
    axislinewidth=AXIS_LINEWIDTH,
    linewidth=LINE_WIDTH,
    markersize=MARKER_SIZE,
):
    """Call once at the top of every plotting script."""
    mpl.rcParams.update(
        {
            # Font
            "font.family": FONT_FAMILY,
            "font.size": font_size,
            "axes.labelsize": labelsize,
            "axes.titlesize": titlesize,
            "xtick.labelsize": FONT_SIZE_TICK,
            "ytick.labelsize": FONT_SIZE_TICK,
            "legend.fontsize": FONT_SIZE_LEGEND,
            # Axes
            "axes.linewidth": AXIS_LINEWIDTH,
            "axes.spines.top": False,
            "axes.spines.right": False,
            # Ticks
            "xtick.major.width": axislinewidth,
            "ytick.major.width": axislinewidth,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            # Lines
            "lines.linewidth": linewidth,
            "lines.markersize": markersize,
            # Layout
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.transparent": True,
        }
    )


def get_fig(height=FIGURE_HEIGHT, width=FIGURE_WIDTH):
    """Convenience wrapper — returns a consistently sized (fig, ax)."""
    return plt.subplots(figsize=(width, height))
