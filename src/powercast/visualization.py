"""Small, consistent plotting utilities for research notebooks."""

from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

INK = "#243447"
MUTED = "#667085"
GRID = "#D9E1E8"
BLUE = "#2F6690"
BLUE_LIGHT = "#8DB7D5"
GOLD = "#D8A03D"
ORANGE = "#D97732"
GREEN = "#4F8A5B"
RED = "#A55252"
PURPLE = "#7665A8"
NEUTRAL = "#A7B0BA"

SEASON_COLORS = {
    "Winter": BLUE,
    "Spring": GREEN,
    "Summer": GOLD,
    "Autumn": RED,
}


def set_research_style() -> None:
    """Apply a restrained publication-style Matplotlib theme."""

    mpl.rcParams.update(
        {
            "figure.figsize": (10.5, 6.0),
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.titlesize": 15,
            "axes.titleweight": "semibold",
            "axes.titlepad": 14,
            "axes.labelsize": 11,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": GRID,
            "grid.alpha": 0.65,
            "grid.linewidth": 0.7,
            "grid.linestyle": "-",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "lines.linewidth": 2.0,
            "lines.markersize": 5.0,
            "legend.frameon": False,
            "legend.fontsize": 9.5,
            "legend.title_fontsize": 9.5,
        }
    )


def format_mw_axis(axis: mpl.axis.Axis) -> None:
    """Format an axis in comma-separated megawatts."""

    axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))


def save_figure(
    figure: Figure,
    filename: str,
    *,
    directory: Path = Path("reports/figures"),
    pdf: bool = False,
) -> tuple[Path, Path | None]:
    """Save a tightly bounded 300-DPI PNG and, optionally, a vector PDF."""

    directory.mkdir(parents=True, exist_ok=True)
    png_path = directory / filename
    figure.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    pdf_path = None
    if pdf:
        pdf_path = png_path.with_suffix(".pdf")
        figure.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    return png_path, pdf_path
