# -*- coding: utf-8 -*-
"""
Publication-Grade Matplotlib Plotting Style Configuration.
Ensures 300 DPI, serif typography, and an accessible colorblind-safe palette (Okabe-Ito).
"""

from typing import Dict, List, Optional
import matplotlib as mpl
import matplotlib.pyplot as plt
from pathlib import Path


# ==============================================================================
# Okabe-Ito Colorblind-Safe Palette (Wong, 2011; Nature Methods 8, 441)
# ==============================================================================
OKABE_ITO: Dict[str, str] = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "grey": "#7F7F7F",
    "light_grey": "#D3D3D3",
}

PALETTE_ORDER: List[str] = [
    OKABE_ITO["blue"],
    OKABE_ITO["vermilion"],
    OKABE_ITO["bluish_green"],
    OKABE_ITO["orange"],
    OKABE_ITO["reddish_purple"],
    OKABE_ITO["sky_blue"],
    OKABE_ITO["black"],
    OKABE_ITO["grey"],
]


def set_publication_style() -> None:
    """
    Applies publication-grade rcParams for clean, high-impact academic figures.
    Features:
      - 300 DPI resolution
      - Serif typography with mathtext support
      - Consistent font hierarchy (10pt - 14pt)
      - Subtle, non-intrusive gridlines
      - Colorblind-safe default color cycle
    """
    plt.style.use("default")  # Reset to clean baseline

    rc_params = {
        # Figure properties
        "figure.figsize": (8.5, 5.0),
        "figure.dpi": 300,
        "figure.autolayout": True,
        "figure.facecolor": "#FFFFFF",
        "figure.edgecolor": "#FFFFFF",

        # Font and text properties
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman", "Liberation Serif"],
        "font.size": 10.0,
        "axes.titlesize": 12.0,
        "axes.titleweight": "bold",
        "axes.titlepad": 10.0,
        "axes.labelsize": 10.5,
        "axes.labelweight": "normal",
        "axes.labelcolor": "#1A1A1A",
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,

        # Mathematical text
        "mathtext.fontset": "cm",  # Computer Modern for LaTeX-like math

        # Axes & Spines
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,     # Tufte-style clean plot
        "axes.spines.right": False,
        "axes.prop_cycle": mpl.cycler(color=PALETTE_ORDER),

        # Grid lines
        "axes.grid": True,
        "axes.grid.which": "major",
        "grid.color": "#E5E5E5",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.8,

        # Ticks
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 4.0,
        "ytick.major.size": 4.0,
        "xtick.color": "#333333",
        "ytick.color": "#333333",

        # Legend
        "legend.fontsize": 9.0,
        "legend.frameon": True,
        "legend.framealpha": 0.95,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#CCCCCC",
        "legend.fancybox": False,

        # Saving figures
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "savefig.format": "png",
        "savefig.transparent": False,
    }

    mpl.rcParams.update(rc_params)


def get_color(name: str) -> str:
    """Returns hex code for a named Okabe-Ito color."""
    return OKABE_ITO.get(name.lower(), OKABE_ITO["blue"])


def get_palette() -> List[str]:
    """Returns the ordered list of colorblind-safe hex codes."""
    return list(PALETTE_ORDER)


def save_figure(fig: plt.Figure, filepath: str, dpi: int = 300, save_pdf: bool = True) -> None:
    """
    Saves a figure to disk at 300 DPI (PNG) and optionally vector format (PDF).
    
    Parameters:
      fig: matplotlib Figure object
      filepath: target path (e.g. results/figures/forecast_comparison.png)
      dpi: dots per inch resolution (default 300)
      save_pdf: whether to save an accompanying vector PDF version
    """
    out_path = Path(filepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Save PNG
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")

    # Save accompanying vector PDF if requested
    if save_pdf and out_path.suffix.lower() != ".pdf":
        pdf_path = out_path.with_suffix(".pdf")
        fig.savefig(pdf_path, format="pdf", bbox_inches="tight")


# Auto-configure on import
set_publication_style()
