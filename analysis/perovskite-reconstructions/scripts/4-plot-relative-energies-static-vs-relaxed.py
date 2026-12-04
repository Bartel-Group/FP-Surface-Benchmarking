#!/usr/bin/env python3
"""
Step 4: plot MACE-OMat-0 surface energies and rankings of the reconstructions, static vs relaxed, side by side.

  (a) static predictions on the DFT-relaxed slabs
  (b) predictions after MACE-OMat-0 relaxation

Markers give the reconstruction (CE, Check, Stripe, Zigzag); colours whether MACE-OMat-0 ranks that slab as DFT does
within its compound (green), ranks it higher, i.e. less stable (blue, overpredicted), or lower (red, underpredicted).
Reads data/3_surface_energies.json; saves figures/relative_energies_static_vs_relaxed.png.
"""

import argparse
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.stats import kendalltau

from pydmclab.plotting.utils import get_label

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
ANALYSIS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_INPUT = os.path.join(ANALYSIS_DIR, "data", "3_surface_energies.json")
DEFAULT_OUTPUT_DIR = os.path.join(ANALYSIS_DIR, "..", "..", "figures")
PANELS = (("(a)", "Static", "static"), ("(b)", "Relaxed", "relaxed"))
# Compound order of Mochizuki et al. (2023), with the elements used for the labels
COMPOUNDS = [
    ("KNbO3", ["K", "Nb", "O"]),
    ("NaTaO3", ["Na", "Ta", "O"]),
    ("KTaO3", ["K", "Ta", "O"]),
    ("CaTiO3", ["Ca", "Ti", "O"]),
    ("SrTiO3", ["Sr", "Ti", "O"]),
    ("BaTiO3", ["Ba", "Ti", "O"]),
    ("BaZrO3", ["Ba", "Zr", "O"]),
    ("YAlO3", ["Y", "Al", "O"]),
    ("LaGaO3", ["La", "Ga", "O"]),
]
SLAB_MARKERS = {"CE": "P", "Check": "X", "Stripe": "s", "Zigzag": "D"}
RANK_COLORS = {"Correct": "g", "Overpredicted": "b", "Underpredicted": "r"}
ENERGY_SCALE = 1000.0          # eV/A^2 -> meV/A^2


def set_rc_params(font_family="arial"):
    """Set matplotlib parameters for consistent plot styling (as in the paper figure scripts)"""
    params = {
        "axes.linewidth": 2,
        "axes.unicode_minus": False,
        "figure.dpi": 300,
        "font.size": 24,
        "font.family": font_family,
        "legend.frameon": False,
        "legend.handletextpad": 0.4,
        "legend.handlelength": 1,
        "legend.fontsize": 22,
        "mathtext.default": "regular",
        "savefig.bbox": "tight",
        "xtick.labelsize": 28,
        "ytick.labelsize": 28,
        "xtick.major.size": 8,
        "ytick.major.size": 8,
        "xtick.major.width": 2,
        "ytick.major.width": 2,
        "xtick.minor.size": 4,
        "ytick.minor.size": 4,
        "xtick.minor.width": 2,
        "ytick.minor.width": 2,
        "xtick.bottom": True,
        "ytick.left": True,
        "axes.edgecolor": "black",
        "figure.figsize": [10, 10],
    }
    for p in params:
        mpl.rcParams[p] = params[p]
    return params


def rank_category(slab):
    if slab["rank_pred"] == slab["rank_dft"]:
        return "Correct"
    return "Overpredicted" if slab["rank_dft"] < slab["rank_pred"] else "Underpredicted"


def draw_panel(ax, data):
    """Plot every slab at its compound's x position; print ranking statistics."""
    counts = dict.fromkeys(RANK_COLORS, 0)
    for formula, elements in COMPOUNDS:
        label = get_label(formula, elements)
        for ordering, slab in data[formula].items():
            category = rank_category(slab)
            counts[category] += 1
            ax.plot(label, ENERGY_SCALE * slab["e_surf"], SLAB_MARKERS[ordering], color=RANK_COLORS[category],
                    markersize=20, markeredgewidth=2, markeredgecolor="black", alpha=0.75)
    for category, count in counts.items():
        print(f"  {category}: {count}")
    for formula, _ in COMPOUNDS:
        slabs = data[formula].values()
        tau, _ = kendalltau([s["rank_dft"] for s in slabs], [s["rank_pred"] for s in slabs])
        print(f"  Kendall tau {formula}: {tau:.3f}")

    ax.set_xlim(-0.7, len(COMPOUNDS) - 0.3)          # room for the end compound names
    ax.yaxis.set_minor_locator(mpl.ticker.AutoMinorLocator())
    ax.set_axisbelow(True)
    ax.grid(True, alpha=0.3, axis="y")
    for i, tick_label in enumerate(ax.get_xticklabels()):  # stagger the compound names so they don't overlap
        tick_label.set_y(0 if i % 2 == 0 else -0.07)


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--input", default=DEFAULT_INPUT, help="step-3 output")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as handle:
        surface_energies = json.load(handle)

    set_rc_params()
    fig, axes = plt.subplots(1, 2, figsize=(22, 9), sharey=True, gridspec_kw={"wspace": 0.1})
    for ax, (_, title, key) in zip(axes, PANELS):
        print(f"\n{title}:")
        draw_panel(ax, surface_energies[key])
        ax.set_title(title, fontsize=28, pad=12)
    axes[0].set_ylabel(r"$\gamma$ (meV/$\mathrm{\AA}^2$)", size=28)

    slab_handles = [
        plt.Line2D([0], [0], marker=marker, color="w", markerfacecolor="black", markersize=18, label=label)
        for label, marker in SLAB_MARKERS.items()
    ]
    rank_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=color, markeredgecolor="black",
                   markersize=18, label=label)
        for label, color in RANK_COLORS.items()
    ]
    legend_slab = axes[1].legend(handles=slab_handles, loc="upper left", bbox_to_anchor=(1.03, 1.0),
                                 frameon=True, fancybox=True, shadow=True)
    axes[1].add_artist(legend_slab)
    fig.canvas.draw()                                # ranking legend directly below the slab legend
    slab_box = legend_slab.get_window_extent(fig.canvas.get_renderer()).transformed(axes[1].transAxes.inverted())
    axes[1].legend(handles=rank_handles, loc="upper left", bbox_to_anchor=(1.03, slab_box.y0 - 0.03),
                   frameon=True, fancybox=True, shadow=True)

    fig.canvas.draw()                                # lay out the y-axis title before measuring it
    title_box = axes[0].yaxis.label.get_window_extent(fig.canvas.get_renderer())
    label_x = (axes[0].transAxes.inverted().transform((title_box.x1, 0))[0], -0.02)
    for ax, x, (panel, _, _) in zip(axes, label_x, PANELS):
        ax.text(x, 1.01, panel, transform=ax.transAxes, ha="right", va="bottom", fontsize=28,
                fontweight="bold", clip_on=False)

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "relative_energies_static_vs_relaxed.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
