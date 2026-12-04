#!/usr/bin/env python3
"""
Step 6: plot thickness_change_and_rmsd_by_depth (SI) from the step-5 outputs.

  (a) relative slab thickness change |t_FP - t_DFT| / t_DFT per slab, histogram for each model (0.5 % bins on
      0-20 %; percentages are of all slabs, so the few beyond 20 % are off the axis)
  (b) RMSD of the from-initial FP relaxation from the DFT-relaxed slab vs depth, for each model (all atoms,
      drift removed: rms_disp of data/5_rmsd_by_depth.csv)
"""

import argparse
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.ticker import AutoMinorLocator, FuncFormatter
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
REPO_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_FIGURES_DIR = os.path.join(REPO_DIR, "..", "..", "figures")   # repository figures/
THICKNESS_CSV = os.path.join(REPO_DIR, "data", "5_slab_thickness_change.csv")
RMSD_CSV = os.path.join(REPO_DIR, "data", "5_rmsd_by_depth.csv")
MODEL_ORDER = ["mace-mp0", "mace-mpa", "mace-omat"]
MODEL_DISPLAY_NAMES = {"mace-mp0": "MACE-MP-0", "mace-mpa": "MACE-MPA-0", "mace-omat": "MACE-OMat-0"}
BIN_WIDTH = 0.5                # % of the DFT thickness
MAX_THICKNESS_CHANGE = 20.0    # %, x-axis limit (~99 % of slabs)


def set_rc_params(font_family="arial"):
    """Set matplotlib parameters for consistent plot styling (as in step 4)"""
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


def ylabel_right_x(ax):
    """x of the right edge of ax's y-axis title, in ax's axes coordinates."""
    box = ax.yaxis.label.get_window_extent(ax.figure.canvas.get_renderer())
    return ax.transAxes.inverted().transform((box.x1, 0))[0]


def main():
    parser = argparse.ArgumentParser(description="Plot slab thickness change and RMSD vs depth")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_FIGURES_DIR)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    thickness = pd.read_csv(THICKNESS_CSV)
    rmsd = pd.read_csv(RMSD_CSV)
    rmsd = rmsd[rmsd["group"] == "all"]

    set_rc_params()
    cmap = plt.colormaps["plasma"]
    # plasma trimmed to 0.12-0.88: truer purple, yellow visible on white
    colors = [cmap(0.12 + 0.76 * i / max(1, len(MODEL_ORDER) - 1)) for i in range(len(MODEL_ORDER))]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(20, 8.5))

    bins = np.arange(0, MAX_THICKNESS_CHANGE + BIN_WIDTH / 2, BIN_WIDTH)
    for k, model in enumerate(MODEL_ORDER):
        values = 100 * thickness.loc[thickness["model"] == model, "thickness_change_rel"].abs().to_numpy()
        if values.size == 0:
            raise ValueError(f"No thickness changes for {model} in {THICKNESS_CSV}")
        ax_a.hist(values, bins=bins,
                  weights=np.full(values.size, 1 / values.size), histtype="bar", alpha=0.5,
                  edgecolor="black", linewidth=0.8, color=colors[k],
                  label=f"{MODEL_DISPLAY_NAMES[model]} (MedAPE = {np.median(values):.1f}%)")
        print(f"{model}: {values.size:,} slabs, median |relative thickness change| {np.median(values):.2f} %, "
              f"{(values > MAX_THICKNESS_CHANGE).sum()} beyond {MAX_THICKNESS_CHANGE:g} %")
    ax_a.legend(loc="upper right", handlelength=1.5, frameon=True, fancybox=True, shadow=True)
    ax_a.set_xlim(0, MAX_THICKNESS_CHANGE)
    ax_a.xaxis.set_minor_locator(AutoMinorLocator())
    ax_a.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{100 * value:g}%"))
    ax_a.yaxis.set_minor_locator(AutoMinorLocator())
    ax_a.set_ylim(bottom=0)
    ax_a.set_xlabel(r"$|t_{\mathrm{FP}} - t_{\mathrm{DFT}}|\,/\,t_{\mathrm{DFT}}$ (%)", size=28)
    ax_a.set_ylabel(r"$N_{\mathrm{slabs}}\,/\,N_{\mathrm{total}}$ (%)", size=28)

    for k, model in enumerate(MODEL_ORDER):
        curve = rmsd[rmsd["model"] == model].sort_values("depth")
        ax_b.plot(curve["depth"], curve["rms_disp"], color=colors[k], lw=4.5, zorder=4,
                  label=MODEL_DISPLAY_NAMES[model],
                  path_effects=[pe.Stroke(linewidth=5.1, foreground="black"), pe.Normal()])
    ax_b.set_xlim(rmsd["depth_lo"].min(), rmsd["depth_hi"].max())
    ax_b.set_ylim(bottom=0)
    ax_b.set_xlabel(r"Depth below surface ($\mathrm{\AA}$)", size=28)
    ax_b.set_ylabel(r"RMSD ($\mathrm{\AA}$)", size=28)
    ax_b.legend(loc="upper right", frameon=True, fancybox=True, shadow=True)
    ax_b.xaxis.set_minor_locator(AutoMinorLocator())
    ax_b.yaxis.set_minor_locator(AutoMinorLocator())

    for ax in (ax_a, ax_b):
        ax.set_axisbelow(True)
        ax.grid(True, alpha=0.3, axis="y")
        ax.set_facecolor("white")
    fig.subplots_adjust(wspace=0.3)
    fig.canvas.draw()                                # lay out the y-axis titles before measuring them
    for ax, panel in ((ax_a, "(a)"), (ax_b, "(b)")):
        ax.text(ylabel_right_x(ax), 1.03, panel, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=28, fontweight="bold", clip_on=False)

    save_path = os.path.join(args.output_dir, "thickness_change_and_rmsd_by_depth.png")
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"figure saved to {save_path}")


if __name__ == "__main__":
    main()
