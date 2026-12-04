#!/usr/bin/env python3
"""
Step 4: plot force_error_and_coordination_by_depth (force error and coordination vs depth) from the step-3 sums.

  (a) force error |F_FP - F_DFT| vs depth for each model (all atoms), with the OC22 convergence criterion
  (b) cation-O coordination (fraction of bulk) vs depth for cations

Each curve point is a pooled mean over all atoms in the 0.25 A depth bin.
The plotted values are also written to data/4_force_error_and_coordination_by_depth_values.csv.
"""

import argparse
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.ticker import AutoMinorLocator
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
REPO_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_FIGURES_DIR = os.path.join(REPO_DIR, "..", "..", "figures")   # repository figures/
DATA = os.path.join(REPO_DIR, "data", "3_depth_profiles.npz")
VALUES_CSV = os.path.join(REPO_DIR, "data", "4_force_error_and_coordination_by_depth_values.csv")
MODEL_ORDER = ["mace-mp0", "mace-mpa", "mace-omat"]
MODEL_DISPLAY_NAMES = {"mace-mp0": "MACE-MP-0", "mace-mpa": "MACE-MPA-0", "mace-omat": "MACE-OMat-0"}
CATION = 1                     # group index in the step-3 sums (0 = O, 1 = cation)
OC22_FMAX = 0.05               # eV/A


def set_rc_params(font_family="arial"):
    """Set matplotlib parameters for consistent plot styling"""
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


def pooled_mean(num, den):
    """Pooled mean sum(num) / sum(den) over compositions, per depth bin."""
    return num.sum(0) / den.sum(0)


def main():
    parser = argparse.ArgumentParser(description="Plot force error and coordination vs depth")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_FIGURES_DIR)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    z = np.load(DATA)
    edges = z["depth_edges"]
    x = 0.5 * (edges[:-1] + edges[1:])
    n_all = z["n_atoms"].sum(-1)                                   # (composition, depth bin), all atoms

    rows = []
    set_rc_params()
    cmap = mpl.colormaps["plasma"]
    # plasma trimmed to 0.12-0.88: truer purple, yellow visible on white
    colors = [cmap(0.12 + 0.76 * i / max(1, len(MODEL_ORDER) - 1)) for i in range(len(MODEL_ORDER))]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(20, 8.5))

    for k, model in enumerate(MODEL_ORDER):
        y = pooled_mean(z["ferr_sum"][:, :, k, :].sum(-1), n_all)
        ax_a.plot(x, y, color=colors[k], lw=4.5, zorder=4, label=MODEL_DISPLAY_NAMES[model],
                  path_effects=[pe.Stroke(linewidth=5.1, foreground="black"), pe.Normal()])
        rows += [dict(panel="a", series=model, depth=d, value=v) for d, v in zip(x, y)]
    ax_a.axhline(OC22_FMAX, color="black", lw=3, ls="--", zorder=3, label="OC22 criterion")

    ax_b.axhline(1.0, color="gray", lw=3, ls="--")                 # bulk reference
    y = pooled_mean(z["cn_frac_sum"][..., CATION], z["n_cn"][..., CATION])
    ax_b.plot(x, y, color="black", lw=4.5, zorder=4)
    rows += [dict(panel="b", series="cation", depth=d, value=v) for d, v in zip(x, y)]

    ax_a.set_ylabel(r"$\overline{\Vert\Delta\mathbf{F}\Vert_2} = \dfrac{1}{n_{\mathrm{atoms}}}\sum_{i=1}^{n_{\mathrm{atoms}}}\Vert\mathbf{F}_{i,\mathrm{FP}} - \mathbf{F}_{i,\mathrm{DFT}}\Vert_2$ (eV/$\mathrm{\AA}$)", size=22, labelpad=12)
    ax_a.set_ylim(0, 0.45)
    ax_a.legend(loc="upper right", frameon=True, fancybox=True, shadow=True)
    ax_b.set_ylabel("Mean $\\mathit{M}$–O coordination\n(fraction of bulk)", size=28)
    ax_b.set_ylim(0.48, 1.02)
    for ax, panel in ((ax_a, "(a)"), (ax_b, "(b)")):
        ax.set_xlim(edges[0], edges[-1])
        ax.set_xlabel(r"Depth below surface ($\mathrm{\AA}$)", size=28)
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.set_axisbelow(True)
        ax.grid(True, alpha=0.3, axis="y")
        ax.set_facecolor("white")
        ax.text(-0.12, 1.03, panel, transform=ax.transAxes, ha="right", va="bottom", fontsize=28,
                fontweight="bold", clip_on=False)
    fig.subplots_adjust(wspace=0.35)

    save_path = os.path.join(args.output_dir, "force_error_and_coordination_by_depth.png")
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    pd.DataFrame(rows).to_csv(VALUES_CSV, index=False)
    print(f"{len(z['compositions']):,} bulk compositions; figure saved to {save_path}; values saved to {VALUES_CSV}")


if __name__ == "__main__":
    main()
