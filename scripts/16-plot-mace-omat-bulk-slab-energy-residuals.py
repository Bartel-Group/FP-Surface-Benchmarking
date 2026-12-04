#!/usr/bin/env python3
"""
Plot the per-atom MACE-OMat-0 bulk and slab energy residuals (FP - DFT, eV/atom) behind the surface-energy residuals.

Two figures, each (a) bulk / (b) slab histograms on one shared symmetric x range (mean +/- 5 std of either
distribution), with each panel also saved on its own:
  - mace_omat_residuals_from_initial_bulk_slab_residuals_combined.png: from the step-08 mace_omat_correlation.csv,
    the final DFT frame of each slab and its bulk reference (300 bins over each full data range)
  - mace_omat_static_bulk_slab_residuals_combined.png: from the step-15 CSVs, every static slab frame and every bulk
    reference those frames use (shared 0.0025 eV/atom bins)

FP energies are MACE single points on the DFT structures (DFT-relaxed bulk; DFT slab-trajectory frames).
"""

import argparse
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
REPO_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_FIGURES_DIR = os.path.join(REPO_DIR, "figures")
CSV_DIR = os.path.join(REPO_DIR, "data", "08_csvs")
DEFAULT_CORRELATION_CSV = os.path.join(CSV_DIR, "mace_omat_correlation.csv")
DEFAULT_STATIC_BULK_CSV = os.path.join(CSV_DIR, "static_bulk_energy_residuals_mace_omat.csv.gz")
DEFAULT_STATIC_SLAB_CSV = os.path.join(CSV_DIR, "static_slab_energy_residuals_mace_omat.csv.gz")
PLOT_PURPLE = plt.cm.plasma(0.15)
STATIC_BIN_WIDTH = 0.0025      # eV/atom
UNIT = r"\ \left(\frac{\mathrm{eV}}{\mathrm{atom}}\right)$"
BULK_LABEL = r"$E_{\mathrm{bulk}}^{\mathrm{MACE-OMat-0}} - E_{\mathrm{bulk}}^{\mathrm{DFT}}" + UNIT
SLAB_LABEL = r"$E_{\mathrm{slab}}^{\mathrm{MACE-OMat-0}} - E_{\mathrm{slab}}^{\mathrm{DFT}}" + UNIT


def set_rc_params(font_family="arial"):
    """Set matplotlib parameters for consistent plot styling."""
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
    for key in params:
        mpl.rcParams[key] = params[key]
    return params


def residual_xlim(residuals: pd.Series) -> float:
    """Half-width of a symmetric x range covering mean +/- 5 std of the residuals."""
    return float(max(abs(residuals.mean() - 5 * residuals.std()), abs(residuals.mean() + 5 * residuals.std())))


def plot_residual_histogram(residuals: pd.Series, output_path: str, xlabel: str, xlim: float, bins) -> None:
    """Histogram of one residual distribution on [-xlim, xlim], with its mean, median and N.

    bins: passed to sns.histplot (number of bins over the full data range, or explicit edges).
    """
    set_rc_params()
    fig, ax = plt.subplots(1, 1, figsize=(10, 8.4))
    sns.histplot(
        data=residuals,
        bins=bins,
        color=PLOT_PURPLE,
        kde=False,
        ax=ax,
        stat="count",
        log_scale=False,
    )

    mean_residual = float(residuals.mean())
    median_residual = float(residuals.median())
    ax.axvline(mean_residual, color="red", linestyle="-.", linewidth=3.5)
    ax.axvline(median_residual, color="black", linestyle="-", linewidth=3)

    ax.set_xlabel(xlabel, size=28)
    ax.set_ylabel("Count", size=28)
    ax.set_ylim(bottom=0)
    ax.set_xlim(-xlim, xlim)
    ax.xaxis.set_minor_locator(mpl.ticker.AutoMinorLocator())
    ax.yaxis.set_minor_locator(mpl.ticker.AutoMinorLocator())

    stats_legend_elements = [
        plt.Line2D([0], [0], color="red", lw=3.5, linestyle="-.", label=f"Mean = {mean_residual:.4f}"),
        plt.Line2D([0], [0], color="black", lw=3, label=f"Median = {median_residual:.4f}"),
        plt.Line2D([], [], linestyle="none", marker=None, label=f"N = {len(residuals):,}"),
    ]
    ax.legend(handles=stats_legend_elements, loc="upper left", bbox_to_anchor=(0.005, 0.995),
              handlelength=2,  # long enough to show the dash-dot mean
              fontsize=22, frameon=True, fancybox=True, shadow=True)

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {output_path}")
    print(f"  {(residuals.abs() > xlim).sum():,} of {len(residuals):,} values beyond +/-{xlim:.4f} eV/atom (off the axis)")


def save_combined_figure(left_path: str, right_path: str, output_path: str) -> None:
    """Place two saved PNGs side by side as (a) and (b)."""
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    fig.subplots_adjust(wspace=0.02)
    for ax, image_path in zip(axes, (left_path, right_path)):
        ax.imshow(plt.imread(image_path))
        ax.axis("off")
    for ax, label in zip(axes, ("(a)", "(b)")):
        position = ax.get_position()
        fig.text(position.x0, position.y1 + 0.01, label, ha="left", va="bottom", fontsize=28,
                 fontweight="bold")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def plot_bulk_slab_pair(bulk: pd.Series, slab: pd.Series, out_base: str, xlim: float, bins) -> None:
    """Bulk and slab histograms (out_base + _bulk_residuals*.png, _slab_residuals*.png) and their combined figure."""
    bulk_path, slab_path = out_base + "_bulk_residuals.png", out_base + "_slab_residuals.png"
    plot_residual_histogram(bulk, bulk_path, BULK_LABEL, xlim, bins)
    plot_residual_histogram(slab, slab_path, SLAB_LABEL, xlim, bins)
    save_combined_figure(bulk_path, slab_path, out_base + "_bulk_slab_residuals_combined.png")


def load_final_frames(csv_path: str) -> pd.DataFrame:
    """Rows of the correlation CSV for the final (max) step of each slab, i.e. the relaxed DFT frame."""
    df = pd.read_csv(csv_path)
    slab_key_cols = ["composition", "mpid", "miller", "termination"]
    df_final = df.loc[df.groupby(slab_key_cols)["step"].idxmax()]
    print(f"Filtered from {len(df)} rows to {len(df_final)} rows (final step only)")
    return df_final


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--output-dir", default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--correlation-csv", default=DEFAULT_CORRELATION_CSV, help="step-08 mace_omat_correlation.csv")
    parser.add_argument("--static-bulk-csv", default=DEFAULT_STATIC_BULK_CSV, help="step-15 bulk residuals")
    parser.add_argument("--static-slab-csv", default=DEFAULT_STATIC_SLAB_CSV, help="step-15 slab residuals")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Final DFT frame of each slab (step 08)
    final = load_final_frames(args.correlation_csv)
    bulk, slab = final["mace_bulk_residual"].dropna(), final["mace_slab_residual"].dropna()
    xlim = max(residual_xlim(bulk), residual_xlim(slab))
    plot_bulk_slab_pair(bulk, slab, os.path.join(args.output_dir, "mace_omat_residuals_from_initial"), xlim, bins=300)

    # Every static slab frame and its bulk reference (step 15)
    bulk = pd.read_csv(args.static_bulk_csv)["delta_e_bulk_per_atom"]
    slab = pd.read_csv(args.static_slab_csv)["delta_e_slab_per_atom"]
    if bulk.isna().any() or slab.isna().any():
        raise ValueError("Missing per-atom energy residuals in the step-15 CSVs")
    print(f"{len(bulk):,} bulk references, {len(slab):,} slab frames")
    xlim = max(residual_xlim(bulk), residual_xlim(slab))
    half = np.ceil(xlim / STATIC_BIN_WIDTH) * STATIC_BIN_WIDTH
    bins = np.arange(-half, half + STATIC_BIN_WIDTH / 2, STATIC_BIN_WIDTH)
    plot_bulk_slab_pair(bulk, slab, os.path.join(args.output_dir, "mace_omat_static"), xlim, bins=bins)


if __name__ == "__main__":
    main()
