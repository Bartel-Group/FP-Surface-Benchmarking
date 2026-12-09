#!/usr/bin/env python3
"""
Plot the bulk energies we recomputed with OC22-compatible settings against the Materials Project energies (SI).

Reads inputs/mp_vs_recomputed_bulk_energies.csv.gz (one row per converged bulk with a GGA or GGA+U entry: mp-id, Materials Project GGA(+U)
energy and our recomputed energy, eV/atom) and checks the recomputed energies against dft/*/data/results.json.gz.
Saves to figures/: bulk_energies_comparison_combined.png, i.e. (a) hexbin parity plot and (b) histogram of
recomputed - queried, each also saved on its own (_parity.png, _residuals.png).
"""

import argparse
import gzip
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
ANALYSIS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
REPO_DIR = os.path.abspath(os.path.join(ANALYSIS_DIR, "..", ".."))
DEFAULT_CSV = os.path.join(ANALYSIS_DIR, "inputs", "mp_vs_recomputed_bulk_energies.csv.gz")
DEFAULT_FIGURES_DIR = os.path.join(REPO_DIR, "figures")
DFT_RESULTS = [os.path.join(REPO_DIR, "dft", u, "data", "results.json.gz") for u in ("with-u-vals", "without-u-vals")]
PLOT_PURPLE = plt.cm.plasma(0.15)
PARITY_FONT_SCALE = 1.1
PARITY_LIM = (-15, 0)          # eV/atom, covers all queried and recomputed energies
RESIDUAL_BIN_WIDTH = 0.02      # eV/atom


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


def calculate_statistics(y_true, y_pred):
    """MAE, RMSE, mean error and R^2 of y_pred against y_true."""
    errors = y_pred - y_true
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "mean_error": float(np.mean(errors)),
        "r2": float(1 - np.sum(errors**2) / np.sum((y_true - np.mean(y_true)) ** 2)),
        "n_points": len(y_true),
    }


def check_recomputed_energies(df: pd.DataFrame) -> None:
    """The recomputed energies must be the converged bulk energies shipped in dft/*/data/results.json.gz."""
    shipped = {}
    for path in DFT_RESULTS:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for key, entry in json.load(handle).items():
                if entry["results"].get("convergence"):
                    shipped[key.split("--")[1]] = entry["results"]["E_per_at"]
    unknown = set(df["mpid"]) - set(shipped)
    if unknown:
        raise ValueError(f"{len(unknown)} CSV mp-ids are not converged bulks in dft/*/data/results.json.gz")
    max_diff = (df["recomputed_e_per_at"] - df["mpid"].map(shipped)).abs().max()
    if max_diff > 1e-8:
        raise ValueError(f"Recomputed energies differ from dft/*/data/results.json.gz by up to {max_diff:.3g} eV/atom")
    print(f"Recomputed energies match dft/*/data/results.json.gz ({len(df):,} of its {len(shipped):,} converged bulks; "
          "the others have only an r2SCAN Materials Project entry)")


def plot_hexbin(queried, recomputed, params, save_path):
    """Hexbin parity plot of queried vs recomputed bulk energies."""
    parity_params = params.copy()
    for key in ("font.size", "legend.fontsize", "xtick.labelsize", "ytick.labelsize"):
        parity_params[key] = round(parity_params[key] * PARITY_FONT_SCALE)
    sns.set_theme(style="ticks", rc=parity_params)

    grid = sns.jointplot(
        x=queried,
        y=recomputed,
        kind="hex",
        height=11,
        ratio=8,
        cmap="plasma",
        mincnt=1,
        gridsize=30,
        bins="log",
        marginal_ticks=False,
        marginal_kws={
            "kde": True,
            "color": PLOT_PURPLE,
            "log_scale": False,
        },
        joint_kws={
            "edgecolors": "black",
            "linewidths": 0.5,
        },
        space=0,
    )

    lim = PARITY_LIM
    grid.ax_joint.plot([lim[0], lim[1]], [lim[0], lim[1]], "--", color="red", linewidth=3.5)
    grid.ax_joint.set_xlim(lim)
    grid.ax_joint.set_ylim(lim)
    grid.ax_joint.set_aspect("equal", adjustable="box")
    common_ticks = np.arange(lim[0], lim[1] + 1, 5)
    grid.ax_joint.set_xticks(common_ticks)
    grid.ax_joint.set_yticks(common_ticks)
    grid.ax_joint.tick_params(axis="x", pad=8)

    label_size = round(28 * PARITY_FONT_SCALE)
    grid.ax_joint.set_xlabel(
        r"$E^{\mathrm{queried}}_{\mathrm{bulk}}\ \left(\frac{\mathrm{eV}}{\mathrm{atom}}\right)$", size=label_size
    )
    grid.ax_joint.set_ylabel(
        r"$E^{\mathrm{recomputed}}_{\mathrm{bulk}}\ \left(\frac{\mathrm{eV}}{\mathrm{atom}}\right)$", size=label_size
    )

    plt.subplots_adjust(left=0.2, right=0.8, top=0.8, bottom=0.2)
    cbar_ax = grid.figure.add_axes([0.80, 0.20, 0.02, 0.5])
    plt.colorbar(grid.ax_joint.collections[0], cax=cbar_ax).set_label(label=r"Count", size=label_size)

    stats_dict = calculate_statistics(queried, recomputed)
    legend_el = [
        Line2D([], [], linestyle="none", marker=None, label=f"MAD = {stats_dict['mae']:.3f}"),
        Line2D([], [], linestyle="none", marker=None, label=f"$R^2$ = {stats_dict['r2']:.3f}"),
        Line2D([], [], linestyle="none", marker=None, label=f"N = {stats_dict['n_points']:,}"),
    ]
    grid.ax_joint.legend(
        handles=legend_el,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.99),
        bbox_transform=grid.ax_joint.transAxes,
        frameon=True,
        fancybox=True,
        shadow=True,
        fontsize=round(22 * PARITY_FONT_SCALE),
        handlelength=0,
        handletextpad=0.4,
    )

    plt.savefig(save_path, bbox_inches="tight")
    print(f"Hexbin parity plot saved to: {save_path}")
    plt.close()


def plot_residuals(queried, recomputed, save_path):
    """Histogram of residuals (recomputed - queried); x range is twice the 95th percentile of |residual|."""
    residuals = recomputed - queried
    mean_residual = np.mean(residuals)
    median_residual = np.median(residuals)

    # Fixed-width bins with edges on multiples of RESIDUAL_BIN_WIDTH
    bin_edges = RESIDUAL_BIN_WIDTH * np.arange(
        np.floor(residuals.min() / RESIDUAL_BIN_WIDTH), np.ceil(residuals.max() / RESIDUAL_BIN_WIDTH) + 1
    )

    fig, ax = plt.subplots(1, 1, figsize=(10, 8.4))
    sns.histplot(
        data=residuals,
        bins=bin_edges,
        color=PLOT_PURPLE,
        kde=False,
        ax=ax,
        stat="count",
        log_scale=False,
    )

    # Mean as red dash-dot line and median as black solid line
    ax.axvline(mean_residual, color="red", linestyle="-.", linewidth=3.5)
    ax.axvline(median_residual, color="black", linestyle="-", linewidth=3)

    legend_handles = [
        Line2D([0], [0], color="red", lw=3.5, linestyle="-.", label=f"Mean = {mean_residual:.3f}"),
        Line2D([0], [0], color="black", lw=3, linestyle="-", label=f"Median = {median_residual:.3f}"),
        Line2D([], [], linestyle="none", marker=None, label=f"N = {len(residuals):,}"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        handlelength=2,  # long enough to show the dash-dot mean
        fontsize=22,
        frameon=True,
        fancybox=True,
        shadow=True,
    )

    xlabel = (
        r"$E^{\mathrm{recomputed}}_{\mathrm{bulk}} - E^{\mathrm{queried}}_{\mathrm{bulk}}\ "
        r"\left(\frac{\mathrm{eV}}{\mathrm{atom}}\right)$"
    )
    ax.set_xlabel(xlabel, size=28)
    ax.set_ylabel(r"Count", size=28)
    ax.set_ylim(bottom=0)
    lim = max(0.05, np.quantile(np.abs(residuals), 0.95) * 2.0)
    ax.set_xlim(left=-lim, right=lim)
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())

    plt.savefig(save_path, bbox_inches="tight")
    print(f"Residuals plot saved to: {save_path}")
    print(f"{(np.abs(residuals) > lim).sum():,} residuals beyond +/-{lim:.3f} eV/atom (off the axis)")
    plt.close()


def save_combined_figure(parity_path, residuals_path, output_path):
    """Place the two saved PNGs side by side as (a) and (b)."""
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    fig.subplots_adjust(wspace=0.02)
    for ax, image_path in zip(axes, (parity_path, residuals_path)):
        ax.imshow(plt.imread(image_path))
        ax.axis("off")
    # The panels have different aspect ratios, so their tops differ; put both labels at the higher top
    label_y = max(ax.get_position().y1 for ax in axes) + 0.01
    for ax, label in zip(axes, ("(a)", "(b)")):
        fig.text(ax.get_position().x0, label_y, label, ha="left", va="bottom", fontsize=28, fontweight="bold")

    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Combined parity and residual figure saved to: {output_path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot Materials Project vs recomputed DFT bulk energies")
    parser.add_argument("--csv-path", default=DEFAULT_CSV)
    parser.add_argument("--output-dir", default=DEFAULT_FIGURES_DIR)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    df = pd.read_csv(args.csv_path)
    if df[["queried_e_per_at", "recomputed_e_per_at"]].isna().any().any():
        raise ValueError(f"Missing energies in {args.csv_path}")
    check_recomputed_energies(df)
    queried = df["queried_e_per_at"].values
    recomputed = df["recomputed_e_per_at"].values
    print(f"Plotting {len(df)} bulk energy pairs")

    params = set_rc_params()
    out_base = os.path.join(args.output_dir, "bulk_energies_comparison")
    plot_hexbin(queried, recomputed, params, out_base + "_parity.png")
    plot_residuals(queried, recomputed, out_base + "_residuals.png")
    save_combined_figure(out_base + "_parity.png", out_base + "_residuals.png", out_base + "_combined.png")

    print("\nStatistics (eV/atom):")
    for k, v in calculate_statistics(queried, recomputed).items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == "__main__":
    main()
