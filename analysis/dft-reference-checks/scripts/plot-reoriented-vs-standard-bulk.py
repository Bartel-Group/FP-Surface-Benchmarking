#!/usr/bin/env python3
"""
Plot bulk and surface energies computed with surface-oriented ("reoriented") bulk unit cells against those computed
with the standard bulk unit cells (SI).

Reads inputs/reoriented_vs_standard_bulk.csv.gz (DFT slab frames of 8 compounds, with the bulk energy of the
standard and the reoriented cell and the surface energy from each) and uses the rows computed with a k-point line
density of 30, as in the main calculations. Saves to figures/, each with (a) a hexbin parity plot and (b) a
histogram of reoriented - standard (each panel also saved on its own):
  - bulk_energy_comparison_combined.png: bulk energies (eV/atom; residuals in meV/atom)
  - surface_energy_comparison_combined.png: surface energies (meV/A^2)
"""

import argparse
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
DEFAULT_CSV = os.path.join(ANALYSIS_DIR, "inputs", "reoriented_vs_standard_bulk.csv.gz")
DEFAULT_FIGURES_DIR = os.path.join(ANALYSIS_DIR, "..", "..", "figures")
KPOINT_SETTING = "Line density (30)"
PLOT_PURPLE = plt.cm.plasma(0.15)
PARITY_FONT_SCALE = 1.1
# per quantity: CSV -> plotted unit scale, parity limits and tick spacing (plotted units),
# residual scale (CSV -> meV), parity and residual units
QUANTITIES = {
    "bulk": dict(scale=1.0, lim=(-8, -4), tick=1, residual_scale=1000.0,
                 unit=r"\frac{\mathrm{eV}}{\mathrm{atom}}", residual_unit=r"\frac{\mathrm{meV}}{\mathrm{atom}}"),
    "surface": dict(scale=1000.0, lim=(-100, 1300), tick=400, residual_scale=1000.0,
                    unit=r"\frac{\mathrm{meV}}{\mathrm{\AA}^2}", residual_unit=r"\frac{\mathrm{meV}}{\mathrm{\AA}^2}"),
}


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
    for key, value in params.items():
        mpl.rcParams[key] = value
    return params


def calculate_statistics(y_true, y_pred):
    """MAE, RMSE and R^2 of y_pred against y_true."""
    errors = y_pred - y_true
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "r2": float(1 - np.sum(errors**2) / np.sum((y_true - np.mean(y_true)) ** 2)),
        "n_points": len(y_true),
    }


def load_plot_data(csv_path):
    """Standard and reoriented bulk and surface energies of the line-density-30 rows."""
    df = pd.read_csv(csv_path)
    df = df[df["kpoint_setting"] == KPOINT_SETTING].copy()
    if df.empty:
        raise ValueError(f"No '{KPOINT_SETTING}' rows in {csv_path}")

    bulk_df = df[["E_bulk_standard", "E_bulk_reoriented"]].dropna().copy()
    bulk_df.columns = ["standard", "reoriented"]
    surf_df = df[["surf_energy_standard", "surf_energy_reoriented"]].dropna().copy()
    surf_df.columns = ["standard", "reoriented"]
    return bulk_df, surf_df


def quantity_symbol(quantity):
    return r"E_{\mathrm{bulk}}" if quantity == "bulk" else r"\gamma"


def axis_label(quantity, state):
    unit = QUANTITIES[quantity]["unit"]
    return rf"${quantity_symbol(quantity)}^{{\mathrm{{{state}}}}}\ \left({unit}\right)$"


def residual_label(quantity):
    symbol = quantity_symbol(quantity)
    unit = QUANTITIES[quantity]["residual_unit"]
    return rf"${symbol}^{{\mathrm{{reoriented}}}} - {symbol}^{{\mathrm{{standard}}}}\ \left({unit}\right)$"


def plot_parity(x_vals, y_vals, quantity, params, save_path):
    """Hexbin parity plot (values already in plotted units)."""
    parity_params = params.copy()
    for key in ("font.size", "legend.fontsize", "xtick.labelsize", "ytick.labelsize"):
        parity_params[key] = round(parity_params[key] * PARITY_FONT_SCALE)
    sns.set_theme(style="ticks", rc=parity_params)

    grid = sns.jointplot(
        x=x_vals,
        y=y_vals,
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

    spec = QUANTITIES[quantity]
    lim_min, lim_max = spec["lim"]
    grid.ax_joint.plot([lim_min, lim_max], [lim_min, lim_max], "--", color="red", linewidth=3.5)
    grid.ax_joint.set_xlim(lim_min, lim_max)
    grid.ax_joint.set_ylim(lim_min, lim_max)
    grid.ax_joint.set_aspect("equal", adjustable="box")
    common_ticks = np.arange(np.ceil(lim_min / spec["tick"]) * spec["tick"], lim_max + 1e-9, spec["tick"])
    grid.ax_joint.set_xticks(common_ticks)
    grid.ax_joint.set_yticks(common_ticks)
    grid.ax_joint.tick_params(axis="x", pad=8)

    label_size = round(28 * PARITY_FONT_SCALE)
    grid.ax_joint.set_xlabel(axis_label(quantity, "standard"), size=label_size)
    grid.ax_joint.set_ylabel(axis_label(quantity, "reoriented"), size=label_size)

    plt.subplots_adjust(left=0.2, right=0.8, top=0.8, bottom=0.2)
    cbar_ax = grid.figure.add_axes([0.80, 0.20, 0.02, 0.5])
    cbar = plt.colorbar(grid.ax_joint.collections[0], cax=cbar_ax)
    cbar.set_label(label="Count", size=label_size)
    cbar.ax.yaxis.set_minor_formatter(ticker.NullFormatter())   # decade labels only

    stats_dict = calculate_statistics(x_vals, y_vals)
    mae_format = ".4f" if quantity == "bulk" else ".2f"
    legend_el = [
        Line2D([], [], linestyle="none", marker=None, label=f"MAD = {stats_dict['mae']:{mae_format}}"),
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

    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    print(f"Parity plot saved to: {save_path}")
    plt.close(grid.figure)


def plot_residuals(x_vals, y_vals, quantity, params, save_path):
    """Histogram of residuals (reoriented - standard) in meV; x range is 1.5x the 99.5th percentile of |residual|."""
    sns.set_theme(style="ticks", rc=params)

    residuals = (y_vals - x_vals) * QUANTITIES[quantity]["residual_scale"]
    mean_residual = np.mean(residuals)
    median_residual = np.median(residuals)

    fig, ax = plt.subplots(1, 1, figsize=(10, 8.4))
    sns.histplot(
        data=residuals,
        bins=30,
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
        Line2D([0], [0], color="red", lw=3.5, linestyle="-.", label=f"Mean = {mean_residual:.2f}"),
        Line2D([0], [0], color="black", lw=3, linestyle="-", label=f"Median = {median_residual:.2f}"),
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

    ax.set_xlabel(residual_label(quantity), size=28)
    ax.set_ylabel("Count", size=28)
    ax.set_ylim(bottom=0)
    x_lim = max(np.quantile(np.abs(residuals), 0.995) * 1.5, 0.001)
    ax.set_xlim(left=-x_lim, right=x_lim)
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())

    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    print(f"Residual plot saved to: {save_path}")
    plt.close(fig)


def save_combined_figure(parity_path, residuals_path, output_path):
    """Place the parity and residual PNGs side by side as (a) and (b)."""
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
    parser = argparse.ArgumentParser(description="Plot reoriented vs standard bulk-cell bulk and surface energies")
    parser.add_argument("--csv-path", default=DEFAULT_CSV)
    parser.add_argument("--output-dir", default=DEFAULT_FIGURES_DIR)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    bulk_df, surf_df = load_plot_data(args.csv_path)
    params = set_rc_params()
    print(f"Loaded {len(bulk_df)} bulk pairs and {len(surf_df)} surface pairs")

    for quantity, df, stem in (("bulk", bulk_df, "bulk_energy"), ("surface", surf_df, "surface_energy")):
        scale = QUANTITIES[quantity]["scale"]
        standard = df["standard"].to_numpy()
        reoriented = df["reoriented"].to_numpy()
        parity_path = os.path.join(args.output_dir, f"{stem}_parity.png")
        residuals_path = os.path.join(args.output_dir, f"{stem}_residuals.png")
        plot_parity(standard * scale, reoriented * scale, quantity, params, parity_path)
        plot_residuals(standard, reoriented, quantity, params, residuals_path)
        save_combined_figure(parity_path, residuals_path, os.path.join(args.output_dir, f"{stem}_comparison_combined.png"))
        print(f"{quantity}: " + ", ".join(f"{k} {v:.4g}" for k, v in calculate_statistics(standard, reoriented).items()))


if __name__ == "__main__":
    main()
