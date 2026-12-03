#!/usr/bin/env python3
"""
Plot correlations between surface energy residuals and bulk/slab energy residuals
for the mace-omat model, using the extracted CSV output as input.

Saves scatter+regression plots to figures/.
"""

import argparse
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
REPO_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_FIGURES_DIR = os.path.join(REPO_DIR, "figures")
DEFAULT_CSV = os.path.join(REPO_DIR, "data", "8_csvs", "mace_omat_correlation.csv")


def set_rc_params(font_family="sans-serif"):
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
        "legend.fontsize": 20,
        "mathtext.default": "regular",
        "savefig.bbox": "tight",
        "xtick.labelsize": 24,
        "ytick.labelsize": 24,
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
        "figure.figsize": [16, 10],
    }
    for key in params:
        mpl.rcParams[key] = params[key]
    return params


def plot_residual_violin_broken(df: pd.DataFrame, residual_col: str, output_path: str, title: str) -> None:
    """Create a histogram-style residual plot for a single residual distribution."""
    if residual_col not in df.columns:
        print(f"Missing column {residual_col}; skipping {title}")
        return

    residuals = df[residual_col].dropna()
    if residuals.empty:
        print(f"No residual data available for {title}")
        return

    set_rc_params()
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    sns.histplot(
        data=residuals,
        bins=300,
        color="#0C0881",
        kde=False,
        ax=ax,
        stat="count",
        log_scale=False,
    )

    mean_residual = float(residuals.mean())
    median_residual = float(residuals.median())
    std_residual = float(residuals.std())

    ax.axvline(mean_residual, color="red", linestyle="-", linewidth=2.5)
    ax.axvline(median_residual, color="black", linestyle="-", linewidth=2)

    n_points_text = ax.text(
        0.03,
        0.775,
        f"N = {len(residuals):,}",
        transform=ax.transAxes,
        horizontalalignment="left",
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=1, edgecolor="gray"),
        fontsize=22,
        family="monospace",
    )
    n_points_text.get_bbox_patch().set_path_effects([
        pe.SimplePatchShadow(offset=(2, -2), shadow_rgbFace='0.55', alpha=0.35),
        pe.Normal(),
    ])

    ax.set_xlabel(title, size=28)
    ax.set_ylabel("Count", size=28)
    ax.set_ylim(bottom=0)
    ax.set_xlim(mean_residual - 5 * std_residual, mean_residual + 5 * std_residual)

    ax.xaxis.set_minor_locator(mpl.ticker.AutoMinorLocator())
    ax.yaxis.set_minor_locator(mpl.ticker.AutoMinorLocator())

    stats_legend_elements = [
        plt.Line2D([0], [0], color="red", lw=2.5, label=f"Mean = {mean_residual:.4f}"),
        plt.Line2D([0], [0], color="black", lw=2, label=f"Median = {median_residual:.4f}"),
    ]
    ax.legend(handles=stats_legend_elements, loc='upper left', bbox_to_anchor=(0.005, 0.995),
              fontsize=22, frameon=True, fancybox=True, shadow=True)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {output_path}")


def load_plot_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # Filter to only the final (max) step for each slab to use relaxed DFT references
    # Group by (composition, mpid, miller, termination) and keep only the max step
    slab_key_cols = ['composition', 'mpid', 'miller', 'termination']
    df_final = df.loc[df.groupby(slab_key_cols)['step'].idxmax()]
    print(f"Filtered from {len(df)} rows to {len(df_final)} rows (final step only)")
    return df_final.copy()


def scatter_and_reg(df: pd.DataFrame, x: str, y: str, output_path: str, title: str = None, log_log: bool = False):
    """
    Create a hexbin plot with a regression line and annotation stats.
    Plots all points using a hexbin to avoid overplotting.
    """
    sns.set_theme(style="ticks")

    plot_df = df[[x, y]].dropna().copy()
    if log_log:
        plot_df = plot_df[(plot_df[x].abs() > 0) & (plot_df[y].abs() > 0)]
    if plot_df.empty:
        print(f"No valid points to plot for {x} vs {y}")
        return

    if log_log:
        xvals = np.abs(plot_df[x].values)
        yvals = np.abs(plot_df[y].values)
    else:
        xvals = plot_df[x].values
        yvals = plot_df[y].values

    fig, ax = plt.subplots(figsize=(8, 8))

    # Use hexbin with log-count coloring to show density for many points
    hb = ax.hexbin(
        xvals,
        yvals,
        gridsize=100,
        cmap="plasma",
        bins="log",
        mincnt=1,
        edgecolors="black",
        **({"xscale": "log", "yscale": "log"} if log_log else {}),
    )

    # Regression line over full data
    try:
        if log_log:
            logx = np.log10(xvals)
            logy = np.log10(yvals)
            slope, intercept = np.polyfit(logx, logy, 1)
            xs = np.logspace(np.log10(np.nanmin(xvals)), np.log10(np.nanmax(xvals)), 200)
            ax.plot(xs, (10 ** intercept) * (xs ** slope), color="red", linewidth=2)
        else:
            slope, intercept = np.polyfit(xvals, yvals, 1)
            xs = np.linspace(np.nanmin(xvals), np.nanmax(xvals), 200)
            ax.plot(xs, slope * xs + intercept, color="red", linewidth=2)
    except Exception:
        slope = intercept = None

    ax.set_xlabel(x)
    ax.set_ylabel(y)
    if log_log:
        ax.set_xscale("log")
        ax.set_yscale("log")
    if title:
        ax.set_title(title)

    cbar = plt.colorbar(hb, ax=ax)
    cbar.set_label("Count")

    # annotate basic stats computed on the full dataset
    if log_log:
        corr = np.corrcoef(np.log10(xvals), np.log10(yvals))[0, 1]
        mean_x = np.mean(xvals)
        mean_y = np.mean(yvals)
    else:
        corr = plot_df[x].corr(plot_df[y])
        mean_x = plot_df[x].mean()
        mean_y = plot_df[y].mean()
    n_pts = len(plot_df)
    if log_log:
        stats_text = f"n={n_pts:,}\npearson_log={corr:.3f}\nmean_x={mean_x:.4f}\nmean_y={mean_y:.4f}"
    else:
        stats_text = f"n={n_pts:,}\npearson={corr:.3f}\nmean_x={mean_x:.4f}\nmean_y={mean_y:.4f}"
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot mace-omat residual correlations (surface vs bulk/slab)")
    parser.add_argument("--output-dir", default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--csv-path", default=DEFAULT_CSV)
    parser.add_argument("--log-log", action="store_true", help="Plot absolute values on log-log axes")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    df = load_plot_data(args.csv_path)

    if df.empty:
        print("No data found.")
        return

    out_base = os.path.join(args.output_dir, "mace_omat_residuals_from_initial")
    plot_residual_violin_broken(
        df,
        "mace_bulk_residual",
        out_base + "_bulk_residuals_broken.png",
        r"$E_{\mathrm{bulk}}^{\mathrm{MACE-OMat-0}} - E_{\mathrm{bulk}}^{\mathrm{DFT}}$",
    )
    plot_residual_violin_broken(
        df,
        "mace_slab_residual",
        out_base + "_slab_residuals_broken.png",
        r"$E_{\mathrm{slab}}^{\mathrm{MACE-OMat-0}} - E_{\mathrm{slab}}^{\mathrm{DFT}}$",
    )

    scatter_and_reg(df, 'mace_bulk_residual', 'mace_static_residual', out_base + '_surface_vs_bulk.png',
                    log_log=args.log_log,
                    title='Surface vs Bulk residuals (mace-omat)')
    scatter_and_reg(df, 'mace_slab_residual', 'mace_static_residual', out_base + '_surface_vs_slab.png',
                    log_log=args.log_log,
                    title='Surface vs Slab residuals (mace-omat)')

    print("Done")


if __name__ == '__main__':
    main()
