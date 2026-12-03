#!/usr/bin/env python3
"""
Plot parity and residuals (from_final vs from_initial) for mace-omat surface energies,
using the extracted CSV output as input.

Saves hexbin parity + residuals plots to figures/.
"""

import argparse
import os
from typing import List

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
REPO_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_FIGURES_DIR = os.path.join(REPO_DIR, "figures")
DEFAULT_CSV = os.path.join(REPO_DIR, "data", "8_csvs", "per_model_residuals.csv")


def load_plot_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df[
        (df["model"] == "mace-omat")
        & (df["sample_type"].isin(["relax_init", "relax_final"]))
        & df["model_surface_energy"].notna()
    ].copy()

    if df.empty:
        return pd.DataFrame(columns=["surface_key", "SurfaceEnergy_from_initial", "SurfaceEnergy_from_final"])

    # Create surface key without step (composition_mpid_miller_termination)
    # to match relaxations across different starting steps
    df["surface_key"] = (
        df["composition"]
        + "_"
        + df["mpid"]
        + "_"
        + df["miller"].astype(str)
        + "_"
        + df["termination"].astype(str)
    )

    wide_df = (
        df.pivot_table(
            index="surface_key",
            columns="sample_type",
            values="model_surface_energy",
            aggfunc="first",
        )
        .rename(
            columns={
                "relax_init": "SurfaceEnergy_from_initial",
                "relax_final": "SurfaceEnergy_from_final",
            }
        )
        .reset_index()
    )
    wide_df = wide_df.dropna(subset=["SurfaceEnergy_from_initial", "SurfaceEnergy_from_final"])
    return wide_df


def set_rc_params(font_family="sans-serif"):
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
    for p in params:
        mpl.rcParams[p] = params[p]
    return params


def calculate_statistics(y_true, y_pred):
    """Calculate comprehensive statistics for predictions."""
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true_clean = y_true[mask]
    y_pred_clean = y_pred[mask]

    if len(y_true_clean) == 0:
        return None

    mae = mean_absolute_error(y_true_clean, y_pred_clean)
    rmse = np.sqrt(mean_squared_error(y_true_clean, y_pred_clean))
    r2 = r2_score(y_true_clean, y_pred_clean)

    pearson_r, pearson_p = stats.pearsonr(y_true_clean, y_pred_clean)
    spearman_r, spearman_p = stats.spearmanr(y_true_clean, y_pred_clean)

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "pearson_r": pearson_r,
        "pearson_p": pearson_p,
        "spearman_r": spearman_r,
        "spearman_p": spearman_p,
        "n_points": len(y_true_clean),
    }


def plot_hexbin(initial_vals, final_vals, params, save_path=None, log_log=False):
    """Create hexbin parity plot of from_initial vs from_final surface energies."""
    sns.set_theme(style="ticks", rc=params)

    if log_log:
        initial_vals = np.abs(initial_vals)
        final_vals = np.abs(final_vals)
        mask = (initial_vals > 0) & (final_vals > 0)
        initial_vals = initial_vals[mask]
        final_vals = final_vals[mask]
        if len(initial_vals) == 0:
            print("No positive absolute values available for log-log parity plot")
            return

    grid = sns.jointplot(
        x=initial_vals,
        y=final_vals,
        kind="hex",
        cmap="plasma",
        mincnt=1,
        gridsize=60,
        bins="log",
        marginal_ticks=False,
        marginal_kws={
            "kde": True,
            "color": "#0C0881",
            "log_scale": False,
        },
        joint_kws={
            "edgecolors": "black",
            "linewidths": 0.5,
            **({"xscale": "log", "yscale": "log"} if log_log else {}),
        },
        space=0,
    )

    # Parity line
    if log_log:
        xlim = (np.nanmin(initial_vals), np.nanmax(initial_vals))
        ylim = (np.nanmin(final_vals), np.nanmax(final_vals))
        lim = (min(xlim[0], ylim[0]), max(xlim[1], ylim[1]))
    else:
        xlim = (np.nanmin(initial_vals) - 0.1, np.nanmax(initial_vals) + 0.1)
        ylim = (np.nanmin(final_vals) - 0.1, np.nanmax(final_vals) + 0.1)
        lim = (min(xlim[0], ylim[0]), max(xlim[1], ylim[1]))

    grid.ax_joint.plot(
        [lim[0], lim[1]],
        [lim[0], lim[1]],
        "--",
        color="red",
        linewidth=2,
    )

    grid.ax_joint.set_xlim(lim)
    grid.ax_joint.set_ylim(lim)

    if log_log:
        grid.ax_joint.set_xscale("log")
        grid.ax_joint.set_yscale("log")

    if log_log:
        xlabel = r"$|\gamma^{MACE-OMat-0}_{\mathrm{initial}}|\ \left(\frac{eV}{Å^2}\right)$"
        ylabel = r"$|\gamma^{MACE-OMat-0}_{\mathrm{final}}|\ \left(\frac{eV}{Å^2}\right)$"
    else:
        xlabel = r"$\gamma^{MACE-OMat-0}_{\mathrm{initial}}\ \left(\frac{eV}{Å^2}\right)$"
        ylabel = r"$\gamma^{MACE-OMat-0}_{\mathrm{final}}\ \left(\frac{eV}{Å^2}\right)$"

    grid.ax_joint.set_xlabel(xlabel, size=28)
    grid.ax_joint.set_ylabel(ylabel, size=28)

    grid.figure.set_figwidth(10)
    grid.figure.set_figheight(10)

    plt.subplots_adjust(left=0.2, right=0.8, top=0.8, bottom=0.2)
    cbar_ax = grid.figure.add_axes([0.80, 0.20, 0.02, 0.5])
    plt.colorbar(cax=cbar_ax).set_label(label=r"Count", size=28)

    # Add R2 and MAE to plot
    stats_dict = calculate_statistics(initial_vals, final_vals)
    if stats_dict:
        mae_val = stats_dict.get('mae', float('nan'))
        r2_val = stats_dict.get('r2', float('nan'))
        n_points = stats_dict.get('n_points', len(initial_vals))
        try:
            from matplotlib.lines import Line2D
            legend_el = [
                Line2D([], [], linestyle='none', marker=None, label=f'MAE = {mae_val:.4f}'),
                Line2D([], [], linestyle='none', marker=None, label=f'$R^2$ = {r2_val:.3f}'),
                Line2D([], [], linestyle='none', marker=None, label=f'N = {n_points:,}'),
            ]
            # Place legend at the former text position (axes coords ~ (0.05, 0.95)) and hide marker handles
            grid.ax_joint.legend(handles=legend_el, loc='upper left', bbox_to_anchor=(0.01, 0.99), bbox_transform=grid.ax_joint.transAxes, frameon=True, fancybox=True, shadow=True, fontsize=20, handlelength=0, handletextpad=0.4)
        except Exception:
            pass

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        print(f"Hexbin parity plot saved to: {save_path}")
    else:
        plt.show()

    plt.close()


def plot_residuals(initial_vals, final_vals, save_path=None, log_log=False):
    """Create histogram of residuals (from_final - from_initial)."""
    residuals = final_vals - initial_vals
    mean_residual = np.mean(residuals)
    std_residual = np.std(residuals)
    # For symmetric plot, use 99.5th percentile of absolute residuals
    abs_residuals = np.abs(residuals)
    x_max = np.quantile(abs_residuals, 0.995) if len(abs_residuals) > 0 else None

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

    ax.axvline(mean_residual, color="black", linestyle="--", linewidth=2.5)

    # Mean as red solid line and median as black solid line
    ax.axvline(mean_residual, color="red", linestyle="-", linewidth=2.5)
    median_residual = np.median(residuals)
    ax.axvline(median_residual, color="black", linestyle="-", linewidth=2)

    # Add legend entries for mean and median, placed on the left
    try:
        from matplotlib.lines import Line2D
        legend_handles = [
            Line2D([0], [0], color='red', lw=2.5, label=f'Mean = {mean_residual:.4f}'),
            Line2D([0], [0], color='black', lw=2, linestyle='-', label=f'Median = {median_residual:.4f}'),
        ]
        ax.legend(handles=legend_handles, loc='upper left', fontsize=20, frameon=True, fancybox=True, shadow=True)
    except Exception:
        pass

    if log_log:
        xlabel = r"$\gamma^{MACE-OMat-0}_{\mathrm{final}} - \gamma^{MACE-OMat-0}_{\mathrm{initial}}\ \left(\frac{eV}{Å^2}\right)$"
    else:
        xlabel = r"$\gamma^{MACE-OMat-0}_{\mathrm{final}} - \gamma^{MACE-OMat-0}_{\mathrm{initial}}\ \left(\frac{eV}{Å^2}\right)$"

    ax.set_xlabel(xlabel, size=28)
    ax.set_ylabel(r"Count", size=28)
    ax.set_ylim(bottom=0)
    if x_max is not None:
        ax.set_xlim(left=-0.025, right=0.025)

    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        print(f"Residuals plot saved to: {save_path}")
    else:
        plt.show()

    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Plot mace-omat initial vs final surface energies (parity + residuals)")
    parser.add_argument("--output-dir", default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--csv-path", default=DEFAULT_CSV)
    parser.add_argument("--log-log", action="store_true", help="Plot absolute values on log-log axes")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    df = load_plot_data(args.csv_path)

    if df.empty:
        print("No data found.")
        return

    initial = df['SurfaceEnergy_from_initial'].values
    final = df['SurfaceEnergy_from_final'].values

    print(f"Plotting {len(df)} slab surface energy pairs (from_initial vs from_final)")

    params = set_rc_params()

    parity_path = os.path.join(args.output_dir, "mace_omat_initial_vs_final_parity.png")
    residuals_path = os.path.join(args.output_dir, "mace_omat_initial_vs_final_residuals.png")

    plot_hexbin(initial, final, params, save_path=parity_path, log_log=args.log_log)
    plot_residuals(initial, final, save_path=residuals_path, log_log=args.log_log)

    stats_dict = calculate_statistics(initial, final)
    if stats_dict:
        print("\nStatistics:")
        for k, v in stats_dict.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}")
            else:
                print(f"  {k}: {v}")

    print("Done")


if __name__ == '__main__':
    main()
