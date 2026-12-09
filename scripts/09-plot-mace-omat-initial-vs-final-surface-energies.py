#!/usr/bin/env python3
"""
Plot MACE-OMat-0 surface energies of the relaxations started from the final DFT frame against those started from
the initial DFT frame, from the step-08 per-model CSV.

Saves to figures/: mace_omat_initial_vs_final_combined.png, i.e. (a) the hexbin parity plot and (b) the histogram
of the differences (final - initial), each also saved on its own (_parity.png, _residuals.png).
"""

import argparse
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
REPO_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_FIGURES_DIR = os.path.join(REPO_DIR, "figures")
DEFAULT_CSV = os.path.join(REPO_DIR, "data", "08_csvs", "per_model_residuals.csv")
SURFACE_ENERGY_SCALE = 1000.0   # eV/A^2 -> meV/A^2
PLOT_PURPLE = plt.cm.plasma(0.15)
PARITY_FONT_SCALE = 1.1
PARITY_LIMITS = (-500, 500)     # meV/A^2
RESIDUAL_XLIM = 25              # meV/A^2, half-width of the residual histogram's x range


def load_plot_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df[
        (df["model"] == "mace-omat")
        & (df["sample_type"].isin(["relax_init", "relax_final"]))
        & df["model_surface_energy"].notna()
    ].copy()
    if df.empty:
        raise ValueError(f"No mace-omat relaxation surface energies in {csv_path}")

    # Surface key without step (composition_mpid_miller_termination)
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
    return wide_df.dropna(subset=["SurfaceEnergy_from_initial", "SurfaceEnergy_from_final"])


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
    """MAE, RMSE and R^2 of y_pred against y_true."""
    errors = y_pred - y_true
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "r2": float(1 - np.sum(errors**2) / np.sum((y_true - np.mean(y_true)) ** 2)),
        "n_points": len(y_true),
    }


def plot_hexbin(initial_vals, final_vals, params, save_path):
    """Create hexbin parity plot of from_initial vs from_final surface energies."""
    parity_params = params.copy()
    for key in ("font.size", "legend.fontsize", "xtick.labelsize", "ytick.labelsize"):
        parity_params[key] = round(parity_params[key] * PARITY_FONT_SCALE)
    sns.set_theme(style="ticks", rc=parity_params)

    grid = sns.jointplot(
        x=initial_vals,
        y=final_vals,
        kind="hex",
        height=11,
        ratio=8,
        cmap="plasma",
        mincnt=1,
        gridsize=60,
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

    # Parity line
    lim = PARITY_LIMITS
    grid.ax_joint.plot([lim[0], lim[1]], [lim[0], lim[1]], "--", color="red", linewidth=3.5)
    grid.ax_joint.set_xlim(lim)
    grid.ax_joint.set_ylim(lim)
    grid.ax_joint.set_aspect("equal", adjustable="box")

    common_ticks = np.linspace(lim[0], lim[1], 5)
    grid.ax_joint.set_xticks(common_ticks)
    grid.ax_joint.set_yticks(common_ticks)
    grid.ax_joint.tick_params(axis="x", pad=8)

    xlabel = r"$\gamma^{MACE-OMat-0}_{\mathrm{initial}}\ \left(\frac{\mathrm{meV}}{\mathrm{\AA}^2}\right)$"
    ylabel = r"$\gamma^{MACE-OMat-0}_{\mathrm{final}}\ \left(\frac{\mathrm{meV}}{\mathrm{\AA}^2}\right)$"
    label_size = round(28 * PARITY_FONT_SCALE)
    grid.ax_joint.set_xlabel(xlabel, size=label_size)
    grid.ax_joint.set_ylabel(ylabel, size=label_size)

    plt.subplots_adjust(left=0.2, right=0.8, top=0.8, bottom=0.2)
    cbar_ax = grid.figure.add_axes([0.80, 0.20, 0.02, 0.5])
    plt.colorbar(cax=cbar_ax).set_label(label=r"Count", size=label_size)

    # MAD (mean absolute difference), R^2 and N as a legend without handles in the upper-left corner
    stats_dict = calculate_statistics(initial_vals, final_vals)
    legend_el = [
        Line2D([], [], linestyle="none", marker=None, label=f"MAD = {round(stats_dict['mae'])}"),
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


def plot_residuals(initial_vals, final_vals, save_path):
    """Create histogram of residuals (from_final - from_initial)."""
    residuals = final_vals - initial_vals
    mean_residual = np.mean(residuals)
    median_residual = np.median(residuals)

    fig, ax = plt.subplots(1, 1, figsize=(10, 8.4))
    sns.histplot(
        data=residuals,
        bins=300,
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
        Line2D([0], [0], color="red", lw=3.5, linestyle="-.", label=f"Mean = {round(mean_residual)}"),
        Line2D([0], [0], color="black", lw=3, linestyle="-", label=f"Median = {round(median_residual)}"),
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
        r"$\gamma^{MACE-OMat-0}_{\mathrm{final}} - "
        r"\gamma^{MACE-OMat-0}_{\mathrm{initial}}\ "
        r"\left(\frac{\mathrm{meV}}{\mathrm{\AA}^2}\right)$"
    )
    ax.set_xlabel(xlabel, size=28)
    ax.set_ylabel(r"Count", size=28)
    ax.set_ylim(bottom=0)
    ax.set_xlim(left=-RESIDUAL_XLIM, right=RESIDUAL_XLIM)

    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())

    plt.savefig(save_path, bbox_inches="tight")
    print(f"Residuals plot saved to: {save_path}")
    print(f"{(np.abs(residuals) > RESIDUAL_XLIM).sum():,} residuals beyond +/-{RESIDUAL_XLIM} meV/A^2 (off the axis)")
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
    parser = argparse.ArgumentParser(
        description="Plot mace-omat initial vs final surface energies (parity + residuals)"
    )
    parser.add_argument("--output-dir", default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--csv-path", default=DEFAULT_CSV)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    df = load_plot_data(args.csv_path)
    initial = df["SurfaceEnergy_from_initial"].values * SURFACE_ENERGY_SCALE
    final = df["SurfaceEnergy_from_final"].values * SURFACE_ENERGY_SCALE
    print(f"Plotting {len(df)} slab surface energy pairs (from_initial vs from_final)")

    params = set_rc_params()

    parity_path = os.path.join(args.output_dir, "mace_omat_initial_vs_final_parity.png")
    residuals_path = os.path.join(args.output_dir, "mace_omat_initial_vs_final_residuals.png")
    combined_path = os.path.join(args.output_dir, "mace_omat_initial_vs_final_combined.png")

    plot_hexbin(initial, final, params, parity_path)
    plot_residuals(initial, final, residuals_path)
    save_combined_figure(parity_path, residuals_path, combined_path)

    print("\nStatistics (meV/A^2):")
    for k, v in calculate_statistics(initial, final).items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == "__main__":
    main()
