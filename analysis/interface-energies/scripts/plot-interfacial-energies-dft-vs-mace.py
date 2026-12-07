#!/usr/bin/env python3
"""
Plot MACE-OMat-0 interfacial energies of perovskite (001)/(001) interfaces against DFT (SI).

Reads inputs/dft_interfaces.json.gz (DFT gamma in results.gamma, eV/A^2) and inputs/mace_omat_interfaces.json.gz
(MACE-OMat-0 gamma, eV/A^2), matches the interfaces by composition and facet pair, and saves to figures/:
interfacial_energy_dft_vs_mace_omat_combined.png, i.e. (a) hexbin parity plot and (b) histogram of MACE-OMat-0 - DFT,
each also saved on its own (_parity.png, _residuals.png). Energies are plotted in meV/A^2, as in the other figures.
"""

import argparse
import gzip
import json
import os
import re

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import seaborn as sns
from matplotlib.lines import Line2D

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
ANALYSIS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
REPO_DIR = os.path.abspath(os.path.join(ANALYSIS_DIR, "..", ".."))
DEFAULT_DFT_JSON = os.path.join(ANALYSIS_DIR, "inputs", "dft_interfaces.json.gz")
DEFAULT_MACE_JSON = os.path.join(ANALYSIS_DIR, "inputs", "mace_omat_interfaces.json.gz")
DEFAULT_FIGURES_DIR = os.path.join(REPO_DIR, "figures")
ENERGY_SCALE = 1000.0          # eV/A^2 -> meV/A^2
PLOT_PURPLE = plt.cm.plasma(0.15)
PARITY_FONT_SCALE = 1.1
PARITY_LIM = (-400, 400)       # meV/A^2, covers all DFT and MACE-OMat-0 interfacial energies
RESIDUAL_XLIM = 125            # meV/A^2, half-width of the residual histogram's x range (covers every residual)
RESIDUAL_BINS = np.arange(-RESIDUAL_XLIM, RESIDUAL_XLIM + 1e-9, 5)   # 5 meV/A^2 bins
UNITS = r"\left(\frac{\mathrm{meV}}{\mathrm{\AA}^2}\right)"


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


def dft_interface_key(key: str) -> str:
    """Pm-3m--BaTiO3_001--BaZrO3_001--fm--gga-static -> BaTiO3_001--BaZrO3_001"""
    parts = key.split("--")
    if len(parts) != 5:
        raise ValueError(f"Unexpected DFT key: {key}")
    return f"{parts[1]}--{parts[2]}"


def mace_interface_key(key: str) -> str:
    """LaGaO3_mp-1097026_001_BaTiO3_mp-2998_001 -> LaGaO3_001--BaTiO3_001"""
    match = re.fullmatch(r"([^_]+)_mp-\d+_(\d+)_([^_]+)_mp-\d+_(\d+)", key)
    if match is None:
        raise ValueError(f"Unexpected MACE key: {key}")
    comp1, miller1, comp2, miller2 = match.groups()
    return f"{comp1}_{miller1}--{comp2}_{miller2}"


def load_interfacial_energies(dft_path: str, mace_path: str):
    """DFT and MACE-OMat-0 interfacial energies (meV/A^2) of every interface, matched by key."""
    with gzip.open(dft_path, "rt", encoding="utf-8") as handle:
        dft = {dft_interface_key(k): v["results"]["gamma"] for k, v in json.load(handle).items()}
    with gzip.open(mace_path, "rt", encoding="utf-8") as handle:
        mace = {mace_interface_key(k): v["gamma"] for k, v in json.load(handle).items()}
    if set(dft) != set(mace):
        raise ValueError(
            f"DFT and MACE interfaces differ: {sorted(set(dft) ^ set(mace))}"
        )
    keys = sorted(dft)
    dft_vals = np.array([dft[k] for k in keys]) * ENERGY_SCALE
    mace_vals = np.array([mace[k] for k in keys]) * ENERGY_SCALE
    if np.isnan(dft_vals).any() or np.isnan(mace_vals).any():
        raise ValueError("Missing interfacial energies in the inputs")
    return dft_vals, mace_vals


def calculate_statistics(y_true, y_pred):
    """MAE, median absolute error, RMSE, mean error and R^2 of y_pred against y_true."""
    errors = y_pred - y_true
    return {
        "mae": float(np.mean(np.abs(errors))),
        "medae": float(np.median(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "mean_error": float(np.mean(errors)),
        "r2": float(1 - np.sum(errors**2) / np.sum((y_true - np.mean(y_true)) ** 2)),
        "n_points": len(y_true),
    }


def plot_hexbin(dft_vals, mace_vals, params, save_path):
    """Hexbin parity plot of DFT vs MACE-OMat-0 interfacial energies."""
    parity_params = params.copy()
    for key in ("font.size", "legend.fontsize", "xtick.labelsize", "ytick.labelsize"):
        parity_params[key] = round(parity_params[key] * PARITY_FONT_SCALE)
    sns.set_theme(style="ticks", rc=parity_params)

    grid = sns.jointplot(
        x=dft_vals,
        y=mace_vals,
        kind="hex",
        height=11,
        ratio=8,
        cmap="plasma",
        mincnt=1,
        gridsize=30,
        bins="log",
        extent=(*PARITY_LIM, *PARITY_LIM),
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
    common_ticks = np.arange(lim[0], lim[1] + 1, 200)
    grid.ax_joint.set_xticks(common_ticks)
    grid.ax_joint.set_yticks(common_ticks)
    grid.ax_joint.tick_params(axis="x", pad=8)

    label_size = round(28 * PARITY_FONT_SCALE)
    grid.ax_joint.set_xlabel(r"$\gamma^{\mathrm{DFT}}_{\mathrm{interfacial}}\ " + UNITS + "$", size=label_size)
    grid.ax_joint.set_ylabel(r"$\gamma^{MACE-OMat-0}_{\mathrm{interfacial}}\ " + UNITS + "$", size=label_size)

    plt.subplots_adjust(left=0.2, right=0.8, top=0.8, bottom=0.2)
    cbar_ax = grid.figure.add_axes([0.80, 0.20, 0.02, 0.5])
    plt.colorbar(grid.ax_joint.collections[0], cax=cbar_ax).set_label(label=r"Count", size=label_size)

    stats_dict = calculate_statistics(dft_vals, mace_vals)
    legend_el = [
        Line2D([], [], linestyle="none", marker=None, label=f"MAE = {round(stats_dict['mae'])}"),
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


def plot_residuals(dft_vals, mace_vals, save_path):
    """Histogram of residuals (MACE-OMat-0 - DFT)."""
    residuals = mace_vals - dft_vals
    if np.abs(residuals).max() > RESIDUAL_XLIM:
        raise ValueError(f"Residuals beyond +/-{RESIDUAL_XLIM} meV/A^2 would fall off the axis; widen RESIDUAL_XLIM")
    mean_residual = np.mean(residuals)
    median_residual = np.median(residuals)

    fig, ax = plt.subplots(1, 1, figsize=(10, 8.4))
    sns.histplot(
        data=residuals,
        bins=RESIDUAL_BINS,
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
        r"$\gamma^{MACE-OMat-0}_{\mathrm{interfacial}} - \gamma^{\mathrm{DFT}}_{\mathrm{interfacial}}\ " + UNITS + "$"
    )
    ax.set_xlabel(xlabel, size=28)
    ax.set_ylabel(r"Count", size=28)
    ax.set_ylim(bottom=0)
    ax.set_xlim(left=-RESIDUAL_XLIM, right=RESIDUAL_XLIM)
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())

    plt.savefig(save_path, bbox_inches="tight")
    print(f"Residuals plot saved to: {save_path}")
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
    parser = argparse.ArgumentParser(description="Plot DFT vs MACE-OMat-0 interfacial energies")
    parser.add_argument("--dft-json", default=DEFAULT_DFT_JSON)
    parser.add_argument("--mace-json", default=DEFAULT_MACE_JSON)
    parser.add_argument("--output-dir", default=DEFAULT_FIGURES_DIR)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    dft_vals, mace_vals = load_interfacial_energies(args.dft_json, args.mace_json)
    print(f"Plotting {len(dft_vals)} interfaces")

    params = set_rc_params()
    out_base = os.path.join(args.output_dir, "interfacial_energy_dft_vs_mace_omat")
    plot_hexbin(dft_vals, mace_vals, params, out_base + "_parity.png")
    plot_residuals(dft_vals, mace_vals, out_base + "_residuals.png")
    save_combined_figure(out_base + "_parity.png", out_base + "_residuals.png", out_base + "_combined.png")

    print("\nStatistics (meV/A^2):")
    for k, v in calculate_statistics(dft_vals, mace_vals).items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == "__main__":
    main()
