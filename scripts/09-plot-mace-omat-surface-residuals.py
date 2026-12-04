#!/usr/bin/env python3
"""
Plot surface-energy residuals (FP - DFT) of the three MACE models from the step-08 per-model CSV.

Two figures, each with (a) broken-axis violins of the residuals per model and (b) a schematic of how the FP
surface energies were obtained:
  - mace_omat_surface_residuals_static_broken.png: static predictions on every kept DFT trajectory frame
  - mace_omat_surface_residuals_from_initial_broken.png: FP relaxations started from the initial DFT frame
    (same y-axis limits as the static figure, so the two compare directly)

Only slabs with a residual for every model are plotted. Output is written to figures/ by default.
"""

import argparse
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib import patheffects as pe
import numpy as np
import pandas as pd

from surface_energy_schematic import draw_pipeline_schematic

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
REPO_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_FIGURES_DIR = os.path.join(REPO_DIR, "figures")
DEFAULT_CSV = os.path.join(REPO_DIR, "data", "08_csvs", "per_model_residuals.csv")
MODEL_ORDER = ["mace-mp0", "mace-mpa", "mace-omat"]
MODEL_DISPLAY_NAMES = {
    "mace-mp0": "MACE-MP-0",
    "mace-mpa": "MACE-MPA-0",
    "mace-omat": "MACE-OMat-0",
}
SAMPLE_TYPE_TO_SECTION = {
    "static": "static",
    "relax_init": "from_initial",
}
RESIDUAL_UNIT_SCALE = 1000.0   # eV/A^2 -> meV/A^2
ZOOM = 60.0                    # meV/A^2, half-range of the middle (core) panel
MAX_VIOLIN_POINTS = 50000      # violins are drawn from a fixed-seed subsample of at most this many values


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


def plot_residual_violin_broken(plot_df, output_dir, save_name, from_initial=False, top_max=None, bot_min=None):
    """
    Create a broken-axis violin plot for residuals (model - DFT predictions) to zoom
    in on the core distribution while still showing outliers, next to the workflow schematic.

    top_max / bot_min: outer-panel limits; they follow the data unless given (e.g. to match another figure).
    """
    set_rc_params()
    model_order = [model for model in MODEL_ORDER if model in plot_df["Model"].unique()]

    # plasma trimmed to 0.12-0.88: truer purple, yellow visible on white
    plasma = mpl.colormaps["plasma"]
    colors = [plasma(0.12 + 0.76 * i / max(1, len(model_order) - 1)) for i in range(len(model_order))]

    zoom_min, zoom_max = -ZOOM, ZOOM
    y_min, y_max = plot_df["Residual"].min(), plot_df["Residual"].max()
    if top_max is None:
        top_max = max(y_max + 0.05 * abs(y_max), zoom_max + 0.01)
    if bot_min is None:
        bot_min = min(y_min - 0.05 * abs(y_min), zoom_min - 0.01)

    fig = plt.figure(figsize=(22.5, 10))
    grid = fig.add_gridspec(
        3,
        3,
        width_ratios=[1.15, 0.36, 0.9],
        height_ratios=[1, 3, 1],
        wspace=0.08,
        hspace=0.08,
    )
    ax_top = fig.add_subplot(grid[0, 0])
    ax_mid = fig.add_subplot(grid[1, 0], sharex=ax_top)
    ax_bottom = fig.add_subplot(grid[2, 0], sharex=ax_top)
    ax_stats = fig.add_subplot(grid[:, 1])
    ax_stats.axis("off")
    ax_pipeline = fig.add_subplot(grid[:, 2])
    draw_pipeline_schematic(ax_pipeline, panel_label="(b)", from_initial=from_initial)

    # Statistics from the FULL data (not truncated)
    model_stats = {}
    for model in model_order:
        model_data = plot_df[plot_df["Model"] == model]["Residual"]
        model_stats[model] = {
            "mean": float(model_data.mean()),
            "median": float(model_data.median()),
        }

    # Truncated (and, for large sets, subsampled) data for the violin shapes only
    violin_data = []
    outlier_prop = 0.00005
    for model in model_order:
        model_data = plot_df[plot_df["Model"] == model]["Residual"]
        lower_bound = model_data.quantile(outlier_prop / 2)
        upper_bound = model_data.quantile(1 - outlier_prop / 2)
        truncated_data = model_data[(model_data >= lower_bound) & (model_data <= upper_bound)].values
        if len(truncated_data) > MAX_VIOLIN_POINTS:
            truncated_data = np.random.default_rng(0).choice(truncated_data, MAX_VIOLIN_POINTS, replace=False)
        violin_data.append(truncated_data)

    for ax in [ax_top, ax_mid, ax_bottom]:
        pts = 2000 if ax == ax_mid else 100
        violin_parts = ax.violinplot(
            violin_data,
            positions=range(len(model_order)),
            showmeans=False,
            showmedians=False,
            widths=0.7,
            points=pts,
        )

        for part, color in zip(violin_parts["bodies"], colors):
            part.set_facecolor(color)
            part.set_alpha(0.7)
            part.set_edgecolor("black")
            part.set_linewidth(2.5)

        violin_parts["cbars"].set_color("black")
        violin_parts["cmaxes"].set_visible(False)
        violin_parts["cmins"].set_visible(False)

        # Mean and median lines from the full-data statistics
        for i, model in enumerate(model_order):
            stats = model_stats[model]
            ax.hlines(stats["mean"], i - 0.2, i + 0.2, colors="red", linestyles="-.", linewidth=3)
            ax.hlines(stats["median"], i - 0.2, i + 0.2, colors="black", linewidth=3)

        for i, model in enumerate(model_order):
            model_data = plot_df[plot_df["Model"] == model]["Residual"]
            flier_prop = 0.00025
            lower_bound = model_data.quantile(flier_prop / 2)
            upper_bound = model_data.quantile(1 - flier_prop / 2)
            fliers = model_data[(model_data < lower_bound) | (model_data > upper_bound)]
            ax.scatter(
                [i] * len(fliers),
                fliers,
                marker="o",
                facecolors="none",
                edgecolors="gray",
                s=15,
                linewidths=1.5,
                zorder=3,
            )

        ax.set_ylabel("")
        ax.set_xlabel("")
        ax.grid(True, alpha=0.3, axis="y")
        ax.set_facecolor("white")

    ax_top.set_ylim(zoom_max, top_max)
    ax_mid.set_ylim(zoom_min, zoom_max)
    ax_mid.yaxis.set_major_locator(ticker.MultipleLocator(25))
    ax_bottom.set_ylim(bot_min, zoom_min)

    ax_top.spines["bottom"].set_visible(False)
    ax_mid.spines["top"].set_visible(False)
    ax_mid.spines["bottom"].set_visible(False)
    ax_bottom.spines["top"].set_visible(False)

    ax_top.tick_params(labeltop=False, labelbottom=False, bottom=False)
    ax_mid.tick_params(labelbottom=False, bottom=False, top=False)
    ax_bottom.tick_params(top=False, labelbottom=True)

    ax_bottom.set_xticks(range(len(model_order)))
    ax_bottom.set_xticklabels([MODEL_DISPLAY_NAMES[model] for model in model_order])

    ax_mid.axhline(y=0, color="black", linestyle="-", linewidth=1, alpha=0.5)

    # Diagonal break marks
    dx = 0.0125
    dy_top = 0.015
    dy_mid = 0.005
    dy_bot = 0.015
    kwargs = dict(color="k", clip_on=False, lw=2)
    ax_top.plot((-dx, +dx), (-dy_top, +dy_top), transform=ax_top.transAxes, **kwargs)
    ax_top.plot((1 - dx, 1 + dx), (-dy_top, +dy_top), transform=ax_top.transAxes, **kwargs)
    ax_mid.plot((-dx, +dx), (1 - dy_mid, 1 + dy_mid), transform=ax_mid.transAxes, **kwargs)
    ax_mid.plot((1 - dx, 1 + dx), (1 - dy_mid, 1 + dy_mid), transform=ax_mid.transAxes, **kwargs)
    ax_mid.plot((-dx, +dx), (-dy_mid, +dy_mid), transform=ax_mid.transAxes, **kwargs)
    ax_mid.plot((1 - dx, 1 + dx), (-dy_mid, +dy_mid), transform=ax_mid.transAxes, **kwargs)
    ax_bottom.plot((-dx, +dx), (1 - dy_bot, 1 + dy_bot), transform=ax_bottom.transAxes, **kwargs)
    ax_bottom.plot((1 - dx, 1 + dx), (1 - dy_bot, 1 + dy_bot), transform=ax_bottom.transAxes, **kwargs)

    for i, model in enumerate(model_order):
        model_data = plot_df[plot_df["Model"] == model]["Residual"]
        mean_val = model_stats[model]["mean"]
        mae_val = abs(model_data).mean()
        medae_val = abs(model_data).median()

        boxen_width = 0.35
        x_start = i - boxen_width
        x_end = i + boxen_width
        for sign in (1, -1):
            ax_mid.plot(
                [x_start, x_end],
                [mean_val + sign * model_data.std(), mean_val + sign * model_data.std()],
                color="black",
                linewidth=2,
                linestyle="--",
                alpha=1,
            )

        ax_mid.text(
            i,
            zoom_max * 0.85,
            f"MAE = {mae_val:.0f}\nMedAE = {medae_val:.0f}",
            horizontalalignment="center",
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=1, edgecolor="gray"),
            fontsize=22,
            family="arial",
        )

    n_points = len(plot_df[plot_df["Model"] == model_order[0]]["Residual"])
    n_points_text = ax_stats.text(
        -0.01,
        0.68,
        f"N = {n_points:,}",
        transform=ax_stats.transAxes,
        horizontalalignment="left",
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=1, edgecolor="gray"),
        fontsize=22,
        family="arial",
    )
    n_points_text.get_bbox_patch().set_path_effects(
        [
            pe.SimplePatchShadow(offset=(2, -2), shadow_rgbFace="0.55", alpha=0.35),
            pe.Normal(),
        ]
    )

    ylabel = r"$\gamma_{\mathrm{FP}} - \gamma_{\mathrm{DFT}}$ $\left(\frac{\mathrm{meV}}{\mathrm{\AA}^2}\right)$"
    ax_mid.set_ylabel(ylabel, size=28, labelpad=30)

    stats_legend_elements = [
        plt.Line2D([0], [0], color="red", lw=3, linestyle="-.", label="Mean"),
        plt.Line2D([0], [0], color="black", lw=3, label="Median"),
        plt.Line2D([0], [0], color="black", lw=2, linestyle="--", label="±σ"),
        plt.Line2D([0], [0], color="black", lw=1, alpha=0.5, label="Perfect (0)"),
    ]
    ax_stats.legend(
        handles=stats_legend_elements,
        handlelength=2,  # long enough to show the dash-dot mean and dashed ±σ
        loc="upper left",
        bbox_to_anchor=(-0.15, 1.03),
        fontsize=22,
        frameon=True,
        fancybox=True,
        shadow=True,
        title="Statistics",
        title_fontsize=22,
    )

    # (a) right-aligned with the right edge of the y-axis title (measured after layout)
    fig.canvas.draw()
    title_box = ax_mid.yaxis.label.get_window_extent(fig.canvas.get_renderer())
    ax_top.text(
        ax_top.transAxes.inverted().transform((title_box.x1, 0))[0],
        1.01,
        "(a)",
        transform=ax_top.transAxes,
        ha="right",
        va="bottom",
        fontsize=28,
        fontweight="bold",
        clip_on=False,
    )

    save_path = os.path.join(output_dir, f"{save_name}.png")
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Broken axis residual violin plot saved to: {save_path}")
    plt.close()


def keep_shared_slabs(df: pd.DataFrame) -> pd.DataFrame:
    """Within each section, keep only slabs that have a residual for every model in MODEL_ORDER."""
    n_models = df.groupby(["Section", "SlabID"])["Model"].transform("nunique")
    shared = df[n_models == len(MODEL_ORDER)].copy()
    for section, group in df.groupby("Section"):
        n_before = group["SlabID"].nunique()
        n_after = shared.loc[shared["Section"] == section, "SlabID"].nunique()
        print(f"{section}: kept {n_after:,} of {n_before:,} slabs shared by all models")
    return shared


def load_residual_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df[
        df["model"].isin(MODEL_ORDER)
        & df["sample_type"].isin(SAMPLE_TYPE_TO_SECTION.keys())
        & df["surface_energy_residual"].notna()
    ].copy()
    print(f"Remaining data: {len(df)} rows")

    df["Section"] = df["sample_type"].map(SAMPLE_TYPE_TO_SECTION)
    df = df.rename(
        columns={
            "model": "Model",
            "sample_id": "SlabID",
            "surface_energy_residual": "Residual",
        }
    )
    result = df[["Section", "Model", "SlabID", "Residual"]].copy()
    result["Residual"] *= RESIDUAL_UNIT_SCALE
    return keep_shared_slabs(result)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot MACE surface-energy residual violins (static and from-initial)")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--csv-path", type=str, default=DEFAULT_CSV)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"CSV path: {args.csv_path}")
    print(f"Output directory: {args.output_dir}")

    residual_df = load_residual_data(args.csv_path)

    # from_initial reuses the static figure's y-axis limits so the two panels are directly comparable
    static_res = residual_df.loc[residual_df["Section"] == "static", "Residual"]
    static_limits = dict(
        top_max=max(static_res.max() * 1.05, ZOOM + 0.01),
        bot_min=min(static_res.min() * 1.05, -ZOOM - 0.01),
    )

    for section in ["static", "from_initial"]:
        plot_df = residual_df[residual_df["Section"] == section][["Model", "Residual"]].copy()
        if plot_df.empty:
            raise ValueError(f"No {section} residuals in {args.csv_path}")
        print(f"\n{section}: {len(plot_df)} residuals")
        max_res_by_model = plot_df.groupby("Model")["Residual"].apply(lambda x: x.abs().max())
        for model in MODEL_ORDER:
            print(f"  max |residual| {model}: {max_res_by_model[model]:.6f} meV/A^2")

        plot_residual_violin_broken(
            plot_df,
            args.output_dir,
            f"mace_omat_surface_residuals_{section}_broken",
            from_initial=(section == "from_initial"),
            **(static_limits if section == "from_initial" else {}),
        )


if __name__ == "__main__":
    main()
