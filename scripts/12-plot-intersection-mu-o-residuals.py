#!/usr/bin/env python3
"""Plot the critical O chemical potential residuals from the step-11 CSV, with their dependence on the slope difference.

Saves figures/intersection_mu_o_residuals_slope_buckets.png:
  (a) broken-axis violins of mu_O^crit residuals (FP - DFT) for each model
  (b) MACE-OMat-0 |delta mu_O^crit| for pairs with small and large |delta Gamma_O| (difference in excess surface
      O density of the two slabs)
  (c) MACE-OMat-0 error in the relative cleavage energy, |delta gamma_cleavage,DFT - delta gamma_cleavage,FP|,
      for the same two buckets

All panels use the slab pairs that are valid (non-parallel) for every model.
"""

import argparse
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator, NullFormatter
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
REPO_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_CSV_PATH = os.path.join(REPO_DIR, "data", "11_csvs", "intersection_mu_o_residuals.csv")
DEFAULT_OUTPUT_DIR = os.path.join(REPO_DIR, "figures")
PAIR_KEYS = ["composition", "mpid", "pair_id"]

MODEL_ORDER = ["mace-mp0", "mace-mpa", "mace-omat"]
MODEL_DISPLAY_NAMES = {
    "mace-mp0": "MACE-MP-0",
    "mace-mpa": "MACE-MPA-0",
    "mace-omat": "MACE-OMat-0",
}
VIOLIN_ZOOM = 4.5              # eV, half-range of the middle (core) violin panel
MAX_VIOLIN_POINTS = 50000      # violins are drawn from a fixed-seed subsample of at most this many values

SLOPE_BUCKET_CUTOFF = 0.028    # O/A^2, |delta Gamma_O| separating the two buckets of panels (b) and (c)
# |slope difference| <= / > cutoff; outside the plasma model colours so buckets are not read as models
BUCKET_COLORS = ("#44AA99", "#999933")  # teal, olive (Paul Tol "muted" palette)
MU_ERROR_LABEL = r"$|\Delta\mu_{\mathrm{O}}^{\mathrm{crit}}|$ (eV)"
# numerator of Eq. 12 (Methods): |Delta gamma_cleavage,DFT - Delta gamma_cleavage,FP|
ENERGY_ERROR_LABEL = (
    r"$|\Delta\gamma_{\mathrm{cleavage,DFT}} - \Delta\gamma_{\mathrm{cleavage,FP}}|$ (meV/$\mathrm{\AA}^2$)"
)
MIN_MU_ERROR = 1e-3            # eV; smaller errors are counted in the first bin
MIN_ENERGY_ERROR = 1e-2        # meV/A^2; smaller errors are counted in the first bin
SLOPE_COLUMN = "dft_slope_difference_o_per_a2"
CLEAVAGE_COLUMNS = (
    "dft_relative_cleavage_energy_difference_ev_per_a2",
    "fp_relative_cleavage_energy_difference_ev_per_a2",
)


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
    for p in params:
        mpl.rcParams[p] = params[p]
    return params


def load_residual_data(csv_path: str) -> pd.DataFrame:
    """Load and prepare residual data from CSV."""
    df = pd.read_csv(csv_path)
    missing = [column for column in (*PAIR_KEYS, SLOPE_COLUMN, *CLEAVAGE_COLUMNS) if column not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} is missing columns {missing}; rerun steps 10 and 11")
    df = df[df["model"].isin(MODEL_ORDER)].copy()
    df = df.rename(columns={"model": "Model", "residual_mu_o_ev": "Residual"})
    df["Model"] = pd.Categorical(df["Model"], categories=MODEL_ORDER, ordered=True)
    return df.sort_values("Model")


def filter_to_common_valid_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the MACE-OMat baseline pairs that have valid rows for every model."""
    model_keys = {}
    for model in MODEL_ORDER:
        model_rows = df[df["Model"] == model]
        if model_rows.duplicated(PAIR_KEYS, keep=False).any():
            raise ValueError(f"Found duplicate pair keys for model {model}")
        model_keys[model] = set(model_rows[PAIR_KEYS].itertuples(index=False, name=None))

    missing_models = [model for model in MODEL_ORDER if not model_keys[model]]
    if missing_models:
        raise ValueError(f"No valid residuals found for models: {missing_models}")

    baseline_keys = model_keys["mace-omat"]
    common_keys = set.intersection(*(model_keys[model] for model in MODEL_ORDER))
    print(f"MACE-OMat valid baseline pairs: {len(baseline_keys):,}")
    print(f"Pairs valid for all models: {len(common_keys):,}")
    for model in MODEL_ORDER:
        missing = len(baseline_keys - model_keys[model])
        print(f"  {model}: {missing:,} baseline pairs unavailable")

    pair_keys = pd.Series(list(zip(df["composition"], df["mpid"], df["pair_id"])), index=df.index)
    common_df = df[pair_keys.isin(common_keys)].copy()
    counts = common_df.groupby("Model", observed=False).size().reindex(MODEL_ORDER, fill_value=0)
    if counts.nunique() != 1 or counts.iloc[0] != len(common_keys):
        raise ValueError(f"Common-pair filtering produced inconsistent model counts: {counts.to_dict()}")
    print(f"Common valid pairs per model: {int(counts.iloc[0]):,}")
    return common_df.sort_values(["Model", *PAIR_KEYS])


def draw_residual_violin_broken(df, ax_top, ax_mid, ax_bottom, stats_ax, zoom) -> None:
    """Draw broken-axis violins of residuals (FP - DFT) on three stacked axes.

    The statistics legend and N box go in stats_ax; the middle axis spans [-zoom, zoom] (eV).
    """
    model_order = [model for model in MODEL_ORDER if model in df["Model"].unique()]

    # plasma trimmed to 0.12-0.88: truer purple, yellow visible on white
    plasma = mpl.colormaps["plasma"]
    colors = [plasma(0.12 + 0.76 * i / max(1, len(model_order) - 1)) for i in range(len(model_order))]

    zoom_min, zoom_max = -zoom, zoom
    y_min, y_max = df["Residual"].min(), df["Residual"].max()
    top_max = max(y_max + 0.05 * abs(y_max), zoom_max + 0.01)
    bot_min = min(y_min - 0.05 * abs(y_min), zoom_min - 0.01)

    model_stats = {}
    for model in model_order:
        model_data = df[df["Model"] == model]["Residual"]
        model_stats[model] = {
            "mean": float(model_data.mean()),
            "median": float(model_data.median()),
        }

    violin_data = []
    outlier_prop = 0.0005
    for model in model_order:
        model_data = df[df["Model"] == model]["Residual"]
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

        for i, model in enumerate(model_order):
            stats = model_stats[model]
            ax.hlines(stats["mean"], i - 0.4, i + 0.4, colors="red", linestyles="-.", linewidth=4)
            ax.hlines(stats["median"], i - 0.4, i + 0.4, colors="black", linewidth=4)

        for i, model in enumerate(model_order):
            model_data = df[df["Model"] == model]["Residual"]
            lower_bound = model_data.quantile(outlier_prop / 2)
            upper_bound = model_data.quantile(1 - outlier_prop / 2)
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
    ax_bottom.set_ylim(bot_min, zoom_min)
    ax_mid.yaxis.set_major_locator(MaxNLocator(nbins=7))

    ax_top.spines["bottom"].set_visible(False)
    ax_mid.spines["top"].set_visible(False)
    ax_mid.spines["bottom"].set_visible(False)
    ax_bottom.spines["top"].set_visible(False)

    ax_top.tick_params(labeltop=False, bottom=False)
    ax_mid.tick_params(bottom=False, top=False)
    ax_bottom.tick_params(top=False)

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
        model_data = df[df["Model"] == model]["Residual"]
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
            f"MAE = {mae_val:.2f}\nMedAE = {medae_val:.2f}",
            horizontalalignment="center",
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=1, edgecolor="gray"),
            fontsize=22,
            family="arial",
        )

    n_points = len(df[df["Model"] == model_order[0]]["Residual"])
    n_points_text = stats_ax.text(
        -0.01,
        0.68,
        f"N = {n_points:,}",
        transform=stats_ax.transAxes,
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

    ylabel = (
        r"$\Delta\mu_{\mathrm{O}}^{\mathrm{crit}} = \mu^{\mathrm{crit}}_{\mathrm{O,FP}} - "
        r"\mu^{\mathrm{crit}}_{\mathrm{O,DFT}}$ $\left(\mathrm{eV}\right)$"
    )
    ax_mid.set_ylabel(ylabel, size=28, labelpad=30)

    stats_legend_elements = [
        plt.Line2D([0], [0], color="red", lw=4, linestyle="-.", label="Mean"),
        plt.Line2D([0], [0], color="black", lw=4, label="Median"),
        plt.Line2D([0], [0], color="black", lw=2, linestyle="--", label="±σ"),
        plt.Line2D([0], [0], color="black", lw=1, alpha=0.5, label="Perfect (0)"),
    ]
    legend = stats_ax.legend(
        handles=stats_legend_elements,
        handlelength=2,  # long enough to show the dash-dot mean and dashed ±σ
        loc="upper left",
        bbox_to_anchor=(-0.06, 1.03),
        fontsize=22,
        frameon=True,
        fancybox=True,
        shadow=True,
        title="Statistics",
    )
    # N box just below the legend, aligned with its left edge
    renderer = stats_ax.figure.canvas.get_renderer()
    legend_box = legend.get_window_extent(renderer).transformed(stats_ax.transAxes.inverted())
    n_points_text.set_position((legend_box.x0 + 0.03, legend_box.y0 - 0.03))


def draw_bucket_histogram(axis, slope_values, values, min_value, xlabel, legend_loc) -> None:
    """Histogram of values for the two |slope difference| buckets: log-spaced bins (5 per decade from
    min_value, smaller values counted in the first bin), each bucket normalized to 100 %, with a
    dashed line at each bucket's median.
    legend_loc=None draws no legend."""
    slope_magnitudes = np.abs(np.asarray(slope_values))
    values = np.asarray(values)
    bins = 10 ** np.arange(np.log10(min_value), np.log10(values.max()) + 0.2, 0.2)
    buckets = (
        (
            slope_magnitudes <= SLOPE_BUCKET_CUTOFF,
            rf"$|\Delta\Gamma_{{\mathrm{{O}}}}| \leq {SLOPE_BUCKET_CUTOFF:g}$ O/$\mathrm{{\AA}}^2$",
            BUCKET_COLORS[0],
        ),
        (
            slope_magnitudes > SLOPE_BUCKET_CUTOFF,
            rf"$|\Delta\Gamma_{{\mathrm{{O}}}}| > {SLOPE_BUCKET_CUTOFF:g}$ O/$\mathrm{{\AA}}^2$",
            BUCKET_COLORS[1],
        ),
    )
    for mask, label, color in buckets:
        bucket_values = values[mask]
        axis.hist(
            np.clip(bucket_values, min_value, None),
            bins=bins,
            weights=np.full(bucket_values.size, 1 / bucket_values.size),
            histtype="bar",
            alpha=0.7,
            edgecolor="black",
            linewidth=0.8,
            color=color,
            label=label,
        )
        axis.axvline(
            np.median(bucket_values),
            color=color,
            linestyle="--",
            linewidth=3,
            zorder=4,
            path_effects=[pe.Stroke(linewidth=5, foreground="black"), pe.Normal()],
        )
    axis.set_xscale("log")
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.yaxis.set_major_locator(MultipleLocator(0.05))
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{100 * value:g}%"))
    axis.set_xlabel(xlabel, size=28)
    axis.set_ylabel(r"$N_{\mathrm{pairs}}\,/\,N_{\mathrm{total}}$ (%)", size=28)
    axis.set_ylim(bottom=0)
    axis.set_axisbelow(True)
    axis.grid(True, alpha=0.3, axis="y")
    if legend_loc:
        handles, _ = axis.get_legend_handles_labels()
        handles = handles[::-1]  # high-slope bucket on top
        handles.append(Line2D([], [], color="black", linestyle="--", linewidth=3, label="Median"))
        axis.legend(handles=handles, loc=legend_loc, frameon=True, fancybox=True, shadow=True)


def add_panel_label(ax, label, x):
    ax.text(x, 1.01, label, transform=ax.transAxes, ha="right", va="bottom", fontsize=28,
            fontweight="bold", clip_on=False)


def ylabel_right_x(ax):
    """x of the right edge of ax's y-axis title, in ax's axes coordinates."""
    box = ax.yaxis.label.get_window_extent(ax.figure.canvas.get_renderer())
    return ax.transAxes.inverted().transform((box.x1, 0))[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv-path", default=DEFAULT_CSV_PATH, help="step-11 intersection mu_O residuals CSV")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    print(f"Loading residuals from: {args.csv_path}")
    residuals = filter_to_common_valid_pairs(load_residual_data(args.csv_path))
    pairs = residuals[residuals["Model"] == "mace-omat"]
    if pairs[[SLOPE_COLUMN, *CLEAVAGE_COLUMNS]].isna().any().any():
        raise ValueError("MACE-OMat-0 pairs without slope or cleavage-energy differences; rerun steps 10 and 11")
    slope = pairs[SLOPE_COLUMN].to_numpy()
    mu_error = pairs["Residual"].abs().to_numpy()
    cleavage_error = 1000 * (pairs[CLEAVAGE_COLUMNS[0]] - pairs[CLEAVAGE_COLUMNS[1]]).abs().to_numpy()  # meV/A^2
    print(f"Pairs per panel: {len(pairs):,}")
    for name, values in (("|delta mu_O^crit| (eV)", mu_error), ("cleavage-energy error (meV/A^2)", cleavage_error)):
        for label, mask in (("<=", np.abs(slope) <= SLOPE_BUCKET_CUTOFF), (">", np.abs(slope) > SLOPE_BUCKET_CUTOFF)):
            print(f"  |delta Gamma_O| {label} {SLOPE_BUCKET_CUTOFF:g}: {mask.sum():,} pairs, "
                  f"median {name} {np.median(values[mask]):.4g}")

    set_rc_params()
    fig = plt.figure(figsize=(26.75, 12))
    # columns: violins | statistics legend | spacer for the (b)/(c) y-labels | histograms
    outer = fig.add_gridspec(1, 4, width_ratios=[1.15, 0.32, 0.19, 1.0], wspace=0.05)
    left = outer[0].subgridspec(3, 1, height_ratios=[1, 3, 1], hspace=0.08)
    ax_top = fig.add_subplot(left[0])
    ax_mid = fig.add_subplot(left[1], sharex=ax_top)
    ax_bottom = fig.add_subplot(left[2], sharex=ax_top)
    stats_ax = fig.add_subplot(outer[1])
    stats_ax.axis("off")
    right = outer[3].subgridspec(2, 1, hspace=0.35)
    ax_b = fig.add_subplot(right[0])
    ax_c = fig.add_subplot(right[1])

    draw_residual_violin_broken(residuals, ax_top, ax_mid, ax_bottom, stats_ax=stats_ax, zoom=VIOLIN_ZOOM)
    ax_mid.yaxis.set_major_locator(MultipleLocator(2))   # -4, -2, 0, 2, 4 within the +/-4.5 eV core
    for ax in (ax_top, ax_mid):                      # shared x: model names only on the bottom axis
        plt.setp(ax.get_xticklabels(), visible=False)
    draw_bucket_histogram(ax_b, slope, mu_error, MIN_MU_ERROR, MU_ERROR_LABEL, legend_loc=None)
    draw_bucket_histogram(ax_c, slope, cleavage_error, MIN_ENERGY_ERROR, ENERGY_ERROR_LABEL, legend_loc="upper left")
    for ax in (ax_b, ax_c):                          # shared y range; headroom for the bucket legend in (c)
        ax.set_ylim(0, 0.22)
    ax_b.set_xlim(0.01, 10)                          # zoom on the bulk of each distribution; tails are cut off
    ax_c.set_xlim(0.1, 100)
    add_panel_label(ax_top, "(a)", -0.13)
    fig.canvas.draw()                                # lay out the y-axis titles before measuring them
    for ax, label in ((ax_b, "(b)"), (ax_c, "(c)")):  # over the y-axis titles, clear of the tick labels
        add_panel_label(ax, label, ylabel_right_x(ax))

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "intersection_mu_o_residuals_slope_buckets.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
