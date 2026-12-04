"""Plot oxygen chemical potential (mu_o) residuals from intersection phase diagrams.

Generates broken-axis violin plots showing the distribution of mu_o prediction errors
for each FP model, using the same formatting as surface residuals plots.
"""
import argparse
import os
from typing import Optional

import matplotlib as mpl
from matplotlib import patheffects as pe
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Configuration
SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data")
DEFAULT_CSV_PATH = os.path.join(DATA_DIR, "11_csvs", "intersection_mu_o_residuals.csv")
DEFAULT_OUTPUT_DIR = os.path.join(SCRIPT_DIR, "..", "figures")

# Model display order
MODEL_ORDER = ["mace-mp0", "mace-mpa", "mace-omat"]
MODEL_DISPLAY_NAMES = {
    "mace-mp0": "MACE-MP-0",
    "mace-mpa": "MACE-MPA-0",
    "mace-omat": "MACE-OMat-0",
}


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
        "xtick.labelsize": 20,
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


def load_residual_data(csv_path: str) -> pd.DataFrame:
    """Load and prepare residual data from CSV."""
    df = pd.read_csv(csv_path)
    
    # Filter to models in MODEL_ORDER
    df = df[df["model"].isin(MODEL_ORDER)].copy()
    
    # Rename columns for consistent naming
    df = df.rename(columns={
        "model": "Model",
        "residual_mu_o_ev": "Residual",
    })
    
    # Reorder by MODEL_ORDER
    df["Model"] = pd.Categorical(df["Model"], categories=MODEL_ORDER, ordered=True)
    
    return df.sort_values("Model")


def filter_to_common_valid_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the MACE-OMat baseline pairs that have valid rows for every model."""
    pair_columns = ["composition", "mpid", "pair_id"]
    missing_columns = [column for column in pair_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Residual CSV is missing pair-key columns: {missing_columns}")

    model_keys = {}
    for model in MODEL_ORDER:
        model_rows = df[df["Model"] == model]
        if model_rows.duplicated(pair_columns, keep=False).any():
            raise ValueError(f"Found duplicate pair keys for model {model}")
        model_keys[model] = set(model_rows[pair_columns].itertuples(index=False, name=None))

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

    pair_keys = pd.Series(
        list(zip(df["composition"], df["mpid"], df["pair_id"])),
        index=df.index,
    )
    common_df = df[pair_keys.isin(common_keys)].copy()
    counts = common_df.groupby("Model", observed=False).size().reindex(MODEL_ORDER, fill_value=0)
    if counts.nunique() != 1 or counts.iloc[0] != len(common_keys):
        raise ValueError(f"Common-pair filtering produced inconsistent model counts: {counts.to_dict()}")
    print(f"Common valid pairs per model: {int(counts.iloc[0]):,}")
    return common_df.sort_values(["Model", *pair_columns])


def plot_residual_violin_broken(
    df: pd.DataFrame,
    output_dir: str,
    save_name: str = "intersection_mu_o_residuals_broken",
    crop_value: Optional[float] = None,
) -> None:
    """Create a broken-axis violin plot for residuals (FP - DFT)."""
    if len(df) == 0:
        print(f"No residual data available for {save_name}")
        return

    if crop_value is not None:
        df = df[(df["Residual"] >= -crop_value) & (df["Residual"] <= crop_value)]
        if len(df) == 0:
            return

    set_rc_params()
    model_order = [model for model in MODEL_ORDER if model in df["Model"].unique()]

    try:
        plasma = mpl.colormaps["plasma"]
    except AttributeError:
        plasma = plt.cm.get_cmap("plasma")

    colors = [plasma(i / max(1, len(model_order) - 1)) for i in range(len(model_order))]

    abs_res = df["Residual"].abs()
    p = abs_res.quantile(0.95)
    sym_zoom = max(p * 1.85, 0.05)

    zoom_min, zoom_max = -sym_zoom, sym_zoom
    y_min, y_max = df["Residual"].min(), df["Residual"].max()

    top_max = max(y_max + 0.05 * abs(y_max), zoom_max + 0.01)
    bot_min = min(y_min - 0.05 * abs(y_min), zoom_min - 0.01)

    fig, (ax_top, ax_mid, ax_bottom) = plt.subplots(
        3,
        1,
        sharex=True,
        gridspec_kw={"height_ratios": [1, 3, 1]},
        figsize=(10, 10),
    )
    fig.subplots_adjust(hspace=0.08)

    model_stats = {}
    for model in model_order:
        model_data = df[df["Model"] == model]["Residual"]
        if len(model_data) > 0:
            model_stats[model] = {
                "mean": float(model_data.mean()),
                "median": float(model_data.median()),
            }
        else:
            model_stats[model] = {"mean": None, "median": None}

    violin_data = []
    outlier_prop = 0.0005
    for model in model_order:
        model_data = df[df["Model"] == model]["Residual"]
        if len(model_data) > 0:
            lower_bound = model_data.quantile(outlier_prop / 2)
            upper_bound = model_data.quantile(1 - outlier_prop / 2)
            truncated_data = model_data[(model_data >= lower_bound) & (model_data <= upper_bound)].values
            if len(truncated_data) > 50000:
                truncated_data = np.random.default_rng(0).choice(truncated_data, 50000, replace=False)  # fixed seed: reproducible violins
            violin_data.append(truncated_data)
        else:
            violin_data.append(np.array([]))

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

        if "cbars" in violin_parts:
            violin_parts["cbars"].set_color("black")
        if "cmaxes" in violin_parts:
            violin_parts["cmaxes"].set_visible(False)
        if "cmins" in violin_parts:
            violin_parts["cmins"].set_visible(False)
        if "cmeans" in violin_parts:
            violin_parts["cmeans"].set_visible(False)
        if "cmedians" in violin_parts:
            violin_parts["cmedians"].set_visible(False)

        for i, model in enumerate(model_order):
            stats = model_stats[model]
            if stats["mean"] is not None:
                ax.hlines(stats["mean"], i - 0.4, i + 0.4, colors="red", linewidth=2)
            if stats["median"] is not None:
                ax.hlines(stats["median"], i - 0.4, i + 0.4, colors="black", linewidth=2)

        for i, model in enumerate(model_order):
            model_data = df[df["Model"] == model]["Residual"]
            if len(model_data) > 0:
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

    ax_top.spines["bottom"].set_visible(False)
    ax_mid.spines["top"].set_visible(False)
    ax_mid.spines["bottom"].set_visible(False)
    ax_bottom.spines["top"].set_visible(False)

    ax_top.tick_params(labeltop=False, bottom=False)
    ax_mid.tick_params(bottom=False, top=False)
    ax_bottom.tick_params(top=False)

    ax_bottom.set_xticks(range(len(model_order)))
    ax_bottom.set_xticklabels([MODEL_DISPLAY_NAMES.get(model, model) for model in model_order])

    ax_mid.axhline(y=0, color="black", linestyle="-", linewidth=1, alpha=0.5)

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
        if len(model_data) > 0:
            stats = model_stats[model]
            mean_val = stats["mean"]
            mae_val = abs(model_data).mean()
            medae_val = abs(model_data).median()

            boxen_width = 0.35
            x_start = i - boxen_width
            x_end = i + boxen_width

            ax_mid.plot(
                [x_start, x_end],
                [mean_val + model_data.std(), mean_val + model_data.std()],
                color="black",
                linewidth=2,
                linestyle="--",
                alpha=1,
            )
            ax_mid.plot(
                [x_start, x_end],
                [mean_val - model_data.std(), mean_val - model_data.std()],
                color="black",
                linewidth=2,
                linestyle="--",
                alpha=1,
            )

            stats_text = f"MAE={mae_val:.3f}\nMedAE={medae_val:.3f}"
            ax_mid.text(
                i,
                zoom_max * 0.85,
                stats_text,
                horizontalalignment="center",
                verticalalignment="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=1, edgecolor="gray"),
                fontsize=20,
                family="monospace",
            )

    if len(model_order) > 0:
        n_points = len(df[df["Model"] == model_order[0]]["Residual"])
        n_points_text = ax_top.text(
            1.06,
            -1,
            f"N = {n_points:,}",
            transform=ax_top.transAxes,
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

    ylabel = r"$\mu^{\mathrm{crit}}_{\mathrm{O,FP}} - \mu^{\mathrm{crit}}_{\mathrm{O,DFT}}$ $\left(\mathrm{eV}\right)$"
    ax_mid.set_ylabel(ylabel, size=28, labelpad=30)
    ax_bottom.set_xlabel("Model and training dataset", size=28, labelpad=20)

    stats_legend_elements = [
        plt.Line2D([0], [0], color="red", lw=2, label="Mean"),
        plt.Line2D([0], [0], color="black", lw=2, label="Median"),
        plt.Line2D([0], [0], color="black", lw=2, linestyle="--", label="±1σ"),
        plt.Line2D([0], [0], color="black", lw=1, alpha=0.5, label="Perfect (0)"),
    ]
    ax_top.legend(handles=stats_legend_elements, loc='center left', bbox_to_anchor=(1.03, 0), 
                  fontsize=22, frameon=True, fancybox=True, shadow=True, title='Statistics')

    if crop_value is not None:
        filename = f"{save_name}_crop{crop_value:.3f}.png"
    else:
        filename = f"{save_name}.png"

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, filename)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"Broken axis residual violin plot saved to: {out_path}")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot oxygen chemical potential (mu_o) residuals from intersection phase diagrams"
    )
    parser.add_argument(
        "--csv-path",
        default=DEFAULT_CSV_PATH,
        help="Path to intersection mu_o residuals CSV",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to save plots",
    )
    parser.add_argument(
        "--crop-value",
        type=float,
        default=None,
        help="Crop residuals to [-crop-value, crop-value] before plotting/metrics (default: no cropping)",
    )
    args = parser.parse_args()

    if not os.path.exists(args.csv_path):
        raise FileNotFoundError(f"CSV not found: {args.csv_path}")

    print(f"Loading residuals from: {args.csv_path}")
    df_full = load_residual_data(args.csv_path)
    df_full = filter_to_common_valid_pairs(df_full)
    
    print(f"Total data points: {len(df_full):,}")
    print(f"Models: {sorted(df_full['Model'].unique())}")

    print("\nGenerating plots...")
    
    # Plot 1: All data
    print("\n1. All data:")
    plot_residual_violin_broken(df_full, args.output_dir, save_name="intersection_mu_o_residuals_broken")
    
    # Plot 2: dft_mu_o_ev in [-10, 0]
    print("\n2. dft_mu_o_ev in [-10, 0]:")
    df_neg10_0 = df_full[(df_full["dft_mu_o_ev"] >= -10) & (df_full["dft_mu_o_ev"] <= 0)].copy()
    print(f"   Data points: {len(df_neg10_0):,}")
    if len(df_neg10_0) > 0:
        plot_residual_violin_broken(df_neg10_0, args.output_dir, save_name="intersection_mu_o_residuals_broken_dft_-10_to_0")
    
    # Plot 3: dft_mu_o_ev in [-10, 10]
    print("\n3. dft_mu_o_ev in [-10, 10]:")
    df_neg10_10 = df_full[(df_full["dft_mu_o_ev"] >= -10) & (df_full["dft_mu_o_ev"] <= 10)].copy()
    print(f"   Data points: {len(df_neg10_10):,}")
    if len(df_neg10_10) > 0:
        plot_residual_violin_broken(df_neg10_10, args.output_dir, save_name="intersection_mu_o_residuals_broken_dft_-10_to_10")
    
    print("\nDone!")


if __name__ == "__main__":
    main()
