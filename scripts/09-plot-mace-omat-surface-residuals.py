#!/usr/bin/env python3
"""
Plot mace-omat surface energy residuals directly from the extracted per-model CSV.

This reuses the broken-axis violin styling from the OCP analysis plotting script
and produces three plots:
  - static residuals
  - from_initial residuals
  - from_final residuals

Output is written to FP-benchmarking-concise/figures by default.
"""

import argparse
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib import patheffects as pe
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
REPO_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_FIGURES_DIR = os.path.join(REPO_DIR, "figures")
DEFAULT_CSV = os.path.join(REPO_DIR, "data", "8_csvs", "per_model_residuals.csv")
MODEL_ORDER = ["mace-mp0", "mace-mpa", "mace-omat"]
MODEL_DISPLAY_NAMES = {
    "mace-mp0": "MACE-MP-0",
    "mace-mpa": "MACE-MPA-0",
    "mace-omat": "MACE-OMat-0",
}
SAMPLE_TYPE_TO_SECTION = {
    "static": "static",
    "relax_init": "from_initial",
    "relax_final": "from_final",
}
MACE_OMAT_STATIC_RESIDUAL_ABS_CUTOFF = 1.0
# Toggleable per-row absolute residual filter (easy to remove)
ABS_FILTER_ENABLED = True
ABS_FILTER_CUTOFF = 1.0

# Paths for initial/final static-only CSVs produced by the extractor
DEFAULT_INITIAL_STATIC_CSV = os.path.join(REPO_DIR, "data", "8_csvs", "per_model_residuals_initial_static.csv")
DEFAULT_FINAL_STATIC_CSV = os.path.join(REPO_DIR, "data", "8_csvs", "per_model_residuals_final_static.csv")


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


def plot_residual_violin_broken(plot_df, output_dir, save_name):
    """
    Create a broken-axis violin plot for residuals (model - DFT predictions) to zoom
    in on the core distribution while still showing outliers.
    """
    if len(plot_df) == 0:
        print(f"No residual data available for {save_name}")
        return

    # Always use full data for plotting (no cropping/filtering here)

    set_rc_params()
    model_order = [model for model in MODEL_ORDER if model in plot_df['Model'].unique()]

    import matplotlib.cm as cm
    try:
        turbo = mpl.colormaps['plasma']
    except AttributeError:
        turbo = plt.cm.get_cmap('plasma')

    colors = [turbo(i / max(1, len(model_order) - 1)) for i in range(len(model_order))]

    abs_res = plot_df['Residual'].abs()
    p = abs_res.quantile(0.95)
    sym_zoom = max(p * 1.85, 0.05)

    zoom_min, zoom_max = -sym_zoom, sym_zoom
    y_min, y_max = plot_df['Residual'].min(), plot_df['Residual'].max()

    top_max = max(y_max + 0.05 * abs(y_max), zoom_max + 0.01)
    bot_min = min(y_min - 0.05 * abs(y_min), zoom_min - 0.01)

    fig, (ax_top, ax_mid, ax_bottom) = plt.subplots(3, 1, sharex=True, 
                                                    gridspec_kw={'height_ratios': [1, 3, 1]},
                                                    figsize=(10, 10))
    fig.subplots_adjust(hspace=0.08)

    # Pre-compute statistics from FULL data (not truncated)
    model_stats = {}
    for model in model_order:
        model_data = plot_df[plot_df['Model'] == model]['Residual']
        if len(model_data) > 0:
            model_stats[model] = {
                'mean': float(model_data.mean()),
                'median': float(model_data.median())
            }
        else:
            model_stats[model] = {'mean': None, 'median': None}

    # Prepare truncated data for visualization only
    violin_data = []
    outlier_prop = 0.00005
    for model in model_order:
        model_data = plot_df[plot_df['Model'] == model]['Residual']
        if len(model_data) > 0:
            lower_bound = model_data.quantile(outlier_prop / 2)
            upper_bound = model_data.quantile(1 - outlier_prop / 2)
            truncated_data = model_data[(model_data >= lower_bound) & (model_data <= upper_bound)].values
            if len(truncated_data) > 50000:
                truncated_data = np.random.choice(truncated_data, 50000, replace=False)
            violin_data.append(truncated_data)
        else:
            violin_data.append(np.array([]))

    for ax in [ax_top, ax_mid, ax_bottom]:
        pts = 2000 if ax == ax_mid else 100
        violin_parts = ax.violinplot(
            violin_data,
            positions=range(len(model_order)),
            showmeans=False, showmedians=False, widths=0.7,
            points=pts
        )

        for i, (part, color) in enumerate(zip(violin_parts['bodies'], colors)):
            part.set_facecolor(color)
            part.set_alpha(0.7)
            part.set_edgecolor('black')
            part.set_linewidth(2.5)

        if 'cbars' in violin_parts:
            violin_parts['cbars'].set_color('black')
        if 'cmaxes' in violin_parts:
            violin_parts['cmaxes'].set_visible(False)
        if 'cmins' in violin_parts:
            violin_parts['cmins'].set_visible(False)
        if 'cmeans' in violin_parts:
            violin_parts['cmeans'].set_visible(False)
        if 'cmedians' in violin_parts:
            violin_parts['cmedians'].set_visible(False)

        # Manually add mean and median lines from full data statistics
        for i, model in enumerate(model_order):
            stats = model_stats[model]
            if stats['mean'] is not None:
                ax.hlines(stats['mean'], i - 0.2, i + 0.2, colors='red', linewidth=2)
            if stats['median'] is not None:
                ax.hlines(stats['median'], i - 0.2, i + 0.2, colors='black', linewidth=2)

        for i, model in enumerate(model_order):
            model_data = plot_df[plot_df['Model'] == model]['Residual']
            if len(model_data) > 0:
                outlier_prop = 0.00025
                lower_bound = model_data.quantile(outlier_prop / 2)
                upper_bound = model_data.quantile(1 - outlier_prop / 2)
                fliers = model_data[(model_data < lower_bound) | (model_data > upper_bound)]
                ax.scatter([i]*len(fliers), fliers, marker='o', facecolors='none', edgecolors='gray', s=15, linewidths=1.5, zorder=3)

        ax.set_ylabel('')
        ax.set_xlabel('')
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_facecolor('white')

    ax_top.set_ylim(zoom_max, top_max)
    ax_mid.set_ylim(zoom_min, zoom_max)
    ax_bottom.set_ylim(bot_min, zoom_min)

    ax_top.spines['bottom'].set_visible(False)
    ax_mid.spines['top'].set_visible(False)
    ax_mid.spines['bottom'].set_visible(False)
    ax_bottom.spines['top'].set_visible(False)

    ax_top.tick_params(labeltop=False, bottom=False)
    ax_mid.tick_params(bottom=False, top=False)
    ax_bottom.tick_params(top=False)

    ax_bottom.set_xticks(range(len(model_order)))
    ax_bottom.set_xticklabels([MODEL_DISPLAY_NAMES.get(model, model) for model in model_order])

    ax_mid.axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.5)

    dx = 0.0125
    dy_top = 0.015
    dy_mid = 0.005
    dy_bot = 0.015

    kwargs = dict(color='k', clip_on=False, lw=2)

    ax_top.plot((-dx, +dx), (-dy_top, +dy_top), transform=ax_top.transAxes, **kwargs)
    ax_top.plot((1 - dx, 1 + dx), (-dy_top, +dy_top), transform=ax_top.transAxes, **kwargs)

    ax_mid.plot((-dx, +dx), (1 - dy_mid, 1 + dy_mid), transform=ax_mid.transAxes, **kwargs)
    ax_mid.plot((1 - dx, 1 + dx), (1 - dy_mid, 1 + dy_mid), transform=ax_mid.transAxes, **kwargs)
    ax_mid.plot((-dx, +dx), (-dy_mid, +dy_mid), transform=ax_mid.transAxes, **kwargs)
    ax_mid.plot((1 - dx, 1 + dx), (-dy_mid, +dy_mid), transform=ax_mid.transAxes, **kwargs)

    ax_bottom.plot((-dx, +dx), (1 - dy_bot, 1 + dy_bot), transform=ax_bottom.transAxes, **kwargs)
    ax_bottom.plot((1 - dx, 1 + dx), (1 - dy_bot, 1 + dy_bot), transform=ax_bottom.transAxes, **kwargs)

    for i, model in enumerate(model_order):
        model_data = plot_df[plot_df['Model'] == model]['Residual']
        if len(model_data) > 0:
            # Use pre-computed statistics from full data
            stats = model_stats[model]
            mean_val = stats['mean']
            median_val = stats['median']
            mae_val = abs(model_data).mean()
            medAE_val = abs(model_data).median()

            boxen_width = 0.35
            x_start = i - boxen_width
            x_end = i + boxen_width

            ax_mid.plot([x_start, x_end], [mean_val + model_data.std(), mean_val + model_data.std()], color='black', linewidth=2, linestyle='--', alpha=1)
            ax_mid.plot([x_start, x_end], [mean_val - model_data.std(), mean_val - model_data.std()], color='black', linewidth=2, linestyle='--', alpha=1)

            stats_text = f'MAE={mae_val:.3f}\nMedAE={medAE_val:.3f}'
            ax_mid.text(i, zoom_max * 0.85, stats_text,
                   horizontalalignment='center', verticalalignment='top',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=1, edgecolor='gray'),
                   fontsize=20, family='monospace')

    if len(model_order) > 0:
        n_points = len(plot_df[plot_df['Model'] == model_order[0]]['Residual'])
        n_points_text = ax_top.text(1.06, -1, f'N = {n_points:,}',
               transform=ax_top.transAxes,
               horizontalalignment='left', verticalalignment='top',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=1, edgecolor='gray'),
               fontsize=22, family='monospace')
        n_points_text.get_bbox_patch().set_path_effects([
            pe.SimplePatchShadow(offset=(2, -2), shadow_rgbFace='0.55', alpha=0.35),
            pe.Normal(),
        ])

    ylabel = r"$\gamma_{\mathrm{FP}} - \gamma_{\mathrm{DFT}}$ $\left(\frac{\mathrm{eV}}{\mathrm{\AA}^2}\right)$"

    ax_mid.set_ylabel(ylabel, size=28, labelpad=30)
    ax_bottom.set_xlabel("Model and training dataset", size=28, labelpad=20)

    stats_legend_elements = [
        plt.Line2D([0], [0], color='red', lw=2, label='Mean'),
        plt.Line2D([0], [0], color='black', lw=2, label='Median'),
        plt.Line2D([0], [0], color='black', lw=2, linestyle='--', label='±1σ'),
        plt.Line2D([0], [0], color='black', lw=1, alpha=0.5, label='Perfect (0)')
    ]
    ax_top.legend(handles=stats_legend_elements, loc='center left', bbox_to_anchor=(1.03, 0), 
                  fontsize=22, frameon=True, fancybox=True, shadow=True, title='Statistics')

    filename = f"{save_name}.png"
        
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Broken axis residual violin plot saved to: {save_path}")
    plt.close()


def load_residual_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    # Optional per-row absolute residual filter applied to all models.
    # Set ABS_FILTER_ENABLED = False to disable.
    if ABS_FILTER_ENABLED:
        before = len(df)
        # keep only rows with a numeric residual and abs <= cutoff
        df = df[df["surface_energy_residual"].notna() & (df["surface_energy_residual"].abs() <= ABS_FILTER_CUTOFF)].copy()
        removed = before - len(df)
        print(f"Applied per-row abs({ABS_FILTER_CUTOFF}) filter: removed {removed:,} rows")
    df = df[
        df["model"].isin(MODEL_ORDER)
        & df["sample_type"].isin(SAMPLE_TYPE_TO_SECTION.keys())
        & df["surface_energy_residual"].notna()
    ].copy()

    if df.empty:
        return pd.DataFrame(columns=["Section", "Model", "SlabID", "Residual"])

    print(f"Remaining data: {len(df)} rows")

    df["Section"] = df["sample_type"].map(SAMPLE_TYPE_TO_SECTION)
    df = df.rename(
        columns={
            "model": "Model",
            "sample_id": "SlabID",
            "surface_energy_residual": "Residual",
        }
    )
    return df[["Section", "Model", "SlabID", "Residual"]]


def load_residual_csv(csv_path: str) -> pd.DataFrame:
    """Load a per-model residual CSV (e.g. initial/static-only or final/static-only)
    and return the DataFrame shaped for plotting (Section, Model, SlabID, Residual).
    """
    df = pd.read_csv(csv_path)

    # Apply same per-row absolute filter as main loader if enabled
    if ABS_FILTER_ENABLED:
        before = len(df)
        df = df[df["surface_energy_residual"].notna() & (df["surface_energy_residual"].abs() <= ABS_FILTER_CUTOFF)].copy()
        removed = before - len(df)
        print(f"Applied per-row abs({ABS_FILTER_CUTOFF}) filter to {os.path.basename(csv_path)}: removed {removed:,} rows")

    df = df[
        df["model"].isin(MODEL_ORDER)
        & df["sample_type"].isin(SAMPLE_TYPE_TO_SECTION.keys())
        & df["surface_energy_residual"].notna()
    ].copy()

    if df.empty:
        return pd.DataFrame(columns=["Section", "Model", "SlabID", "Residual"])

    df["Section"] = df["sample_type"].map(SAMPLE_TYPE_TO_SECTION)
    df = df.rename(
        columns={
            "model": "Model",
            "sample_id": "SlabID",
            "surface_energy_residual": "Residual",
        }
    )
    return df[["Section", "Model", "SlabID", "Residual"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot mace-omat surface residuals from merged FP JSONs")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--csv-path", type=str, default=DEFAULT_CSV)
    # Crop value removed: always plot full residual distribution
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 80)
    print("PLOTTING MACE-OMAT SURFACE RESIDUALS")
    print("=" * 80)
    print(f"CSV path: {args.csv_path}")
    print(f"Output directory: {args.output_dir}")

    residual_df = load_residual_data(args.csv_path)

    for section in ["static", "from_initial", "from_final"]:
        plot_df = residual_df[residual_df["Section"] == section][["Model", "Residual"]].copy()
        print(f"\n{section}: {len(plot_df)} residuals")
        
        # Debug: Show max absolute residuals by model AFTER filtering
        max_res_by_model = plot_df.groupby('Model')['Residual'].apply(lambda x: x.abs().max())
        print(f"  Max |residual| by model (AFTER filter):")
        for model in MODEL_ORDER:
            if model in max_res_by_model.index:
                print(f"    {model}: {max_res_by_model[model]:.6f}")

        if len(plot_df) == 0:
            print(f"Skipping {section} because no residuals were found")
            continue

        # Print top 10 highest absolute residuals
        section_full_df = residual_df[residual_df["Section"] == section].copy()
        section_full_df["AbsResidual"] = section_full_df["Residual"].abs()
        top_10 = section_full_df.nlargest(10, "AbsResidual")
        print(f"\n  Top 10 slabs with highest |residual|:")
        for i, row in top_10.iterrows():
            slab_id = row.get("SlabID", "N/A")
            residual = row["Residual"]
            print(f"    {slab_id:60s} : {residual:10.6f} eV/Å²")

        save_name = f"mace_omat_surface_residuals_{section}_broken"
        plot_residual_violin_broken(plot_df, args.output_dir, save_name)

    # Also generate plots from initial-step-only and final-step-only static CSVs
    print('\nGenerating plots from initial-step-only static predictions...')
    if os.path.exists(DEFAULT_INITIAL_STATIC_CSV):
        init_df = load_residual_csv(DEFAULT_INITIAL_STATIC_CSV)
        plot_df = init_df[init_df["Section"] == "static"][['Model', 'Residual']].copy()
        print(f"initial static: {len(plot_df)} residuals")
        if len(plot_df) > 0:
            save_name = "mace_omat_surface_residuals_initial_static_broken"
            plot_residual_violin_broken(plot_df, args.output_dir, save_name)
    else:
        print(f"Initial static CSV not found: {DEFAULT_INITIAL_STATIC_CSV}")

    print('\nGenerating plots from final-step-only static predictions...')
    if os.path.exists(DEFAULT_FINAL_STATIC_CSV):
        final_df = load_residual_csv(DEFAULT_FINAL_STATIC_CSV)
        plot_df = final_df[final_df["Section"] == "static"][['Model', 'Residual']].copy()
        print(f"final static: {len(plot_df)} residuals")
        if len(plot_df) > 0:
            save_name = "mace_omat_surface_residuals_final_static_broken"
            plot_residual_violin_broken(plot_df, args.output_dir, save_name)
    else:
        print(f"Final static CSV not found: {DEFAULT_FINAL_STATIC_CSV}")

    print("=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()