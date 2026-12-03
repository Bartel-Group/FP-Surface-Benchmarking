#!/usr/bin/env python3
"""Plot oxygen chemical potential residuals versus pressure ratio.

This step-13 script reads the combined residual CSV produced by the intersection
extraction workflow and generates pressure-ratio plots for the full dataset.
Optional DFT-chemical-potential subsets can be requested with repeated
``--subset-dft-range`` arguments.
"""

import argparse
import os
from typing import List, Optional, Sequence, Tuple

import matplotlib as mpl
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data")
DEFAULT_CSV_PATH = os.path.join(DATA_DIR, "11_csvs", "intersection_mu_o_residuals.csv")
DEFAULT_OUTPUT_DIR = os.path.join(SCRIPT_DIR, "..", "figures")

MODEL_ORDER = ["mace-mp0", "mace-mpa", "mace-omat"]
MODEL_DISPLAY_NAMES = {
    "mace-mp0": "MACE-MP",
    "mace-mpa": "MACE-MP+Alex",
    "mace-omat": "MACE-OMat",
}
DEFAULT_TEMPERATURE = 1000.0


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
    for key, value in params.items():
        mpl.rcParams[key] = value
    return params


def load_residual_data(csv_path: str) -> pd.DataFrame:
    """Load the residual CSV and normalize the columns needed for plotting."""
    df = pd.read_csv(csv_path)

    required_columns = {"model", "dft_mu_o_ev", "residual_mu_o_ev"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {sorted(missing_columns)}")

    df = df[df["model"].isin(MODEL_ORDER)].copy()
    df = df.rename(
        columns={
            "model": "Model",
            "residual_mu_o_ev": "Residual",
        }
    )
    df["Model"] = pd.Categorical(df["Model"], categories=MODEL_ORDER, ordered=True)
    df["AbsResidual"] = df["Residual"].abs()
    return df.sort_values(["Model", "dft_mu_o_ev", "Residual"])


def mu_to_pressure_ratio(delta_mu_eV: Sequence[float], temperature_K: float) -> np.ndarray:
    """Convert a chemical potential difference to a pressure ratio.

    For oxygen gas: mu_O = mu_O^0(T) + 1/2 * R * T * ln(P_O2)
    So P_O2,2 / P_O2,1 = exp(2 * delta_mu_O / (R * T)).
    """
    r_ev_per_k = 8.617333e-5
    return np.exp(2.0 * np.asarray(delta_mu_eV) / (r_ev_per_k * temperature_K))


def format_range_value(value: float) -> str:
    """Format a range endpoint for stable filenames."""
    if float(value).is_integer():
        return str(int(value))
    return f"{value:g}"


def subset_by_dft_range(df: pd.DataFrame, lower: float, upper: float) -> pd.DataFrame:
    """Return rows with dft_mu_o_ev in the requested inclusive range."""
    return df[(df["dft_mu_o_ev"] >= lower) & (df["dft_mu_o_ev"] <= upper)].copy()


def plot_residual_vs_pressure_ratio(
    df: pd.DataFrame,
    output_dir: str,
    save_name: str,
    temperature: float = DEFAULT_TEMPERATURE,
) -> None:
    """Create a pressure-ratio plot with CDF overlays for the given residual subset."""
    if len(df) == 0:
        print(f"No residual data available for {save_name}")
        return

    set_rc_params()
    model_order = [model for model in MODEL_ORDER if model in df["Model"].unique()]
    if len(model_order) == 0:
        print(f"No supported models available for {save_name}")
        return

    try:
        plasma = mpl.colormaps["plasma"]
    except AttributeError:
        plasma = plt.cm.get_cmap("plasma")

    colors = [plasma(i / max(1, len(model_order) - 1)) for i in range(len(model_order))]
    model_colors = dict(zip(model_order, colors))

    fig, ax = plt.subplots(figsize=(9, 9))
    x_lin = np.linspace(0.0, 0.3, 400)
    pressure_ratio_from_mu = mu_to_pressure_ratio(x_lin, temperature)

    ax_pct = ax.twinx()
    ax_pct.set_ylim(0, 100)
    ax_pct.set_ylabel(r"Percent of samples ≤ $|\Delta\mu^{\mathrm{crit}}|$ (%)", size=28, labelpad=16)
    ax_pct.tick_params(axis="y", labelsize=24)

    for model in model_order:
        model_df = df[df["Model"] == model]
        if len(model_df) == 0:
            continue

        sorted_abs_residuals = np.sort(model_df["AbsResidual"].values)
        counts = np.searchsorted(sorted_abs_residuals, x_lin, side="right")
        percentages = counts / max(1, len(sorted_abs_residuals)) * 100.0

        line = ax_pct.plot(
            x_lin,
            percentages,
            color=model_colors[model],
            linewidth=2.5,
            linestyle="-",
            zorder=4,
            label=MODEL_DISPLAY_NAMES.get(model, model),
        )
        line[0].set_path_effects(
            [patheffects.Stroke(linewidth=3.5, foreground="black"), patheffects.Normal()]
        )

    pressure_line = ax.plot(
        x_lin,
        pressure_ratio_from_mu,
        color="black",
        linestyle="--",
        linewidth=2.5,
        alpha=0.8,
        zorder=3,
        label=r"$(p_{\mathrm{FP}}/p_{\mathrm{DFT}}) = f(|\Delta\mu^{\mathrm{crit}}|)$",
    )
    pressure_line[0].set_path_effects(
        [patheffects.Stroke(linewidth=3.5, foreground="black"), patheffects.Normal()]
    )

    ax.set_xlabel(r"$|\mu^{\mathrm{crit}}_{\mathrm{O,FP}} - \mu^{\mathrm{crit}}_{\mathrm{O,DFT}}|$ $(\mathrm{eV})$", size=28, labelpad=20)
    ax.set_ylabel(r"$\frac{p_{\mathrm{FP}}}{p_{\mathrm{DFT}}}$", size=28)
    ax.set_xlim(0.0, 0.3)
    ax.set_yscale("log")
    # set y-limits so that the pressure-ratio at x=0.3 defines the y-limit
    pr_at_03 = float(mu_to_pressure_ratio([0.3], temperature)[0])
    y_min = min(1.0, pr_at_03)
    y_max = max(1.0, pr_at_03)
    ax.set_ylim(y_min, y_max)
    ax.grid(True, alpha=0.3, which="both")
    ax.set_facecolor("white")

    pct_handles, pct_labels = ax_pct.get_legend_handles_labels()
    temp_handle = plt.Line2D([0], [0], color="none", lw=0)
    combined_handles = pct_handles + pressure_line + [temp_handle]
    combined_labels = list(pct_labels) + [r"$(p_{\mathrm{FP}}/p_{\mathrm{DFT}}) = f(|\Delta\mu^{\mathrm{crit}}|)$", f"T = {temperature:g} K"]
    legend = ax.legend(
        handles=combined_handles,
        labels=combined_labels,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        fontsize=22,
        frameon=True,
        fancybox=True,
        shadow=True,
    )
    ax.add_artist(legend)

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{save_name}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"Saved pressure-ratio plot: {out_path}")
    plt.close()


def build_plot_cases(
    df: pd.DataFrame,
    subset_dft_ranges: Optional[List[Tuple[float, float]]],
) -> List[Tuple[str, pd.DataFrame]]:
    """Build the full-data case plus any optional DFT-range subsets."""
    cases: List[Tuple[str, pd.DataFrame]] = [("all", df)]

    if not subset_dft_ranges:
        return cases

    for lower, upper in subset_dft_ranges:
        label = f"dft_{format_range_value(lower)}_to_{format_range_value(upper)}"
        cases.append((label, subset_by_dft_range(df, lower, upper)))

    return cases


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot oxygen chemical potential residuals versus pressure ratio"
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
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help=f"Temperature in Kelvin for chemical potential to pressure conversion (default: {DEFAULT_TEMPERATURE} K)",
    )
    parser.add_argument(
        "--subset-dft-range",
        dest="subset_dft_ranges",
        action="append",
        nargs=2,
        type=float,
        metavar=("LOWER", "UPPER"),
        help="Optional inclusive DFT mu range to plot in addition to the all-data case; repeatable",
    )
    args = parser.parse_args()

    if not os.path.exists(args.csv_path):
        raise FileNotFoundError(f"CSV not found: {args.csv_path}")

    print(f"Loading residuals from: {args.csv_path}")
    df = load_residual_data(args.csv_path)
    print(f"Total data points: {len(df):,}")
    print(f"Models: {sorted(df['Model'].dropna().unique())}")

    if args.subset_dft_ranges:
        print("Requested DFT subsets:")
        for lower, upper in args.subset_dft_ranges:
            print(f"  [{lower:g}, {upper:g}]")

    print("\nGenerating pressure-ratio plots...")
    plot_cases = build_plot_cases(df, args.subset_dft_ranges)

    for label, case_df in plot_cases:
        if label == "all":
            print("\n1. All data:")
        else:
            lower_upper = label.replace("dft_", "").replace("_to_", " to ")
            print(f"\nSubset dft_mu_o_ev in [{lower_upper}]:")
            print(f"  Data points: {len(case_df):,}")

        if len(case_df) == 0:
            print("  Skipping empty subset.")
            continue

        save_name = f"intersection_mu_o_pressure_ratio_{label}"
        plot_residual_vs_pressure_ratio(
            case_df,
            args.output_dir,
            save_name=save_name,
            temperature=args.temperature,
        )

    print("\nDone!")


if __name__ == "__main__":
    main()