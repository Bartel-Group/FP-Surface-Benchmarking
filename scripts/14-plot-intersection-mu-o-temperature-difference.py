#!/usr/bin/env python3
"""Plot oxygen chemical potential residuals versus absolute temperature difference.

This step-14 script reads the combined residual CSV from the intersection workflow,
fits the experimental oxygen chemical potential temperature dependence from
``pydmclab.core.energies.ChemPots`` at 1 atm, and converts |dmu_O| to |dT|.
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

from pydmclab.core.energies import ChemPots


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

PRESSURE_REF_ATM = 1.0
ALLOWED_TEMPERATURES = list(range(300, 2100, 100))
R_EV_PER_K = 8.61733e-5
DEFAULT_SUBSET_RANGES = [(-10.0, 0.0), (-10.0, 10.0)]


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


def format_range_value(value: float) -> str:
    """Format a range endpoint for stable filenames."""
    if float(value).is_integer():
        return str(int(value))
    return f"{value:g}"


def subset_by_dft_range(df: pd.DataFrame, lower: float, upper: float) -> pd.DataFrame:
    """Return rows with dft_mu_o_ev in the requested inclusive range."""
    return df[(df["dft_mu_o_ev"] >= lower) & (df["dft_mu_o_ev"] <= upper)].copy()


def load_oxygen_entropy_fit() -> Tuple[float, float]:
    """Fit mu_O(T) from experimental ChemPots data and return the linear coefficients.

    Returns:
        (slope, intercept) for mu_O(T) = slope * T + intercept at p_ref = 1 atm.
    """
    temperatures = np.array(ALLOWED_TEMPERATURES, dtype=float)
    mu_values = []

    for temperature in temperatures:
        chempots = ChemPots(temperature=int(temperature), standard="dmc").chempots
        if "O" not in chempots:
            raise KeyError("ChemPots did not return an oxygen chemical potential")
        mu_values.append(float(chempots["O"]))

    slope, intercept = np.polyfit(temperatures, np.array(mu_values, dtype=float), 1)
    return float(slope), float(intercept), temperatures, np.array(mu_values, dtype=float)


def plot_thermochemical_fit(
    output_dir: str,
    temperatures: Sequence[float],
    mu_values: Sequence[float],
    slope: float,
    intercept: float,
) -> str:
    """Plot experimental mu_O(T) points and the linear fit, save PNG, and return path.

    Returns the path to the saved PNG.
    """
    set_rc_params()
    temps = np.array(temperatures, dtype=float)
    mus = np.array(mu_values, dtype=float)

    # fitted line over a fine T grid
    t_lin = np.linspace(temps.min(), temps.max(), 300)
    fit_vals = slope * t_lin + intercept

    # R^2
    pred = slope * temps + intercept
    ss_res = np.sum((mus - pred) ** 2)
    ss_tot = np.sum((mus - np.mean(mus)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float('nan')

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(
        temps,
        mus,
        facecolor="purple",
        edgecolor="black",
        linewidth=1.0,
        s=50,
        alpha=0.9,
        label=r"Experimental $\mu_{\mathrm{O}}(T)$",
    )
    ax.plot(t_lin, fit_vals, color="tab:red", linewidth=2.5, label="Linear fit")

    ax.set_xlabel("Temperature (K)", size=20)
    ax.set_ylabel(r"$\mu_{\mathrm{O}}$ (eV)", size=20)
    ax.grid(True, alpha=0.35)

    eq_tex = rf"$\mu_{{\mathrm{{O}}}}(T) = {slope:.3e}\,T + {intercept:.3e}\ \mathrm{{(eV)}}$"
    r2_text = f"$R^2$ = {r2:.3f}"
    legend_handles = [
        plt.Line2D([], [], linestyle="none", marker="o", markersize=7, markerfacecolor="purple", markeredgecolor="black", label=r"Experimental $\mu_{\mathrm{O}}(T)$"),
        plt.Line2D([], [], color="tab:red", linewidth=2.5, label="Linear fit"),
        plt.Line2D([], [], color="none", linewidth=0, label=eq_tex),
        plt.Line2D([], [], color="none", linewidth=0, label=r2_text),
    ]
    ax.legend(handles=legend_handles, fontsize=14, frameon=True, fancybox=True, shadow=True, loc="lower left")

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "intersection_mu_o_thermochem_fit.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved thermochemical fit plot: {out_path}")
    return out_path


def effective_minus_s_oxygen(pressure_atm: float, minus_s_ref_ev_per_k: float) -> float:
    """Compute the effective partial molar -s_O(T,p) at the requested pressure."""
    pressure_term = 0.5 * R_EV_PER_K * np.log(pressure_atm / PRESSURE_REF_ATM)
    return minus_s_ref_ev_per_k + pressure_term


def mu_to_absolute_temperature_difference(
    abs_delta_mu_eV: Sequence[float],
    minus_s_eff_ev_per_k: float,
) -> np.ndarray:
    """Convert absolute oxygen chemical potential differences to absolute temperature differences."""
    denom = abs(minus_s_eff_ev_per_k)
    if denom == 0:
        raise ZeroDivisionError("Effective oxygen entropy is zero; cannot convert dmu to dT")
    return np.asarray(abs_delta_mu_eV, dtype=float) / denom


def plot_residual_vs_temperature_difference(
    df: pd.DataFrame,
    output_dir: str,
    save_name: str,
    pressure_atm: float,
    minus_s_ref_ev_per_k: float,
) -> None:
    """Create a temperature-difference plot with CDF overlays for the given residual subset."""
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
    minus_s_eff = effective_minus_s_oxygen(pressure_atm, minus_s_ref_ev_per_k)
    abs_temperature_difference = mu_to_absolute_temperature_difference(x_lin, minus_s_eff)
    # set the left axis ymax so that |ΔT| at x=0.3 is the ylim (exact equality requested)
    dt_at_03 = float(mu_to_absolute_temperature_difference([0.3], minus_s_eff)[0])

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

    temperature_line = ax.plot(
        x_lin,
        abs_temperature_difference,
        color="black",
        linestyle="--",
        linewidth=2.5,
        alpha=0.8,
        zorder=3,
        label=r"$|\Delta T| = |\Delta\mu^{\mathrm{crit}}| / |-s_{\mathrm{O}}(T,p)|$",
    )
    temperature_line[0].set_path_effects(
        [patheffects.Stroke(linewidth=3.5, foreground="black"), patheffects.Normal()]
    )

    ax.set_xlabel(r"$|\mu^{\mathrm{crit}}_{\mathrm{O,FP}} - \mu^{\mathrm{crit}}_{\mathrm{O,DFT}}|$ $(\mathrm{eV})$", size=28, labelpad=20)
    ax.set_ylabel(r"$|\Delta T|$ $(\mathrm{K})$", size=28)
    ax.set_xlim(0.0, 0.3)
    ax.set_ylim(0.0, dt_at_03)
    ax.grid(True, alpha=0.3, which="both")
    ax.set_facecolor("white")

    pct_handles, pct_labels = ax_pct.get_legend_handles_labels()
    pressure_handle = plt.Line2D([0], [0], color="none", lw=0)
    pressure_label = f"p = {pressure_atm:g} atm"
    combined_handles = pct_handles + temperature_line + [pressure_handle]
    combined_labels = list(pct_labels) + [r"$|\Delta T| = \frac{|\Delta\mu^{\mathrm{crit}}|}{|-s_{\mathrm{O}}(T,p)|}$", pressure_label]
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
    print(f"Saved temperature-difference plot: {out_path}")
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
        description="Plot oxygen chemical potential residuals versus absolute temperature difference"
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
        "--pressure",
        type=float,
        default=PRESSURE_REF_ATM,
        help=f"Oxygen partial pressure in atm used in the entropy correction (default: {PRESSURE_REF_ATM} atm)",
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

    if args.pressure <= 0:
        raise ValueError("--pressure must be positive")

    if not os.path.exists(args.csv_path):
        raise FileNotFoundError(f"CSV not found: {args.csv_path}")

    print(f"Loading residuals from: {args.csv_path}")
    df = load_residual_data(args.csv_path)
    print(f"Total data points: {len(df):,}")
    print(f"Models: {sorted(df['Model'].dropna().unique())}")

    print("\nFitting experimental oxygen entropy from ChemPots temperature grid...")
    mu_slope_ev_per_k, mu_intercept_ev, fit_temperatures, fit_mu_values = load_oxygen_entropy_fit()
    minus_s_ref = -mu_slope_ev_per_k
    minus_s_eff = effective_minus_s_oxygen(args.pressure, minus_s_ref)
    print(f"  Fit temperatures: {ALLOWED_TEMPERATURES[0]}-{ALLOWED_TEMPERATURES[-1]} K in 100 K steps")
    print(f"  mu_O(T) fit: slope = {mu_slope_ev_per_k:.6e} eV/K, intercept = {mu_intercept_ev:.6e} eV")
    print(f"  -s_O(T, 1 atm) = {minus_s_ref:.6e} eV/K")
    print(f"  -s_O(T, {args.pressure:g} atm) = {minus_s_eff:.6e} eV/K")

    # Save thermochemical data + linear-fit plot for diagnostics
    plot_thermochemical_fit(args.output_dir, fit_temperatures, fit_mu_values, mu_slope_ev_per_k, mu_intercept_ev)

    if not args.subset_dft_ranges:
        args.subset_dft_ranges = DEFAULT_SUBSET_RANGES
        print("No subsets requested; defaulting to DFT ranges:")
        for lower, upper in args.subset_dft_ranges:
            print(f"  [{lower:g}, {upper:g}]")
    else:
        print("Requested DFT subsets:")
        for lower, upper in args.subset_dft_ranges:
            print(f"  [{lower:g}, {upper:g}]")

    print("\nGenerating temperature-difference plots...")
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

        save_name = f"intersection_mu_o_temperature_difference_{label}"
        plot_residual_vs_temperature_difference(
            case_df,
            args.output_dir,
            save_name=save_name,
            pressure_atm=args.pressure,
            minus_s_ref_ev_per_k=minus_s_ref,
        )

    print("\nDone!")


if __name__ == "__main__":
    main()