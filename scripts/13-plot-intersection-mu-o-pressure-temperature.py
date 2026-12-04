#!/usr/bin/env python3
"""Plot the critical O chemical potential errors as O2 pressure ratios and temperature differences.

Reads the step-11 CSV and saves to figures/:
  - intersection_mu_o_pressure_temperature_combined.png: cumulative distribution of |delta mu_O^crit| per model on
    pairs valid for every model, with two top axes converting |delta mu_O^crit| to the O2 pressure ratio
    p_FP/p_DFT at 1000 K and to the temperature difference |delta T| at p_O2 = 10^-9 atm; triangles mark each
    model's median absolute error
  - intersection_mu_o_thermochem_fit.png: the linear fit of the experimental mu_O(T) (pydmclab ChemPots, 1 atm,
    300-2000 K) whose slope -s_O gives the temperature conversion
"""

import argparse
import os

import matplotlib as mpl
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import AutoMinorLocator
from matplotlib.transforms import ScaledTranslation

from pydmclab.core.energies import ChemPots

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
REPO_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_CSV_PATH = os.path.join(REPO_DIR, "data", "11_csvs", "intersection_mu_o_residuals.csv")
DEFAULT_OUTPUT_DIR = os.path.join(REPO_DIR, "figures")

MODEL_ORDER = ["mace-mp0", "mace-mpa", "mace-omat"]
MODEL_DISPLAY_NAMES = {
    "mace-mp0": "MACE-MP-0",
    "mace-mpa": "MACE-MPA-0",
    "mace-omat": "MACE-OMat-0",
}

PRESSURE_REF_ATM = 1.0
TEMPERATURE = 1000.0           # K, for the pressure-ratio axis
DEFAULT_PRESSURE_ATM = 1e-9    # O2 partial pressure for the temperature-difference axis
DELTA_MU_MAX_EV = 1.0
FIT_TEMPERATURES = list(range(300, 2100, 100))
R_EV_PER_K = 8.61733e-5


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
        "figure.figsize": [16, 8],
    }
    for key, value in params.items():
        mpl.rcParams[key] = value
    return params


def model_colors(model_order):
    # plasma trimmed to 0.12-0.88: truer purple, yellow visible on white
    plasma = mpl.colormaps["plasma"]
    return {
        model: plasma(0.12 + 0.76 * i / max(1, len(model_order) - 1)) for i, model in enumerate(model_order)
    }


def load_residual_data(csv_path: str) -> pd.DataFrame:
    """Load the residual CSV and normalize the columns needed for plotting."""
    df = pd.read_csv(csv_path)

    required_columns = {"model", "composition", "mpid", "pair_id", "residual_mu_o_ev"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {sorted(missing_columns)}")

    df = df[df["model"].isin(MODEL_ORDER)].copy()
    df = df.rename(columns={"model": "Model", "residual_mu_o_ev": "Residual"})
    df["Model"] = pd.Categorical(df["Model"], categories=MODEL_ORDER, ordered=True)
    df["AbsResidual"] = df["Residual"].abs()
    return df


def filter_to_common_valid_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only pairs with valid residuals for every model."""
    pair_columns = ["composition", "mpid", "pair_id"]
    model_keys = {
        model: set(df[df["Model"] == model][pair_columns].itertuples(index=False, name=None))
        for model in MODEL_ORDER
    }
    common_keys = set.intersection(*(model_keys[model] for model in MODEL_ORDER))
    pair_keys = pd.Series(list(zip(df["composition"], df["mpid"], df["pair_id"])), index=df.index)
    common_df = df[pair_keys.isin(common_keys)].copy()
    counts = common_df.groupby("Model", observed=False).size().reindex(MODEL_ORDER, fill_value=0)
    if counts.nunique() != 1 or counts.iloc[0] != len(common_keys):
        raise ValueError(f"Common-pair filtering produced inconsistent counts: {counts.to_dict()}")
    print(f"Common valid pairs across all models: {len(common_keys):,}")
    return common_df


def load_oxygen_entropy_fit():
    """Fit mu_O(T) from experimental ChemPots data; return slope, intercept and the fitted points."""
    temperatures = np.array(FIT_TEMPERATURES, dtype=float)
    mu_values = []
    for temperature in temperatures:
        chempots = ChemPots(temperature=int(temperature), standard="dmc").chempots
        mu_values.append(float(chempots["O"]))
    mu_values = np.array(mu_values, dtype=float)
    slope, intercept = np.polyfit(temperatures, mu_values, 1)
    return float(slope), float(intercept), temperatures, mu_values


def plot_thermochemical_fit(output_dir, temperatures, mu_values, slope, intercept) -> None:
    """Plot experimental mu_O(T) points and the linear fit."""
    set_rc_params()
    temps = np.array(temperatures, dtype=float)
    mus = np.array(mu_values, dtype=float)

    t_lin = np.linspace(temps.min(), temps.max(), 300)
    fit_vals = slope * t_lin + intercept

    pred = slope * temps + intercept
    r2 = 1.0 - np.sum((mus - pred) ** 2) / np.sum((mus - np.mean(mus)) ** 2)

    point_color = plt.cm.plasma(0.12)  # model purple of the other figures
    fig, ax = plt.subplots(figsize=(10, 7.5))
    ax.scatter(
        temps,
        mus,
        facecolor=point_color,
        edgecolor="black",
        linewidth=1.5,
        s=150,
        zorder=3,
        label=r"Experimental $\mu_{\mathrm{O}}(T)$",
    )
    ax.plot(t_lin, fit_vals, color="red", linewidth=3.5, zorder=2, label="Linear fit")

    ax.set_xlabel("Temperature (K)", size=28)
    ax.set_ylabel(r"$\mu_{\mathrm{O}}$ (eV)", size=28)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.set_axisbelow(True)
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(top=0.5)                   # headroom so the legend clears the fit line

    exponent = int(np.floor(np.log10(abs(slope))))
    eq_tex = (
        rf"$\mu_{{\mathrm{{O}}}}(T) = {slope / 10**exponent:.3f}\times10^{{{exponent}}}\,T"
        rf" + {intercept:.3f}$ eV"
    )
    legend_handles = [
        plt.Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=12,
            markerfacecolor=point_color,
            markeredgecolor="black",
            label=r"Experimental $\mu_{\mathrm{O}}(T)$",
        ),
        plt.Line2D([], [], color="red", linewidth=3.5, label="Linear fit"),
        plt.Line2D([], [], color="none", linewidth=0, label=eq_tex),
        plt.Line2D([], [], color="none", linewidth=0, label=f"$R^2$ = {r2:.3f}"),
    ]
    ax.legend(
        handles=legend_handles,
        handlelength=1.5,
        frameon=True,
        fancybox=True,
        shadow=True,
        loc="upper right",                 # empty corner above the descending fit line
    )

    out_path = os.path.join(output_dir, "intersection_mu_o_thermochem_fit.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved thermochemical fit plot: {out_path}")


def effective_minus_s_oxygen(pressure_atm: float, minus_s_ref_ev_per_k: float) -> float:
    """Compute the effective partial molar -s_O(T,p) at the requested pressure."""
    pressure_term = 0.5 * R_EV_PER_K * np.log(pressure_atm / PRESSURE_REF_ATM)
    return minus_s_ref_ev_per_k + pressure_term


def mu_to_absolute_temperature_difference(abs_delta_mu_eV, minus_s_eff_ev_per_k: float) -> np.ndarray:
    """Convert absolute oxygen chemical potential differences to absolute temperature differences."""
    if minus_s_eff_ev_per_k == 0:
        raise ZeroDivisionError("Effective oxygen entropy is zero; cannot convert dmu to dT")
    return np.asarray(abs_delta_mu_eV, dtype=float) / abs(minus_s_eff_ev_per_k)


def plot_pressure_ratio_on_axes(ax, df: pd.DataFrame, temperature: float):
    """Draw the cumulative |delta mu_O^crit| curves and the pressure-ratio axis on ax; return the model lines."""
    model_order = [model for model in MODEL_ORDER if model in df["Model"].unique()]
    colors = model_colors(model_order)
    x_lin = np.linspace(0.0, DELTA_MU_MAX_EV, 2000)

    model_lines = []
    for model in model_order:
        sorted_abs_residuals = np.sort(df[df["Model"] == model]["AbsResidual"].values)
        probabilities = np.searchsorted(sorted_abs_residuals, x_lin, side="right") / len(sorted_abs_residuals)
        line = ax.plot(
            x_lin,
            probabilities,
            color=colors[model],
            linewidth=3.5,
            linestyle="-",
            zorder=4,
            label=MODEL_DISPLAY_NAMES[model],
        )[0]
        line.set_path_effects([patheffects.Stroke(linewidth=4.1, foreground="black"), patheffects.Normal()])
        model_lines.append(line)
    ax.set_xlabel(
        r"$|\Delta\mu_{\mathrm{O}}^{\mathrm{crit}}| = |\mu^{\mathrm{crit}}_{\mathrm{O,FP}} - "
        r"\mu^{\mathrm{crit}}_{\mathrm{O,DFT}}|$ $(\mathrm{eV})$",
        fontsize=24,
        labelpad=14,
    )
    ax.set_ylabel("Cumulative Probability", fontsize=24)
    ax.set_xlim(0.0, DELTA_MU_MAX_EV)
    ax.set_ylim(0.0, 1.0)
    pressure_axis = ax.secondary_xaxis(
        1.35,
        functions=(
            lambda delta_mu: np.exp(2.0 * delta_mu / (R_EV_PER_K * temperature)),
            lambda ratio: (R_EV_PER_K * temperature / 2.0) * np.log(np.maximum(ratio, np.finfo(float).tiny)),
        ),
    )
    pressure_axis.set_xlabel(
        rf"$p_{{\mathrm{{FP}}}}/p_{{\mathrm{{DFT}}}}$ at $T = {temperature:g}$ K",
        fontsize=24,
        labelpad=14,
    )
    max_pressure_ratio = float(np.exp(2.0 * DELTA_MU_MAX_EV / (R_EV_PER_K * temperature)))
    pressure_powers = np.arange(0, int(np.floor(np.log10(max_pressure_ratio))) + 1)
    pressure_axis.set_xticks(10.0**pressure_powers)
    pressure_axis.set_xticklabels([rf"$10^{{{power}}}$" for power in pressure_powers])
    pressure_minor_powers = np.arange(0, int(np.floor(np.log10(max_pressure_ratio))))
    pressure_minor_ticks = np.concatenate(
        [multiplier * 10.0**pressure_minor_powers for multiplier in range(2, 10)]
    )
    pressure_axis.set_xticks(pressure_minor_ticks[pressure_minor_ticks < max_pressure_ratio], minor=True)
    pressure_axis.tick_params(axis="x", labelsize=22)
    ax.set_axisbelow(True)
    ax.grid(True, alpha=0.3, axis="y")
    ax.xaxis.grid(False)
    ax.set_facecolor("white")
    ax.tick_params(axis="both", labelsize=22)
    ax.xaxis.set_major_locator(plt.MultipleLocator(0.2))
    ax.xaxis.set_minor_locator(plt.MultipleLocator(0.05))
    ax.set_yticks(np.linspace(0.0, 1.0, 6))
    ax.set_yticklabels([f"{value:.1f}" for value in np.linspace(0.0, 1.0, 6)])
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    return model_lines


def plot_combined_conditions_figure(df, output_dir, pressure_atm, minus_s_ref_ev_per_k) -> None:
    """Create one cumulative-probability figure with two top conversion axes."""
    set_rc_params()
    fig, ax = plt.subplots(figsize=(10, 9))
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.14, top=0.55)
    ax.spines["top"].set_visible(False)

    model_lines = plot_pressure_ratio_on_axes(ax, df, temperature=TEMPERATURE)
    minus_s_eff = effective_minus_s_oxygen(pressure_atm, minus_s_ref_ev_per_k)
    temperature_axis = ax.secondary_xaxis(
        1.03,
        functions=(
            lambda delta_mu: mu_to_absolute_temperature_difference(delta_mu, minus_s_eff),
            lambda delta_temperature: delta_temperature * abs(minus_s_eff),
        ),
    )
    dt_at_max = float(mu_to_absolute_temperature_difference([DELTA_MU_MAX_EV], minus_s_eff)[0])
    pressure_exponent = int(round(np.log10(pressure_atm)))
    temperature_axis.set_xlabel(
        rf"$|\Delta T|$ at $p_{{\mathrm{{O}}_2}} = 10^{{{pressure_exponent}}}$ atm",
        fontsize=24,
        labelpad=16,
    )
    temperature_axis.set_xticks(np.arange(0.0, dt_at_max, 100.0))
    temperature_minor_ticks = np.arange(20.0, dt_at_max, 20.0)
    temperature_axis.set_xticks(temperature_minor_ticks[temperature_minor_ticks % 100 != 0], minor=True)
    temperature_axis.tick_params(axis="x", labelsize=22, pad=8)

    model_order = [model for model in MODEL_ORDER if model in df["Model"].unique()]
    colors = model_colors(model_order)
    medae_size = 12
    # triangle tip on the axis line: anchor at the axis (axes fraction) and shift up by half the marker height
    tip_on_axis = ax.get_xaxis_transform() + ScaledTranslation(0, medae_size / 2 / 72, fig.dpi_scale_trans)
    for model in model_order:
        median_abs_error = float(np.median(df[df["Model"] == model]["AbsResidual"]))
        print(f"  {model}: MedAE {median_abs_error:.4f} eV")
        for axis_position in (1.35, 1.03):   # pressure-ratio and temperature-difference axes
            ax.plot(
                [median_abs_error],
                [axis_position],
                marker="v",
                markersize=medae_size,
                linestyle="None",
                color=colors[model],
                markeredgecolor="black",
                markeredgewidth=1.2,
                transform=tip_on_axis,
                clip_on=False,
                zorder=10,
            )

    medae_handle = plt.Line2D(
        [],
        [],
        marker="v",
        linestyle="None",
        color="black",
        markeredgecolor="black",
        markersize=medae_size,
        label="MedAE",
    )
    ax.legend(
        handles=model_lines + [medae_handle],
        labels=[MODEL_DISPLAY_NAMES[model] for model in model_order] + ["MedAE"],
        loc="lower right",
        frameon=True,
        fancybox=True,
        shadow=True,
        fontsize=17,
        handlelength=2.0,
    )

    out_path = os.path.join(output_dir, "intersection_mu_o_pressure_temperature_combined.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"Saved combined condition-panel plot: {out_path}")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv-path", default=DEFAULT_CSV_PATH, help="step-11 intersection mu_O residuals CSV")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Directory to save plots")
    parser.add_argument(
        "--pressure",
        type=float,
        default=DEFAULT_PRESSURE_ATM,
        help=f"O2 partial pressure (atm) of the temperature-difference axis (default: {DEFAULT_PRESSURE_ATM:g})",
    )
    args = parser.parse_args()

    if args.pressure <= 0:
        raise ValueError("--pressure must be positive")
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading residuals from: {args.csv_path}")
    df = filter_to_common_valid_pairs(load_residual_data(args.csv_path))

    print("\nFitting experimental oxygen entropy from ChemPots temperature grid...")
    mu_slope_ev_per_k, mu_intercept_ev, fit_temperatures, fit_mu_values = load_oxygen_entropy_fit()
    minus_s_ref = mu_slope_ev_per_k                     # -s_O = d(mu_O)/dT
    minus_s_eff = effective_minus_s_oxygen(args.pressure, minus_s_ref)
    print(f"  Fit temperatures: {FIT_TEMPERATURES[0]}-{FIT_TEMPERATURES[-1]} K in 100 K steps")
    print(f"  mu_O(T) fit: slope = {mu_slope_ev_per_k:.6e} eV/K, intercept = {mu_intercept_ev:.6e} eV")
    print(f"  -s_O(T, 1 atm) = {minus_s_ref:.6e} eV/K")
    print(f"  -s_O(T, {args.pressure:g} atm) = {minus_s_eff:.6e} eV/K")

    plot_thermochemical_fit(args.output_dir, fit_temperatures, fit_mu_values, mu_slope_ev_per_k, mu_intercept_ev)
    plot_combined_conditions_figure(df, args.output_dir, pressure_atm=args.pressure, minus_s_ref_ev_per_k=minus_s_ref)


if __name__ == "__main__":
    main()
