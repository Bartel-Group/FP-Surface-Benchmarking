#!/usr/bin/env python3
"""
Step 2: plot the RuO2(110) surface phase diagram (main-text figure 1).

  (a) DFT surface energies gamma(mu_O) of RuO2(110)-O^cus (O-rich), -O^bridge (stoichiometric) and -Ru (O-poor),
      with the excess surface O density Gamma_O, the cleavage energy gamma(mu_O = 0) of O^cus and the crossing
      mu_O^crit of O^cus and O^bridge marked; top axis: p_O2 at T = 600 K giving mu_O
  (b) illustration of how a cleavage-energy error shifts mu_O^crit: lower envelope of the O^cus and O^bridge lines
      for DFT (solid) and for illustrative "FP" lines (dashed; step 1, drawn shifted by -0.1 eV in mu_O and with
      O^bridge raised by 5 meV/A^2 so the two crossings are clearly apart)

gamma is computed with pydmclab SlabTools at T = 600 K on a p_O2 grid of 10^-25 to 10^20 atm, and plotted against
mu_O at the same T and p_O2. The bulk reference is RuO2 scaled to the slab's Ru count, so Delta N_O is the slab's
excess of O over RuO2. Inputs: inputs/dft_results.json.gz, data/1_illustrative_fp_results.json.
Saves figures/RuO2-surface-energies-dft-mace-stability-lines.png.
"""

import argparse
import gzip
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from pymatgen.core.structure import Structure

from pydmclab.core.energies import ChemPots
from pydmclab.core.struc import SlabTools

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
ANALYSIS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DFT_JSON = os.path.join(ANALYSIS_DIR, "inputs", "dft_results.json.gz")
FP_JSON = os.path.join(ANALYSIS_DIR, "data", "1_illustrative_fp_results.json")
DEFAULT_OUTPUT_DIR = os.path.join(ANALYSIS_DIR, "..", "..", "figures")
OUTPUT_NAME = "RuO2-surface-energies-dft-mace-stability-lines.png"

TEMPERATURE = 600              # K, for both gamma and the mu_O axis
PARTIAL_PRESSURES = np.logspace(-25, 20, 46)   # atm
FORMULA = "O2Ru1"
MILLER_INDEX = "110"
TERMINATIONS = {
    "0": (r"$RuO_2(110)$-$O^{\mathrm{cus}}$", "#4B2991"),
    "1": (r"$RuO_2(110)$-$O^{\mathrm{bridge}}$", "#DF488D"),
    "2": (r"$RuO_2(110)$-Ru", "#F98477"),
}
FP_MU_SHIFT = -0.1             # eV, shift of the illustrative FP envelope in panel (b)
FP_BRIDGE_OFFSET = 5           # meV/A^2 added to the illustrative FP O^bridge line in panel (b)


def set_rc_params():
    params = {
        "axes.linewidth": 2,
        "axes.unicode_minus": False,
        "figure.dpi": 300,
        "font.size": 22,
        "font.family": "arial",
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
    }
    mpl.rcParams.update(params)


def read_json(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def chemical_potential_grid(temperature):
    """mu_O (eV) at each partial pressure of PARTIAL_PRESSURES and the given temperature."""
    return np.array(
        [ChemPots(temperature=temperature, partial_pressures={"O": p}).chempots["O"] for p in PARTIAL_PRESSURES]
    )


def surface_energy_curves(results, temperature):
    """gamma (meV/A^2) of each termination on the PARTIAL_PRESSURES grid at the given temperature."""
    entries = results[FORMULA][MILLER_INDEX]
    bulk = entries["reference-bulk"]
    bulk_amounts = Structure.from_dict(bulk["structure"]).composition.get_el_amt_dict()
    curves = {}
    for termination in TERMINATIONS:
        slab = Structure.from_dict(entries[termination]["structure"])
        n_bulk = slab.composition["Ru"] / bulk_amounts["Ru"]          # bulk cells with the slab's Ru count
        st = SlabTools(
            slab_structure=slab,
            slab_e_per_at=entries[termination]["E_per_at"],
            unreduced_bulk_composition={el: amt * n_bulk for el, amt in bulk_amounts.items()},
            bulk_e_per_at=bulk["E_per_at"],
        )
        curves[termination] = 1000 * np.array(
            [st.surface_energy(temperature=temperature, partial_pressures={"O": p}) for p in PARTIAL_PRESSURES]
        )
    return curves


def add_pressure_axis(ax, chemical_potentials, temperature):
    pressure_axis = ax.secondary_xaxis("top")
    tick_indices = np.arange(0, len(PARTIAL_PRESSURES), 5)       # a tick every 5 decades, labelled every 10
    exponents = [int(np.log10(PARTIAL_PRESSURES[index])) for index in tick_indices]
    pressure_axis.set_xticks(chemical_potentials[tick_indices])
    pressure_axis.set_xticklabels([f"$10^{{{e}}}$" if e % 10 == 0 else "" for e in exponents], fontsize=28)
    pressure_axis.xaxis.set_minor_locator(plt.FixedLocator(chemical_potentials))
    pressure_axis.set_xlabel(rf"$p_{{O_2}}$ at $T={temperature}$ K (atm)", labelpad=22, fontsize=28)


def plot_curves(ax, chemical_potentials, curves):
    for termination, (label, color) in TERMINATIONS.items():
        ax.plot(chemical_potentials, curves[termination], color=color, linestyle="-", linewidth=2.5, label=label)


def plot_method_envelope(ax, chemical_potentials, curves, linestyle, x_shift=0, bridge_offset=0):
    """Lower envelope of the O^cus and O^bridge lines, with the crossing point inserted so the kink is sharp."""
    curve_values = np.vstack([curves["0"], curves["1"] + bridge_offset])
    envelope = np.min(curve_values, axis=0)
    plot_x, plot_y = chemical_potentials, envelope
    difference = curve_values[0] - curve_values[1]
    crossing_indices = np.where(difference[:-1] * difference[1:] <= 0)[0]
    if len(crossing_indices):
        index = crossing_indices[0]
        crossing_mu = chemical_potentials[index] - difference[index] * (
            (chemical_potentials[index + 1] - chemical_potentials[index]) / (difference[index + 1] - difference[index])
        )
        crossing_energy = np.interp(crossing_mu, chemical_potentials[index : index + 2], curve_values[0, index : index + 2])
        plot_x = np.insert(chemical_potentials, index + 1, crossing_mu)
        plot_y = np.insert(envelope, index + 1, crossing_energy)
    ax.plot(plot_x + x_shift, plot_y, color="black", linestyle=linestyle, linewidth=2.5)


def get_curve_intersection(chemical_potentials, first_curve, second_curve):
    difference = first_curve - second_curve
    crossing_indices = np.where(difference[:-1] * difference[1:] <= 0)[0]
    if len(crossing_indices) == 0:
        raise ValueError("The requested curves do not intersect")
    index = crossing_indices[0]
    x_values = chemical_potentials[index : index + 2]
    y_values = difference[index : index + 2]
    critical_chemical_potential = x_values[0] - y_values[0] * ((x_values[1] - x_values[0]) / (y_values[1] - y_values[0]))
    critical_energy = np.interp(critical_chemical_potential, x_values, first_curve[index : index + 2])
    return critical_chemical_potential, critical_energy


def add_critical_intersection(ax, chemical_potentials, curves):
    critical_mu, critical_energy = get_curve_intersection(chemical_potentials, curves["0"], curves["1"])
    print(f"DFT mu_O^crit (O^cus / O^bridge) = {critical_mu:.3f} eV, gamma = {critical_energy:.1f} meV/A^2")
    ax.scatter(critical_mu, critical_energy, color="black", s=50, zorder=6)
    ax.annotate(
        r"$\mu_O^{\mathrm{crit}}$",
        xy=(critical_mu, critical_energy),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=26,
    )


def add_slope_triangle(ax, x0, y0):
    """Right triangle marking the slope Gamma_O, with its right-angle corner at (x0, y0)."""
    ax.plot([x0, x0 + 0.25, x0, x0], [y0 + 10, y0, y0, y0 + 10], color="black", linewidth=1.5, zorder=6)
    ax.text(x0 - 0.05, y0 + 5, r"$\Gamma_O$", ha="right", va="center", fontsize=26)


def add_cleavage_intercept(ax, chemical_potentials, curves, text_y):
    cleavage_energy = np.interp(0, chemical_potentials, curves["0"])
    ax.scatter(0, cleavage_energy, color="black", s=35, zorder=6)
    ax.annotate(
        r"$\gamma_{\mathrm{cleavage}}$",
        xy=(0, cleavage_energy),
        xytext=(0, text_y),
        textcoords="data",
        ha="center",
        va="center",
        fontsize=26,
    )


def add_critical_distance(ax, chemical_potentials, dft_curves, fp_curves, label_positions):
    """Mark the DFT and illustrative FP crossings in panel (b) and the distance Delta mu_O^crit between them."""
    dft_mu, dft_energy = get_curve_intersection(chemical_potentials, dft_curves["0"], dft_curves["1"])
    fp_mu, fp_energy = get_curve_intersection(chemical_potentials, fp_curves["0"], fp_curves["1"] + FP_BRIDGE_OFFSET)
    fp_mu += FP_MU_SHIFT
    bracket_y = 90
    cap_height = 2
    left_mu, right_mu = sorted((dft_mu, fp_mu))
    left_energy = fp_energy if fp_mu < dft_mu else dft_energy
    right_energy = dft_energy if dft_mu > fp_mu else fp_energy
    ax.scatter([dft_mu, fp_mu], [dft_energy, fp_energy], color="black", s=50, zorder=6)
    ax.annotate(
        r"$\mu_{O,\mathrm{DFT}}^{\mathrm{crit}}$",
        xy=(dft_mu, dft_energy),
        xytext=label_positions["dft"],
        textcoords="data",
        ha="left",
        va="center",
        fontsize=26,
    )
    ax.annotate(
        r"$\mu_{O,\mathrm{FP}}^{\mathrm{crit}}$",
        xy=(fp_mu, fp_energy),
        xytext=label_positions["fp"],
        textcoords="data",
        ha="right",
        va="center",
        fontsize=26,
    )
    ax.plot([left_mu, right_mu], [bracket_y, bracket_y], color="black", linewidth=2.2, zorder=6)
    ax.vlines([left_mu, right_mu], bracket_y - cap_height, bracket_y + cap_height, color="black", linewidth=2.2, zorder=6)
    ax.plot([left_mu, left_mu], [left_energy, bracket_y], color="black", linestyle=":", linewidth=1.8, zorder=5)
    ax.plot([right_mu, right_mu], [right_energy, bracket_y], color="black", linestyle=":", linewidth=1.8, zorder=5)
    ax.text((dft_mu + fp_mu) / 2, bracket_y + 3, r"$\Delta\mu_O^{\mathrm{crit}}$", ha="center", va="bottom", fontsize=26)


def plot_figure(dft_curves, fp_curves, chemical_potentials, temperature, layout, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(17, 6), sharey=False, gridspec_kw={"wspace": 0.35})

    plot_curves(axes[0], chemical_potentials, dft_curves)
    add_critical_intersection(axes[0], chemical_potentials, dft_curves)
    add_slope_triangle(axes[0], *layout["slope_triangle"])
    add_cleavage_intercept(axes[0], chemical_potentials, dft_curves, layout["cleavage_text_y"])
    plot_method_envelope(axes[1], chemical_potentials, dft_curves, "-")
    plot_method_envelope(axes[1], chemical_potentials, fp_curves, "--", x_shift=FP_MU_SHIFT, bridge_offset=FP_BRIDGE_OFFSET)
    add_critical_distance(axes[1], chemical_potentials, dft_curves, fp_curves, layout["crit_labels"])
    for axis, panel_label, label_x in zip(axes, ("(a)", "(b)"), (-0.12, -0.08)):
        axis.set_xlim(-2, 0.5)
        axis.set_xticks(np.arange(-2, 0.51, 0.5))
        axis.set_ylim(*((0, 250) if axis is axes[0] else (0, 125)))
        axis.minorticks_on()
        axis.tick_params(axis="x", which="minor", bottom=True)
        axis.tick_params(axis="y", which="minor", left=True)
        axis.set_xlabel(r"$\mu_O$ (eV)", fontsize=28)
        axis.set_ylabel(r"$\gamma\;\left(\frac{\mathrm{meV}}{\mathrm{Å}^2}\right)$", fontsize=28)
        axis.text(label_x, 1.06, panel_label, transform=axis.transAxes, va="bottom", ha="right", fontsize=28,
                  fontweight="bold", clip_on=False)

    add_pressure_axis(axes[0], chemical_potentials, temperature)

    termination_handles = [
        Line2D([0], [0], color=color, linewidth=2.5, label=label) for label, color in TERMINATIONS.values()
    ]
    method_handles = [
        Line2D([0], [0], color="black", linewidth=2.5, linestyle="-", label="DFT"),
        Line2D([0], [0], color="black", linewidth=2.5, linestyle="--", label="FP"),
    ]
    legend_style = {"frameon": True, "fancybox": True, "facecolor": "white", "edgecolor": "black",
                    "framealpha": 1, "shadow": True}
    axes[0].legend(handles=termination_handles, loc="upper left", **legend_style)
    axes[1].legend(handles=method_handles, loc="upper right", **legend_style)

    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved {output_path}")


# Positions (data coordinates) of the annotations, placed for the 600 K lines
LAYOUT = {
    "slope_triangle": (-0.55, 54),      # right-angle corner of the Gamma_O triangle, just below the O^cus line
    "cleavage_text_y": 66,              # height of the gamma_cleavage label above mu_O = 0
    "crit_labels": {"dft": (-0.62, 92), "fp": (-0.9, 47.5)},
}


def main():
    parser = argparse.ArgumentParser(description="Plot the RuO2(110) surface phase diagram")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    set_rc_params()
    chemical_potentials = chemical_potential_grid(TEMPERATURE)
    dft_curves = surface_energy_curves(read_json(DFT_JSON), TEMPERATURE)
    fp_curves = surface_energy_curves(read_json(FP_JSON), TEMPERATURE)
    plot_figure(dft_curves, fp_curves, chemical_potentials, TEMPERATURE, LAYOUT,
                os.path.join(args.output_dir, OUTPUT_NAME))


if __name__ == "__main__":
    main()
