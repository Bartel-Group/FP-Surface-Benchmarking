#!/usr/bin/env python3
"""
Step 3: MACE-OMat-0 surface energies and termination rankings of the perovskite reconstructions, static and relaxed.

For each compound the four reconstructions are ranked by surface energy (1 = lowest) and compared with the DFT ranking
of Mochizuki et al., Chem. Mater. 35, 2047 (2023) (DFT_RANK below). The slabs are stoichiometric, so the surface
energy does not depend on mu_O.

Output: data/3_surface_energies.json, {"static" | "relaxed": {formula: {ordering: {e_surf (eV/A^2), rank_pred,
rank_dft}}}}.
"""

import argparse
import json
import os

from pymatgen.core.structure import Structure
from pydmclab.core.struc import SlabTools

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
DATA_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "data"))
INPUTS = {
    "static": os.path.join(DATA_DIR, "1_static_energies.json"),
    "relaxed": os.path.join(DATA_DIR, "2_relaxed_energies.json"),
}
DEFAULT_OUTPUT = os.path.join(DATA_DIR, "3_surface_energies.json")

# DFT surface-energy rank (1 = lowest) of each reconstruction, from Mochizuki et al. (2023)
DFT_RANK = {
    "CaTiO3": {"CE": 4, "Check": 3, "Stripe": 1, "Zigzag": 2},
    "KTaO3": {"CE": 1, "Check": 3, "Stripe": 2, "Zigzag": 4},
    "KNbO3": {"CE": 1, "Check": 3, "Stripe": 2, "Zigzag": 4},
    "YAlO3": {"CE": 3, "Check": 4, "Stripe": 2, "Zigzag": 1},
    "BaZrO3": {"CE": 4, "Check": 3, "Stripe": 1, "Zigzag": 2},
    "LaGaO3": {"CE": 4, "Check": 3, "Stripe": 2, "Zigzag": 1},
    "BaTiO3": {"CE": 3, "Check": 4, "Stripe": 2, "Zigzag": 1},
    "NaTaO3": {"CE": 2, "Check": 1, "Stripe": 3, "Zigzag": 4},
    "SrTiO3": {"CE": 3, "Check": 4, "Stripe": 1, "Zigzag": 2},
}


def surface_energies(results):
    """Surface energy, predicted rank and DFT rank of every slab."""
    data = {}
    for formula, entry in results.items():
        bulk = Structure.from_dict(entry["bulk"]["structure"])
        data[formula] = {}
        for ordering, slab in entry["slabs"].items():
            st = SlabTools(
                slab_structure=Structure.from_dict(slab["structure"]),
                slab_e_per_at=slab["e_per_at"],
                reduced_bulk_composition=bulk.composition.reduced_formula,
                bulk_e_per_at=entry["bulk"]["e_per_at"],
            )
            data[formula][ordering] = {"e_surf": st.surface_energy(variable_element="O", standard="omat")}
        ranked = sorted(data[formula], key=lambda ordering: data[formula][ordering]["e_surf"])
        for rank, ordering in enumerate(ranked, start=1):
            data[formula][ordering]["rank_pred"] = rank
            data[formula][ordering]["rank_dft"] = DFT_RANK[formula][ordering]
    return data


def main():
    parser = argparse.ArgumentParser(description="Surface energies and rankings of the reconstructions")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    output = {}
    for name, path in INPUTS.items():
        with open(path, encoding="utf-8") as handle:
            output[name] = surface_energies(json.load(handle))
        n_correct = sum(s["rank_pred"] == s["rank_dft"] for e in output[name].values() for s in e.values())
        n_ground = sum(
            min(e, key=lambda o: e[o]["e_surf"]) == min(e, key=lambda o: e[o]["rank_dft"]) for e in output[name].values()
        )
        n_slabs = sum(len(e) for e in output[name].values())
        print(f"{name}: {n_correct} of {n_slabs} slabs ranked as in DFT; "
              f"DFT ground state found for {n_ground} of {len(output[name])} compounds")

    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=1)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
