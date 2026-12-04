#!/usr/bin/env python3
"""
Step 1: MACE-OMat-0 single-point energies of the DFT-relaxed perovskite (001) reconstructions and their bulks.

Slabs: inputs/mochizuki2023-slabs/<mp-id>_<formula>_<ordering>.cif (Mochizuki et al., Chem. Mater. 35, 2047 (2023)),
four orderings (CE, Check, Stripe, Zigzag) for each of nine perovskites. Bulks: the Materials Project structure of the
mp-id in each file name (inputs/mp_bulk_structures.json.gz).

Output: data/1_static_energies.json, {formula: {"bulk": {mpid, structure, e_per_at},
"slabs": {ordering: {structure, e_per_at}}}} with energies in eV/atom.
"""

import argparse
import gzip
import json
import os

from pymatgen.core.structure import Structure
from pydmclab.mlp.mace.dynamics import MACERelaxer

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
ANALYSIS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
SLAB_DIR = os.path.join(ANALYSIS_DIR, "inputs", "mochizuki2023-slabs")
BULK_JSON = os.path.join(ANALYSIS_DIR, "inputs", "mp_bulk_structures.json.gz")
DEFAULT_OUTPUT = os.path.join(ANALYSIS_DIR, "data", "1_static_energies.json")
MODEL = "mediumomat0"          # MACE-OMat-0 (medium)


def slab_files():
    """(mpid, formula, ordering, path) of every slab CIF."""
    files = []
    for name in sorted(os.listdir(SLAB_DIR)):
        if not name.endswith(".cif"):
            continue
        mpid, formula, ordering = name[: -len(".cif")].split("_")
        files.append((mpid, formula, ordering, os.path.join(SLAB_DIR, name)))
    if not files:
        raise FileNotFoundError(f"No slab CIFs in {SLAB_DIR}")
    return files


def energy_per_atom(relaxer, structure):
    return float(relaxer.predict_structure(structure)["energy"]) / len(structure)


def main():
    parser = argparse.ArgumentParser(description="MACE-OMat-0 single points on the DFT-relaxed reconstructions")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    with gzip.open(BULK_JSON, "rt", encoding="utf-8") as handle:
        bulks = json.load(handle)
    relaxer = MACERelaxer(models=MODEL, device="cpu")

    results = {}
    for mpid, formula, ordering, path in slab_files():
        if bulks[mpid]["formula_pretty"] != formula:
            raise ValueError(f"{path}: {mpid} is {bulks[mpid]['formula_pretty']} in the Materials Project query")
        if formula not in results:
            bulk = Structure.from_dict(bulks[mpid]["structure"])
            results[formula] = {
                "bulk": {"mpid": mpid, "structure": bulk.as_dict(), "e_per_at": energy_per_atom(relaxer, bulk)},
                "slabs": {},
            }
        slab = Structure.from_file(path)
        results[formula]["slabs"][ordering] = {"structure": slab.as_dict(), "e_per_at": energy_per_atom(relaxer, slab)}
        print(f"{formula} {ordering}: {results[formula]['slabs'][ordering]['e_per_at']:.6f} eV/atom", flush=True)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(results, handle)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
