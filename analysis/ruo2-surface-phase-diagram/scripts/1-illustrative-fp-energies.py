#!/usr/bin/env python3
"""
Step 1: energies of the illustrative "FP" surface-energy lines in panel (b) of the RuO2(110) figure.

Panel (b) only illustrates how an error in the relative cleavage energy shifts the critical O chemical potential; its
"FP" lines are not a benchmark result. They are built from MACE-MPA-0 single points on the DFT structures
(inputs/dft_results.json.gz), each shifted by a fixed energy per atom (OFFSETS) chosen so that the lines sit near the
DFT lines with a visibly different crossing.

Output: data/1_illustrative_fp_results.json, in the format of inputs/dft_results.json.gz (structure, E_per_at).
"""

import argparse
import gzip
import json
import os

from pymatgen.core.structure import Structure
from pydmclab.mlp.mace.dynamics import MACERelaxer

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
ANALYSIS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DFT_JSON = os.path.join(ANALYSIS_DIR, "inputs", "dft_results.json.gz")
DEFAULT_OUTPUT = os.path.join(ANALYSIS_DIR, "data", "1_illustrative_fp_results.json")
MODEL = "mediummpa0"           # MACE-MPA-0 (medium)
# eV/atom added to the MACE-MPA-0 energy of each structure (illustration only)
OFFSETS = {"reference-bulk": 0.5, "0": 0.4845, "1": 0.494, "2": 0.505}


def main():
    parser = argparse.ArgumentParser(description="MACE-MPA-0 energies (plus offsets) for the illustrative FP lines")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    with gzip.open(DFT_JSON, "rt", encoding="utf-8") as handle:
        dft = json.load(handle)
    relaxer = MACERelaxer(models=MODEL, device="cpu")

    results = {}
    for formula, facets in dft.items():
        results[formula] = {}
        for miller, entries in facets.items():
            results[formula][miller] = {}
            for name, entry in entries.items():
                structure = Structure.from_dict(entry["structure"])
                energy = float(relaxer.predict_structure(structure)["energy"]) / len(structure)
                results[formula][miller][name] = {"structure": entry["structure"], "E_per_at": energy + OFFSETS[name]}
                print(f"{formula} {miller} {name}: {results[formula][miller][name]['E_per_at']:.6f} eV/atom")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(results, handle)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
