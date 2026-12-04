#!/usr/bin/env python3
"""
Step 2: MACE-OMat-0 relaxations of the perovskite reconstructions, started from the DFT-relaxed slabs.

Relaxation as for the OC22 slabs: FIRE, fmax = 0.03 eV/A, at most 1,500 steps, fixed cell. The bulk references are the
step-1 single points on the Materials Project bulks (not relaxed).

Output: data/2_relaxed_energies.json, in the format of step 1 with the relaxed slab structures and energies, and
"converged" (largest force below fmax) per slab.
"""

import argparse
import json
import os

from pymatgen.core.structure import Structure
from pydmclab.mlp.mace.dynamics import MACERelaxer

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
ANALYSIS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_INPUT = os.path.join(ANALYSIS_DIR, "data", "1_static_energies.json")
DEFAULT_OUTPUT = os.path.join(ANALYSIS_DIR, "data", "2_relaxed_energies.json")
MODEL = "mediumomat0"          # MACE-OMat-0 (medium)
FMAX = 0.03                    # eV/A
MAX_STEPS = 1500


def main():
    parser = argparse.ArgumentParser(description="MACE-OMat-0 relaxations of the reconstructions")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="step-1 output")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as handle:
        static = json.load(handle)
    relaxer = MACERelaxer(models=MODEL, device="cpu")

    results = {}
    for formula, entry in static.items():
        results[formula] = {"bulk": entry["bulk"], "slabs": {}}
        for ordering, slab in entry["slabs"].items():
            structure = Structure.from_dict(slab["structure"])
            relaxed = relaxer.relax(
                structure, fmax=FMAX, steps=MAX_STEPS, relax_cell=False, verbose=False, include_obs_in_results=False
            )
            final = Structure.from_dict(relaxed["final_structure"])
            results[formula]["slabs"][ordering] = {
                "structure": final.as_dict(),
                "e_per_at": float(relaxed["final_energy"]) / len(final),
                "converged": bool(relaxed["converged"]),
            }
            print(f"{formula} {ordering}: {results[formula]['slabs'][ordering]['e_per_at']:.6f} eV/atom, "
                  f"converged {relaxed['converged']}", flush=True)

    n_unconverged = sum(not s["converged"] for e in results.values() for s in e["slabs"].values())
    print(f"{n_unconverged} relaxations did not reach fmax = {FMAX} eV/A in {MAX_STEPS} steps")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(results, handle)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
