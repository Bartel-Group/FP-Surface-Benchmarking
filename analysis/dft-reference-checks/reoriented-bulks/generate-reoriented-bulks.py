#!/usr/bin/env python3
"""Make the reoriented bulk cells for the reoriented-<kpoints>-<u> sets.

For each slab orientation (Miller index) in MILLER_INDICES, the relaxed standard bulk from
standard-kspacing-<u>/data/results.json(.gz) is reoriented with pymatgen's SlabGenerator (its oriented unit cell,
whose c axis is normal to the slab surface). Writes strucs.json to reoriented-kspacing-<u>/data/ and
reoriented-ld30-<u>/data/ (the same cells are calculated with both k-point settings), as
{formula: {"<mpid>_reference-bulk_<hkl>": structure}}.
"""

import argparse
import gzip
import json
import os

from pymatgen.core.structure import Structure
from pymatgen.core.surface import SlabGenerator
from pydmclab.utils.handy import write_json

BULKS_DIR = os.path.dirname(os.path.realpath(__file__))

# Orientations of the OC22 slabs whose surface energies are compared
MILLER_INDICES = {
    "with-u": {
        "Al1O4V1": {"mp-18827": [(1, 0, 1)]},
        "Ba1Ni1O3": {"mp-19241": [(0, 0, 1), (1, 1, 0), (2, 1, 2), (3, 1, 0)]},
        "Ni1O1": {"mp-19009": [(1, 1, 0), (2, 1, 0), (2, 1, 1), (3, 1, 0), (3, 2, 0)]},
        "Ni1O3Ti1": {"mp-18732": [(1, 0, 1), (1, 0, 2), (2, 0, 1)]},
    },
    "without-u": {
        "Al1Ba1O3": {"mp-1183283": [(1, 1, 1), (1, 0, 0), (3, 3, 1), (2, 1, 0), (2, 2, 1), (3, 1, 1)]},
        "Ba1O1": {"mp-1342": [(1, 1, 0), (2, 2, 1), (3, 2, 0), (2, 1, 1), (1, 1, 1), (3, 3, 2), (3, 1, 0)]},
        "Ca1Cu1O2": {
            "mp-4826": [(2, 0, 1), (1, 1, 2), (3, 1, 0), (2, 1, 2), (2, 2, 3), (1, 1, 1), (1, 1, 3), (1, 0, 1), (2, 1, 3)]
        },
        "O2Sr1": {"mp-2697": [(3, 0, 1), (0, 0, 1), (3, 1, 0), (1, 0, 3)]},
    },
}


def load_results(data_dir):
    path = os.path.join(data_dir, "results.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    with gzip.open(path + ".gz", "rt", encoding="utf-8") as f:
        return json.load(f)


def reoriented_bulks(results, miller_indices):
    """{formula: {"<mpid>_reference-bulk_<hkl>": oriented unit cell}} from the relaxed standard bulks."""
    bulks = {}
    for calc, data in results.items():
        formula, mpid = calc.split("--")[:2]
        if formula not in miller_indices or mpid not in miller_indices[formula]:
            continue
        structure = Structure.from_dict(data["structure"])
        bulks.setdefault(formula, {})
        for hkl in sorted(miller_indices[formula][mpid]):
            oriented = SlabGenerator(
                structure, miller_index=hkl, min_slab_size=10, min_vacuum_size=10, center_slab=True
            ).oriented_unit_cell
            bulks[formula][f"{mpid}_reference-bulk_{''.join(str(h) for h in hkl)}"] = oriented.as_dict()
    missing = {f"{f} {m}" for f, ids in miller_indices.items() for m in ids if f not in bulks}
    if missing:
        raise ValueError(f"No standard bulk result for {sorted(missing)}")
    return bulks


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--u", choices=sorted(MILLER_INDICES), nargs="+", default=sorted(MILLER_INDICES))
    args = parser.parse_args()
    for u in args.u:
        results = load_results(os.path.join(BULKS_DIR, f"standard-kspacing-{u}", "data"))
        bulks = reoriented_bulks(results, MILLER_INDICES[u])
        for kpoints in ("kspacing", "ld30"):
            data_dir = os.path.join(BULKS_DIR, f"reoriented-{kpoints}-{u}", "data")
            os.makedirs(data_dir, exist_ok=True)
            write_json(bulks, os.path.join(data_dir, "strucs.json"))
            print(f"Wrote {sum(len(v) for v in bulks.values())} reoriented cells to {data_dir}/strucs.json")


if __name__ == "__main__":
    main()
