#!/usr/bin/env python3
"""Step 02: list the bulk mp-ids that need a DFT reference calculation, split by whether they get a Hubbard U.

Reads the composition -> mp-id mapping written by step 01 (data/01_composition_summary.json)
and writes one sorted mp-id per line to
  dft/with-u-vals/data/mpids_with_u.txt        bulks containing any of U_ELEMENTS (GGA+U)
  dft/without-u-vals/data/mpids_without_u.txt  all others (GGA)
which dft/launcher.py reads. The U values themselves are set in dft/launcher.py.
"""

import argparse
import json
import os

from pymatgen.core import Composition

U_ELEMENTS = {"Co", "Cr", "Fe", "Mn", "Mo", "Ni", "V", "W"}

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
DEFAULT_SUMMARY = os.path.join(REPO_DIR, "data", "01_composition_summary.json")
DEFAULT_WITH_U_OUT = os.path.join(REPO_DIR, "dft", "with-u-vals", "data", "mpids_with_u.txt")
DEFAULT_WITHOUT_U_OUT = os.path.join(REPO_DIR, "dft", "without-u-vals", "data", "mpids_without_u.txt")


def split_mpids_by_u(comp_to_mpids):
    with_u, without_u = set(), set()
    for comp, mpids in comp_to_mpids.items():
        has_u = bool({el.symbol for el in Composition(comp).elements} & U_ELEMENTS)
        (with_u if has_u else without_u).update(mpids)
    return sorted(with_u), sorted(without_u)


def write_list(items, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(items) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", default=DEFAULT_SUMMARY, help="step 01 composition summary")
    parser.add_argument("--with-u-out", default=DEFAULT_WITH_U_OUT)
    parser.add_argument("--without-u-out", default=DEFAULT_WITHOUT_U_OUT)
    args = parser.parse_args()

    with open(args.summary) as f:
        compositions = json.load(f)["compositions"]
    with_u, without_u = split_mpids_by_u({c: v["mpids"] for c, v in compositions.items()})

    write_list(with_u, args.with_u_out)
    write_list(without_u, args.without_u_out)
    print(f"{len(with_u)} mp-ids with U -> {args.with_u_out}")
    print(f"{len(without_u)} mp-ids without U -> {args.without_u_out}")


if __name__ == "__main__":
    main()
