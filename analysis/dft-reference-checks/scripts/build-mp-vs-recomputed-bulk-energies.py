#!/usr/bin/env python3
"""
Build the Materials Project vs recomputed bulk energy table plotted by plot-mp-vs-recomputed-bulk-energies.py.

The queried energy of each mp-id is the uncorrected energy per atom of its Materials Project computed structure
entry, taking GGA if present, else GGA+U, else r2SCAN. inputs/mp_queried_bulk_energies.csv.gz holds the values from
the Materials Project query made for the paper (July 2025). mp-ids whose only entry is r2SCAN are left out: their
energy is not comparable with our GGA(+U) energies (3 in the 2025 query: mp-1210284, mp-1211178, mp-1211528). The recomputed energy is our converged bulk energy from
dft/*/data/results.json.gz. Writes one row per mp-id that has both (composition, mpid, queried_e_per_at,
recomputed_e_per_at) and checks it against inputs/mp_vs_recomputed_bulk_energies.csv.gz.

With --requery, the queried energies are fetched again from Materials Project (needs MP_KEY) for the same mp-ids,
written to <output-dir>/mp_queried_bulk_energies_requery.csv and compared with the shipped ones, and the table is
built from the new values (<output-dir>/mp_vs_recomputed_bulk_energies_requery.csv). The database changes over time:
a re-query in December 2026 found 11 of the 3,239 mp-ids without an entry, 12 GGA(+U) energies changed by up to
0.065 eV/atom, and the 3 r2SCAN-only mp-ids now have a GGA(+U) entry (so they would be kept).
"""

import argparse
import gzip
import json
import os

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
ANALYSIS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
REPO_DIR = os.path.abspath(os.path.join(ANALYSIS_DIR, "..", ".."))
INPUTS_DIR = os.path.join(ANALYSIS_DIR, "inputs")
QUERIED_CSV = os.path.join(INPUTS_DIR, "mp_queried_bulk_energies.csv.gz")
SHIPPED_TABLE = os.path.join(INPUTS_DIR, "mp_vs_recomputed_bulk_energies.csv.gz")
DFT_RESULTS = [os.path.join(REPO_DIR, "dft", u, "data", "results.json.gz") for u in ("with-u-vals", "without-u-vals")]
DEFAULT_OUTPUT_DIR = os.path.join(ANALYSIS_DIR, "data")
FUNCTIONAL_PRIORITY = ("GGA", "GGA_U", "R2SCAN")
THERMO_URL = "https://api.materialsproject.org/materials/thermo/"
RUN_TYPE_NAMES = {"GGA": "GGA", "GGA+U": "GGA_U", "GGA_U": "GGA_U", "r2SCAN": "R2SCAN", "R2SCAN": "R2SCAN"}
BATCH_SIZE = 200  # mp-ids per request
TOLERANCE = 1e-8  # eV/atom


def load_recomputed_energies() -> dict:
    """mp-id -> converged bulk energy per atom from dft/*/data/results.json.gz."""
    energies = {}
    for path in DFT_RESULTS:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for key, entry in json.load(handle).items():
                if not entry["results"].get("convergence"):
                    continue
                mpid = key.split("--")[1]
                if mpid in energies:
                    raise ValueError(f"{mpid} has more than one converged bulk in dft/*/data/results.json.gz")
                energies[mpid] = entry["results"]["E_per_at"]
    return energies


def legacy_mpid(mpid: str) -> str:
    """Numeric form of an mp-id: Materials Project now returns e.g. mp-5563 as mp-aaaaaifz (base 26, a = 0)."""
    prefix, _, body = mpid.partition("-")
    if body.isdigit():
        return mpid
    number = 0
    for letter in body:
        number = 26 * number + ord(letter) - ord("a")
    return f"{prefix}-{number}"


def legacy_entry_id(entry_id) -> str:
    """Entry id in the paper's form, e.g. mp-5563-GGA+U."""
    if isinstance(entry_id, str):
        return entry_id
    return f"{legacy_mpid(entry_id['identifier'])}{entry_id['separator']}{entry_id['suffix']}"


def requery_energies(queried: pd.DataFrame) -> pd.DataFrame:
    """Fetch the computed structure entries of the mp-ids in `queried` from the Materials Project thermo endpoint.

    The paper's query used pydmclab's get_query (MPRester.get_entries with compatible_only=True), which reads the
    same endpoint. The raw JSON is read here because current responses no longer decode with the mp-api / pymatgen
    versions this repo uses.
    """
    import requests

    mpids = sorted(queried["mpid"])
    entries = {}  # mp-id -> {functional: entry dict}, first entry of each run type as in get_query
    for start in range(0, len(mpids), BATCH_SIZE):
        batch = mpids[start:start + BATCH_SIZE]
        response = requests.get(
            THERMO_URL,
            params={"material_ids": ",".join(batch), "_fields": "material_id,entries", "_limit": 1000},
            headers={"X-API-KEY": os.environ["MP_KEY"]},
            timeout=300,
        )
        response.raise_for_status()
        for doc in response.json()["data"]:
            mpid = legacy_mpid(doc["material_id"])
            for run_type, entry in doc["entries"].items():
                entries.setdefault(mpid, {}).setdefault(RUN_TYPE_NAMES[run_type], entry)
        print(f"  queried {min(start + BATCH_SIZE, len(mpids)):,} / {len(mpids):,} mp-ids")

    rows = []
    for composition, mpid in zip(queried["composition"], queried["mpid"]):
        by_functional = entries.get(mpid, {})
        functional = next((f for f in FUNCTIONAL_PRIORITY if f in by_functional), None)
        if functional is None:
            rows.append({"composition": composition, "mpid": mpid, "mp_functional": None, "mp_entry_id": None,
                         "queried_e_per_at": np.nan})
            continue
        entry = by_functional[functional]
        rows.append({
            "composition": composition,
            "mpid": mpid,
            "mp_functional": functional,
            "mp_entry_id": legacy_entry_id(entry["entry_id"]),
            "queried_e_per_at": entry["energy"] / len(entry["structure"]["sites"]),
        })
    return pd.DataFrame(rows)


def report_requery_differences(shipped: pd.DataFrame, requeried: pd.DataFrame) -> None:
    """Print how the new Materials Project values differ from the ones used for the paper."""
    merged = shipped.merge(requeried, on=["composition", "mpid"], suffixes=("_paper", "_now"))
    missing = merged["queried_e_per_at_now"].isna()
    present = merged[~missing]
    diff = (present["queried_e_per_at_now"] - present["queried_e_per_at_paper"]).abs()
    changed = diff > TOLERANCE
    print(f"Re-query: {len(merged):,} mp-ids, {missing.sum():,} without a GGA / GGA+U / r2SCAN entry now")
    print(f"  functional changed: {(present['mp_functional_paper'] != present['mp_functional_now']).sum():,}")
    print(f"  entry id changed:   {(present['mp_entry_id_paper'] != present['mp_entry_id_now']).sum():,}")
    print(f"  energy changed (> {TOLERANCE:g} eV/atom): {changed.sum():,}")
    if changed.any():
        print(f"  |change| of those: median {diff[changed].median():.4f}, max {diff[changed].max():.4f} eV/atom")


def build_table(queried: pd.DataFrame, recomputed: dict) -> pd.DataFrame:
    """Rows of `queried` with a GGA or GGA+U energy whose mp-id has a converged recomputed bulk energy."""
    table = queried.dropna(subset=["queried_e_per_at"])
    table = table[table["mpid"].isin(recomputed)]
    r2scan = table["mp_functional"] == "R2SCAN"
    if r2scan.any():
        print(f"Leaving out {r2scan.sum()} mp-ids with only an r2SCAN entry: {', '.join(table.loc[r2scan, 'mpid'])}")
    table = table[~r2scan].copy()
    table["recomputed_e_per_at"] = table["mpid"].map(recomputed)
    return table[["composition", "mpid", "queried_e_per_at", "recomputed_e_per_at"]].reset_index(drop=True)


def compare_with_shipped(table: pd.DataFrame) -> None:
    """Fail if the table differs from the shipped one (same mp-ids and energies)."""
    shipped = pd.read_csv(SHIPPED_TABLE)
    key = ["composition", "mpid"]
    a = table.sort_values(key).reset_index(drop=True)
    b = shipped.sort_values(key).reset_index(drop=True)
    if not a[key].equals(b[key]):
        raise ValueError(f"Rows differ from {SHIPPED_TABLE}: {len(a):,} built vs {len(b):,} shipped")
    for col in ("queried_e_per_at", "recomputed_e_per_at"):
        max_diff = (a[col] - b[col]).abs().max()
        if max_diff > TOLERANCE:
            raise ValueError(f"{col} differs from {SHIPPED_TABLE} by up to {max_diff:.3g} eV/atom")
    print(f"Matches {os.path.relpath(SHIPPED_TABLE, REPO_DIR)} ({len(a):,} rows)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--requery", action="store_true",
                        help="fetch the queried energies from Materials Project again (needs MP_KEY)")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    queried = pd.read_csv(QUERIED_CSV)
    recomputed = load_recomputed_energies()
    print(f"{len(queried):,} queried mp-ids; {len(recomputed):,} converged bulks in dft/*/data/results.json.gz")

    if args.requery:
        requeried = requery_energies(queried)
        requery_path = os.path.join(args.output_dir, "mp_queried_bulk_energies_requery.csv")
        requeried.to_csv(requery_path, index=False, float_format="%.17g")
        print(f"Saved {requery_path}")
        report_requery_differences(queried, requeried)
        queried = requeried

    table = build_table(queried, recomputed)
    suffix = "_requery" if args.requery else ""
    output = os.path.join(args.output_dir, f"mp_vs_recomputed_bulk_energies{suffix}.csv")
    table.to_csv(output, index=False, float_format="%.17g")
    print(f"Saved {output} ({len(table):,} rows)")

    if not args.requery:
        compare_with_shipped(table)


if __name__ == "__main__":
    main()
