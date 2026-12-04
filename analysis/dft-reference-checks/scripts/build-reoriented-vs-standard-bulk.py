#!/usr/bin/env python3
"""
Build the reoriented vs standard bulk table plotted by plot-reoriented-vs-standard-bulk.py.

For the first and last DFT frame of every termination of the OC22 slabs of 8 compounds, the surface energy is
computed (pydmclab SlabTools, as in step 03) with two bulk references: the standard Materials Project cell and the
cell reoriented so that its c axis is normal to the slab surface, each calculated with two k-point settings
(reoriented-bulks/: KSPACING and line density 30) and the compound's U setting. One row per slab frame and k-point
setting.

The slab frames are read from inputs/reoriented_bulk_slab_frames.json.gz, the frames used for the paper (from the
OC22 composition JSONs of an earlier version of this pipeline), and the table is checked against
inputs/reoriented_vs_standard_bulk.csv.gz. With --slab-json-dir, they are taken from a directory of composition
JSONs instead (e.g. this pipeline's data/04_filtered_dft_jsons), and the table is compared with the shipped one.
"""

import argparse
import gzip
import json
import os
import re

import numpy as np
import pandas as pd
from pydmclab.core.struc import SlabTools
from pymatgen.core.structure import Structure

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
ANALYSIS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
REPO_DIR = os.path.abspath(os.path.join(ANALYSIS_DIR, "..", ".."))
BULKS_DIR = os.path.join(ANALYSIS_DIR, "reoriented-bulks")
SLAB_FRAMES = os.path.join(ANALYSIS_DIR, "inputs", "reoriented_bulk_slab_frames.json.gz")
SHIPPED_TABLE = os.path.join(ANALYSIS_DIR, "inputs", "reoriented_vs_standard_bulk.csv.gz")
DEFAULT_OUTPUT_DIR = os.path.join(ANALYSIS_DIR, "data")

# bulk formula (pydmclab) -> OC22 composition (slab JSON), and its U setting
COMPOUNDS = {
    "Al1O4V1": ("AlVO4", "with-u"),
    "Ba1Ni1O3": ("BaNiO3", "with-u"),
    "Ni1O1": ("NiO", "with-u"),
    "Ni1O3Ti1": ("TiNiO3", "with-u"),
    "Al1Ba1O3": ("BaAlO3", "without-u"),
    "Ba1O1": ("BaO", "without-u"),
    "Ca1Cu1O2": ("CaCuO2", "without-u"),
    "O2Sr1": ("SrO2", "without-u"),
}
KPOINT_SETTINGS = {"kspacing": "KSPACING", "ld30": "Line density (30)"}
KEY_COLUMNS = ["compound", "mpid", "orientation", "termination", "step", "kpoint_setting"]
COLUMNS = KEY_COLUMNS + [
    "u_setting", "E_slab", "E_bulk_reoriented", "E_bulk_standard", "E_bulk_diff", "converged_reoriented",
    "converged_standard", "surf_energy_reoriented", "surf_energy_standard", "surf_energy_diff", "surf_energy_abs_diff",
]
TOLERANCE = 1e-8


def load_bulks() -> pd.DataFrame:
    """One row per bulk calculation of the 8 reoriented-bulks/ sets."""
    rows = []
    for bulk in ("standard", "reoriented"):
        for kpoints, kpoint_setting in KPOINT_SETTINGS.items():
            for u in ("with-u", "without-u"):
                path = os.path.join(BULKS_DIR, f"{bulk}-{kpoints}-{u}", "data", "results.json.gz")
                with gzip.open(path, "rt", encoding="utf-8") as handle:
                    results = json.load(handle)
                for key, entry in results.items():
                    match = re.fullmatch(r"([^-]+)--mp-(\d+)(?:_reference-bulk_(\d+))?--.*", key)
                    if match is None or (match.group(3) is None) != (bulk == "standard"):
                        raise ValueError(f"Unexpected calculation {key} in {path}")
                    formula, mpid, orientation = match.groups()
                    rows.append({
                        "formula": formula,
                        "mpid": int(mpid),
                        "bulk": bulk,
                        "orientation": orientation or "",
                        "kpoint_setting": kpoint_setting,
                        "u": u,
                        "converged": entry["results"]["convergence"],
                        "E_bulk": entry["results"]["E_per_at"],
                    })
    bulks = pd.DataFrame(rows)
    unknown = set(bulks["formula"]) - set(COMPOUNDS)
    if unknown:
        raise ValueError(f"Bulks of unexpected compounds: {sorted(unknown)}")
    return bulks


def wanted_orientations(bulks: pd.DataFrame) -> dict:
    """{(composition, mp-id): orientations with a reoriented bulk}."""
    reoriented = bulks[bulks["bulk"] == "reoriented"]
    wanted = {}
    for (formula, mpid), group in reoriented.groupby(["formula", "mpid"]):
        wanted[(COMPOUNDS[formula][0], f"mp-{mpid}")] = sorted(set(group["orientation"]))
    return wanted


def extract_slab_frames(slab_json_dir: str, wanted: dict) -> dict:
    """First and last DFT frame of every termination: {comp: {mpid: {orientation: {termination: {step: frame}}}}}."""
    frames = {}
    for (composition, mpid), orientations in sorted(wanted.items()):
        with open(os.path.join(slab_json_dir, f"{composition}.json"), encoding="utf-8") as handle:
            data = json.load(handle)
        slabs = data[composition][mpid]["slabs"]
        for orientation in orientations:
            if orientation not in slabs:
                print(f"  {composition} {mpid} {orientation}: no slabs in {slab_json_dir}")
                continue
            for termination, steps in slabs[orientation].items():
                ids = sorted(int(s) for s in steps if "e_per_at" in steps[s].get("dft", {}))
                for step in sorted({ids[0], ids[-1]}) if ids else []:
                    dft = steps[str(step)]["dft"]
                    (frames.setdefault(composition, {}).setdefault(mpid, {}).setdefault(orientation, {})
                     .setdefault(termination, {}))[str(step)] = {"e_per_at": dft["e_per_at"], "structure": dft["structure"]}
    return frames


def surface_energy(structure: dict, slab_e_per_at: float, composition: str, bulk_e_per_at: float) -> float:
    """Surface energy (eV/A^2) with pydmclab SlabTools, as in step 03."""
    return SlabTools(
        slab_structure=Structure.from_dict(structure),
        slab_e_per_at=slab_e_per_at,
        reduced_bulk_composition=composition,
        bulk_e_per_at=bulk_e_per_at,
    ).surface_energy(vacuum_axis="auto", variable_element="O", verbose=False, standard="dmc", functional="pbe")


def build_table(bulks: pd.DataFrame, frames: dict) -> pd.DataFrame:
    """One row per slab frame and k-point setting with a standard or reoriented bulk of the compound's U setting."""
    formula_of = {composition: formula for formula, (composition, _) in COMPOUNDS.items()}
    rows = []
    for composition, by_mpid in frames.items():
        formula = formula_of[composition]
        u = COMPOUNDS[formula][1]
        for mpid, by_orientation in by_mpid.items():
            mp_number = int(mpid.split("-")[1])
            compound_bulks = bulks[(bulks["formula"] == formula) & (bulks["mpid"] == mp_number) & (bulks["u"] == u)]
            for orientation, by_termination in by_orientation.items():
                for termination, by_step in by_termination.items():
                    for step, frame in by_step.items():
                        for kpoint_setting in KPOINT_SETTINGS.values():
                            row = {
                                "compound": composition, "mpid": mp_number, "orientation": orientation,
                                "termination": int(termination), "step": int(step), "kpoint_setting": kpoint_setting,
                                "u_setting": u.replace("-", "_"), "E_slab": frame["e_per_at"],
                            }
                            for bulk, bulk_orientation in (("reoriented", orientation), ("standard", "")):
                                match = compound_bulks[
                                    (compound_bulks["bulk"] == bulk)
                                    & (compound_bulks["orientation"] == bulk_orientation)
                                    & (compound_bulks["kpoint_setting"] == kpoint_setting)
                                ]
                                if len(match) > 1:
                                    raise ValueError(f"Several {bulk} bulks for {composition} {mpid} {orientation}")
                                if len(match) == 0:
                                    row.update({f"E_bulk_{bulk}": np.nan, f"converged_{bulk}": np.nan,
                                                f"surf_energy_{bulk}": np.nan})
                                    continue
                                e_bulk, converged = match["E_bulk"].iloc[0], bool(match["converged"].iloc[0])
                                row[f"E_bulk_{bulk}"] = e_bulk
                                row[f"converged_{bulk}"] = converged
                                row[f"surf_energy_{bulk}"] = (
                                    surface_energy(frame["structure"], frame["e_per_at"], composition, e_bulk)
                                    if converged else np.nan
                                )
                            if any(pd.notna(row[f"E_bulk_{b}"]) for b in ("reoriented", "standard")):
                                rows.append(row)
    table = pd.DataFrame(rows)
    table["E_bulk_diff"] = table["E_bulk_reoriented"] - table["E_bulk_standard"]
    table["surf_energy_diff"] = table["surf_energy_reoriented"] - table["surf_energy_standard"]
    table["surf_energy_abs_diff"] = table["surf_energy_diff"].abs()
    return table[COLUMNS].sort_values(KEY_COLUMNS).reset_index(drop=True)


def read_shipped() -> pd.DataFrame:
    return pd.read_csv(SHIPPED_TABLE, dtype={"orientation": str}).sort_values(KEY_COLUMNS).reset_index(drop=True)


def compare_with_shipped(table: pd.DataFrame) -> None:
    """Fail unless the table has the shipped rows and values.

    The shipped table has no E_slab on the rows without a reoriented bulk; those must be exactly the rows where
    E_bulk_reoriented is missing.
    """
    shipped = read_shipped()
    if not table[KEY_COLUMNS].equals(shipped[KEY_COLUMNS]):
        raise ValueError(f"Rows differ from {SHIPPED_TABLE}: {len(table)} built vs {len(shipped)} shipped")
    no_reoriented = table["E_bulk_reoriented"].isna()
    if not shipped["E_slab"].isna().equals(no_reoriented):
        raise ValueError("Shipped rows without E_slab are not the rows without a reoriented bulk")
    numeric = [c for c in COLUMNS if c not in KEY_COLUMNS + ["u_setting", "converged_reoriented", "converged_standard"]]
    for col in numeric:
        a, b = table[col], shipped[col]
        if col == "E_slab":
            a, b = a[~no_reoriented], b[~no_reoriented]
        if not a.isna().equals(b.isna()) or (a - b).abs().max() > TOLERANCE:
            raise ValueError(f"{col} differs from {SHIPPED_TABLE}")
    for col in ("u_setting", "converged_standard"):
        if not table[col].astype(str).equals(shipped[col].astype(str)):
            raise ValueError(f"{col} differs from {SHIPPED_TABLE}")
    print(f"Matches {os.path.relpath(SHIPPED_TABLE, REPO_DIR)} ({len(table)} rows; E_slab also filled on the "
          f"{no_reoriented.sum()} rows without a reoriented bulk, which the shipped table leaves empty)")


def summarize(table: pd.DataFrame, label: str) -> None:
    """The statistics plot-reoriented-vs-standard-bulk.py reports, on the line-density-30 rows."""
    ld30 = table[table["kpoint_setting"] == KPOINT_SETTINGS["ld30"]]
    for quantity, unit, scale in (("E_bulk", "meV/atom", 1e3), ("surf_energy", "meV/A^2", 1e3)):
        pairs = ld30[[f"{quantity}_standard", f"{quantity}_reoriented"]].dropna()
        diff = (pairs[f"{quantity}_reoriented"] - pairs[f"{quantity}_standard"]) * scale
        print(f"  {label} {quantity}: {len(pairs)} pairs, MAE {diff.abs().mean():.4f}, max |diff| "
              f"{diff.abs().max():.4f}, mean {diff.mean():.4f} {unit}")


def compare_rebuild(table: pd.DataFrame) -> None:
    """How a table built from other slab frames differs from the shipped one."""
    shipped = read_shipped()
    print(f"Rows: {len(table)} built vs {len(shipped)} shipped")
    for name, df in (("shipped", shipped), ("built", table)):
        counts = df[df["kpoint_setting"] == KPOINT_SETTINGS["ld30"]].groupby("compound").size()
        print(f"  {name} line-density-30 rows per compound: {counts.to_dict()}")
    summarize(shipped, "shipped")
    summarize(table, "built  ")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--slab-json-dir", help="take the slab frames from these composition JSONs")
    parser.add_argument("--save-slab-frames", help="write the slab frames used to this .json.gz")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    bulks = load_bulks()
    if args.slab_json_dir:
        frames = extract_slab_frames(args.slab_json_dir, wanted_orientations(bulks))
    else:
        with gzip.open(SLAB_FRAMES, "rt", encoding="utf-8") as handle:
            frames = json.load(handle)
    if args.save_slab_frames:
        with gzip.GzipFile(args.save_slab_frames, "wb", mtime=0) as handle:
            handle.write(json.dumps(frames).encode("utf-8"))
        print(f"Saved {args.save_slab_frames}")

    table = build_table(bulks, frames)
    name = "reoriented_vs_standard_bulk_rebuild.csv" if args.slab_json_dir else "reoriented_vs_standard_bulk.csv"
    output = os.path.join(args.output_dir, name)
    table.to_csv(output, index=False, float_format="%.17g")
    print(f"Saved {output} ({len(table)} rows)")

    if args.slab_json_dir:
        compare_rebuild(table)
    else:
        compare_with_shipped(table)


if __name__ == "__main__":
    main()
