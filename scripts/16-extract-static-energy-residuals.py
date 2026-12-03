#!/usr/bin/env python3
"""Extract the per-atom slab and bulk energy residuals (mace-omat, static) behind the static surface-energy violin.

The energies are the ones already stored in the merged JSONs by 7-merge-fp-results.py:
- slab:  static[step]["dft"] vs static[step]["mace-omat"]   (FP single point on the DFT frame)
- bulk:  bulk["dft"] vs bulk["mace-omat"]["static"]          (FP single point on the DFT-relaxed bulk)

Writes (gzip CSV):
- static_slab_energy_residuals_mace_omat.csv.gz: one row per static frame
- static_bulk_energy_residuals_mace_omat.csv.gz: one row per bulk reference used by those frames
- static_energy_residuals_summary.txt
"""

import argparse
import glob
import importlib.util
import multiprocessing as mp
import os
import zlib
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
REPO_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_MERGED_DIR = os.path.join(REPO_DIR, "data", "7_merged_fp_jsons")
DEFAULT_CSV_DIR = os.path.join(REPO_DIR, "data", "8_csvs")

MODEL = "mace-omat"
FP_STANDARD = "omat"  # MODEL_CONFIG in 7-merge-fp-results.py
ROUND_TRIP_MOD = 1353  # ~1,000 frames recomputed with SlabTools (deterministic, by crc32 of sample_id)


def _load_module(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPT_DIR, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# reuse loading / per-atom / gamma code from the merge step
merge7 = _load_module("7-merge-fp-results.py", "merge7")


def dft_gamma(slab_structure: Dict[str, Any], slab_e_per_at: float, bulk_structure: Dict[str, Any], bulk_e_per_at: float):
    """DFT gamma exactly as in 3-merge-dft.py."""
    from pydmclab.core.struc import SlabTools
    from pymatgen.core import Structure

    st = SlabTools(
        slab_structure=Structure.from_dict(slab_structure),
        slab_e_per_at=slab_e_per_at,
        reduced_bulk_composition=Structure.from_dict(bulk_structure),
        bulk_e_per_at=bulk_e_per_at,
    )
    return st.surface_energy(variable_element="O", standard="dmc", functional="pbe", verbose=False)


def extract_from_file(file_path: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    slab_rows: List[Dict[str, Any]] = []
    bulk_rows: List[Dict[str, Any]] = []
    round_trip_rows: List[Dict[str, Any]] = []

    data = merge7.load_json(file_path)
    for composition, comp_data in data.items():
        if not isinstance(comp_data, dict):
            continue
        for mpid, mpid_data in comp_data.items():
            if mpid == "metadata" or not isinstance(mpid_data, dict):
                continue

            bulk_id = f"{composition}_{mpid}"
            bulk_block = mpid_data.get("bulk", {}) or {}
            dft_bulk = bulk_block.get("dft", {}) or {}
            fp_bulk = (bulk_block.get(MODEL, {}) or {}).get("static", {}) or {}
            bulk_structure = dft_bulk.get("structure")
            n_atoms_bulk = len(bulk_structure.get("sites", [])) if isinstance(bulk_structure, dict) else None
            e_bulk_dft = dft_bulk.get("e_per_at")
            e_bulk_fp = fp_bulk.get("e_per_at")
            bulk_rows.append({
                "bulk_id": bulk_id,
                "composition": composition,
                "mpid": mpid,
                "n_atoms_bulk": n_atoms_bulk,
                "e_bulk_dft_per_atom": e_bulk_dft,
                "e_bulk_fp_per_atom": e_bulk_fp,
                "delta_e_bulk_per_atom": (e_bulk_fp - e_bulk_dft) if e_bulk_fp is not None and e_bulk_dft is not None else None,
                "stored_bulk_energy_residual": fp_bulk.get("bulk_energy_residual"),
            })

            for miller, miller_data in (mpid_data.get("slabs", {}) or {}).items():
                if not isinstance(miller_data, dict):
                    continue
                for termination, term_data in miller_data.items():
                    if not isinstance(term_data, dict):
                        continue
                    for step_key, step_data in (term_data.get("static", {}) or {}).items():
                        if not isinstance(step_data, dict):
                            continue
                        fp = step_data.get(MODEL)
                        # same inclusion rule as 8-extract_mace_omat_plot_data.py
                        if not isinstance(fp, dict) or (fp.get("surface_energy") is None and fp.get("surface_energy_residual") is None):
                            continue
                        dft = step_data.get("dft", {}) or {}
                        slab_structure = dft.get("structure")
                        n_atoms_slab = len(slab_structure.get("sites", [])) if isinstance(slab_structure, dict) else None
                        e_slab_dft = dft.get("e_per_at")
                        e_slab_fp = fp.get("e_per_at")
                        sample_id = f"{composition}_{mpid}_{miller}_{termination}_{step_key}"
                        slab_rows.append({
                            "sample_id": sample_id,
                            "composition": composition,
                            "mpid": mpid,
                            "miller": miller,
                            "termination": termination,
                            "step": int(step_key),
                            "n_atoms_slab": n_atoms_slab,
                            "e_slab_dft_per_atom": e_slab_dft,
                            "e_slab_fp_per_atom": e_slab_fp,
                            "delta_e_slab_per_atom": (e_slab_fp - e_slab_dft) if e_slab_fp is not None and e_slab_dft is not None else None,
                            "bulk_id": bulk_id,
                            "e_slab_dft_tot": dft.get("e_tot"),
                            "e_slab_fp_tot": fp.get("e_tot"),
                            "stored_slab_energy_residual": fp.get("slab_energy_residual"),
                        })

                        if zlib.crc32(sample_id.encode()) % ROUND_TRIP_MOD == 0:
                            rt = {"sample_id": sample_id, "gamma_fp": None, "gamma_dft": None, "error": ""}
                            try:
                                rt["gamma_fp"], _, err = merge7.compute_fp_thermo(
                                    slab_structure=slab_structure,
                                    slab_e_per_at=float(fp["e_tot"]) / n_atoms_slab,
                                    bulk_structure=bulk_structure,
                                    bulk_e_per_at=float(fp_bulk["e_tot"]) / n_atoms_bulk,
                                    standard=FP_STANDARD,
                                )
                                rt["error"] = err or ""
                                rt["gamma_dft"] = dft_gamma(
                                    slab_structure, float(dft["e_tot"]) / n_atoms_slab,
                                    bulk_structure, float(dft_bulk["e_tot"]) / n_atoms_bulk,
                                )
                            except Exception as exc:
                                rt["error"] = str(exc)
                            round_trip_rows.append(rt)

    return slab_rows, bulk_rows, round_trip_rows


def pct(x: pd.Series) -> str:
    x = x.dropna()
    return (f"n={len(x)}  mean={x.mean():+.5f}  median={x.median():+.5f}  "
            f"p5={np.percentile(x, 5):+.5f}  p95={np.percentile(x, 95):+.5f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--merged-dir", default=DEFAULT_MERGED_DIR)
    parser.add_argument("--residuals-csv", default=os.path.join(DEFAULT_CSV_DIR, "per_model_residuals.csv"))
    parser.add_argument("--out-dir", default=DEFAULT_CSV_DIR)
    parser.add_argument("--cores", type=int, default=None)
    args = parser.parse_args()

    json_files = sorted(glob.glob(os.path.join(args.merged_dir, "*.json")))
    cores = max(1, args.cores or min(4, os.cpu_count() or 1))
    print(f"{len(json_files)} merged JSONs, {cores} cores", flush=True)

    slab_rows, bulk_rows, rt_rows = [], [], []
    with mp.Pool(processes=cores) as pool:
        for i, (s, b, r) in enumerate(pool.imap_unordered(extract_from_file, json_files, chunksize=1), 1):
            slab_rows.extend(s)
            bulk_rows.extend(b)
            rt_rows.extend(r)
            if i % 200 == 0:
                print(f"  {i}/{len(json_files)} files", flush=True)

    slabs = pd.DataFrame(slab_rows)
    bulks = pd.DataFrame(bulk_rows).drop_duplicates("bulk_id")
    rt = pd.DataFrame(rt_rows)

    # frame set: exactly the mace-omat static rows of per_model_residuals.csv
    pm = pd.read_csv(args.residuals_csv, usecols=["sample_id", "model", "sample_type", "surface_energy_residual"])
    pm = pm[(pm.model == MODEL) & (pm.sample_type == "static")][["sample_id", "surface_energy_residual"]]
    expected = set(pm.sample_id)
    found = set(slabs.sample_id)
    missing_frames = sorted(expected - found)
    extra_frames = sorted(found - expected)
    slabs = slabs[slabs.sample_id.isin(expected)]

    missing_energy = slabs[slabs.delta_e_slab_per_atom.isna()]
    n_frames = slabs.groupby("bulk_id").size().rename("n_frames")
    bulks = bulks.merge(n_frames, left_on="bulk_id", right_index=True, how="inner")
    missing_bulk = bulks[bulks.delta_e_bulk_per_atom.isna()]

    # consistency with residuals stored by step 7
    slab_store_diff = (slabs.delta_e_slab_per_atom - slabs.stored_slab_energy_residual).abs().max()
    bulk_store_diff = (bulks.delta_e_bulk_per_atom - bulks.stored_bulk_energy_residual).abs().max()

    # round trip
    rt = rt[rt.sample_id.isin(expected)].merge(pm, on="sample_id", how="left")
    rt["recomputed_residual"] = rt.gamma_fp - rt.gamma_dft
    rt["abs_diff"] = (rt.recomputed_residual - rt.surface_energy_residual).abs()
    rt_pass = int((rt.abs_diff < 1e-6).sum())

    slab_cols = ["sample_id", "composition", "mpid", "miller", "termination", "step", "n_atoms_slab",
                 "e_slab_dft_per_atom", "e_slab_fp_per_atom", "delta_e_slab_per_atom", "bulk_id"]
    bulk_cols = ["bulk_id", "composition", "mpid", "n_atoms_bulk", "e_bulk_dft_per_atom", "e_bulk_fp_per_atom",
                 "delta_e_bulk_per_atom", "n_frames"]
    os.makedirs(args.out_dir, exist_ok=True)
    slab_path = os.path.join(args.out_dir, "static_slab_energy_residuals_mace_omat.csv.gz")
    bulk_path = os.path.join(args.out_dir, "static_bulk_energy_residuals_mace_omat.csv.gz")
    summary_path = os.path.join(args.out_dir, "static_energy_residuals_summary.txt")
    slabs.sort_values(["composition", "mpid", "miller", "termination", "step"])[slab_cols].to_csv(slab_path, index=False, float_format="%.10g")
    bulks.sort_values("bulk_id")[bulk_cols].to_csv(bulk_path, index=False, float_format="%.10g")

    w = bulks.delta_e_bulk_per_atom.repeat(bulks.n_frames)
    lines = [
        "Static per-atom energy residuals behind the MACE-OMat-0 static surface-energy violin",
        "=" * 82,
        f"Frames found / expected: {len(slabs)} / {len(expected)}",
        f"Frames in per_model_residuals.csv but not in merged JSONs: {len(missing_frames)}",
        f"Frames in merged JSONs but not in per_model_residuals.csv (dropped): {len(extra_frames)}",
        f"Frames with missing slab energies: {len(missing_energy)}",
        f"Distinct bulk references: {len(bulks)}   (bulks with missing energies: {len(missing_bulk)})",
        f"sum(n_frames): {int(bulks.n_frames.sum())}",
        "",
        "delta_e_slab_per_atom (eV/atom), per frame:      " + pct(slabs.delta_e_slab_per_atom),
        "delta_e_bulk_per_atom (eV/atom), per bulk:       " + pct(bulks.delta_e_bulk_per_atom),
        "delta_e_bulk_per_atom (eV/atom), frame-weighted: " + pct(w),
        "",
        "Checks",
        f"  max |delta_e_slab - stored slab_energy_residual| = {slab_store_diff:.3e}",
        f"  max |delta_e_bulk - stored bulk_energy_residual| = {bulk_store_diff:.3e}",
        f"  round trip (SlabTools, gamma_FP - gamma_DFT vs per_model_residuals.csv): "
        f"{rt_pass}/{len(rt)} within 1e-6 eV/A^2, max |diff| = {rt.abs_diff.max():.3e}",
        "",
        "Energy sources (data/7_merged_fp_jsons/<comp>.json, written by 7-merge-fp-results.py)",
        "  E_slab^DFT: slabs[miller][term].static[step].dft.e_tot (OC22 trajectory frame)",
        "  E_slab^FP : slabs[miller][term].static[step]['mace-omat'].e_tot (MACE single point on the DFT frame)",
        "  E_bulk^DFT: bulk.dft.e_tot (recomputed DFT bulk relaxation, one per mp-id)",
        "  E_bulk^FP : bulk['mace-omat'].static.e_tot (MACE single point on the DFT-relaxed bulk, NOT a MACE-relaxed bulk)",
        "  Bulk reference per frame: the (composition, mp-id) bulk; per-atom = e_tot / n_sites of the DFT structure.",
        "  gamma = (E_slab - N*E_bulk - dN_O*mu_O) / 2A via pydmclab SlabTools (variable_element='O');",
        "  mu_O: DFT standard='dmc', functional='pbe' (-4.94228 eV); FP standard='omat' (-4.93914 eV).",
        "",
        "Why mace_omat_correlation.csv disagrees with per_model_residuals.csv",
        "  8-extract_mace_omat_plot_data.py fills mace_static_residual with the static residual of the surface's",
        "  LAST step and repeats it on every step's row; per_model_residuals.csv has the true per-frame value.",
        "  (They agree on all final-step rows.) The correlation file also writes each row 3x (once per model),",
        "  and its mace_bulk_residual uses the MACE-relaxed bulk, mace_slab_residual the relaxed-from-initial slab.",
    ]
    if missing_frames:
        lines += ["", "Missing frames (first 50):"] + ["  " + s for s in missing_frames[:50]]
    if len(missing_energy):
        lines += ["", "Frames with missing energies (first 50):"] + ["  " + s for s in missing_energy.sample_id[:50]]
    lines += ["", "Hand check (3 random frames)"]
    for _, r in slabs.sample(3, random_state=0).iterrows():
        b = bulks.set_index("bulk_id").loc[r.bulk_id]
        lines += [
            f"  {r.sample_id}",
            f"    slab: DFT {r.e_slab_dft_tot:.6f} / {r.n_atoms_slab} = {r.e_slab_dft_tot / r.n_atoms_slab:.6f};"
            f"  FP {r.e_slab_fp_tot:.6f} / {r.n_atoms_slab} = {r.e_slab_fp_tot / r.n_atoms_slab:.6f};"
            f"  delta = {r.delta_e_slab_per_atom:+.6f} eV/atom",
            f"    bulk {r.bulk_id}: DFT {b.e_bulk_dft_per_atom * b.n_atoms_bulk:.6f} / {b.n_atoms_bulk} = {b.e_bulk_dft_per_atom:.6f};"
            f"  FP {b.e_bulk_fp_per_atom * b.n_atoms_bulk:.6f} / {b.n_atoms_bulk} = {b.e_bulk_fp_per_atom:.6f};"
            f"  delta = {b.delta_e_bulk_per_atom:+.6f} eV/atom",
        ]
    with open(summary_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWrote {slab_path}\nWrote {bulk_path}\nWrote {summary_path}")


if __name__ == "__main__":
    main()
