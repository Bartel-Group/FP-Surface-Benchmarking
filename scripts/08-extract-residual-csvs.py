#!/usr/bin/env python3
"""Extract FP residuals into two CSVs:

- per_model_residuals.csv: one row per (sample, model, sample_type)
- mace_omat_correlation.csv: one row per sample with mace-omat-specific residuals

This script streams CSVs and supports multiprocessing.
"""

import argparse
import csv
import glob
import json
import multiprocessing as mp
import os
from functools import partial
from typing import Any, Dict, List, Optional, Tuple

try:
    import ujson as _ujson
    USE_UJSON = True
except Exception:
    _ujson = None
    USE_UJSON = False


SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
REPO_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_MERGED_DIR = os.path.join(REPO_DIR, "data", "07_merged_fp_jsons")
DEFAULT_OUT_DIR = os.path.join(REPO_DIR, "data", "08_csvs")


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        if USE_UJSON:
            return _ujson.load(handle)
        return json.load(handle)


def _safe_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        return float(x)
    except Exception:
        return None


def extract_from_file(file_path: str, models: List[str]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (per_model_rows, mace_rows, initial_step_rows, final_step_rows) extracted from one merged JSON file.

    - `initial_step_rows` contains only static predictions from the first step of each surface.
    - `final_step_rows` contains only static predictions from the last step of each surface.
    - `mace_rows` is relaxation-focused and only stores mace-omat relaxed residuals.
    """
    per_model_rows: List[Dict[str, Any]] = []
    mace_rows: List[Dict[str, Any]] = []
    initial_step_rows: List[Dict[str, Any]] = []
    final_step_rows: List[Dict[str, Any]] = []

    data = load_json(file_path)
    for composition, comp_data in data.items():
        if not isinstance(comp_data, dict):
            continue

        for mpid, mpid_data in comp_data.items():
            if mpid == "metadata" or not isinstance(mpid_data, dict):
                continue

            slabs = mpid_data.get("slabs", {})
            if not isinstance(slabs, dict):
                continue

            # grab possible mace-omat bulk/slab residuals at mpid level for correlation
            bulk_block = mpid_data.get("bulk", {}) if isinstance(mpid_data.get("bulk", {}), dict) else {}

            for miller, miller_data in slabs.items():
                if not isinstance(miller_data, dict):
                    continue

                for termination, term_data in miller_data.items():
                    if not isinstance(term_data, dict):
                        continue

                    static_section = term_data.get("static", {}) if isinstance(term_data.get("static", {}), dict) else {}
                    relaxed_section = term_data.get("relaxed", {}) if isinstance(term_data.get("relaxed", {}), dict) else {}

                    # collect step keys (numeric) from static and relaxed blocks
                    step_keys = set()
                    for k in static_section.keys():
                        try:
                            int(k)
                            step_keys.add(k)
                        except Exception:
                            pass
                    # relaxed structure is {section: {model: {step: payload}}}
                    for section in ("from_initial", "from_final"):
                        sec = relaxed_section.get(section, {})
                        if isinstance(sec, dict):
                            for model_name, model_steps in sec.items():
                                if isinstance(model_steps, dict):
                                    for k in model_steps.keys():
                                        try:
                                            int(k)
                                            step_keys.add(k)
                                        except Exception:
                                            pass

                    # Determine initial and final steps for this surface (if any)
                    sorted_steps = sorted([int(s) for s in step_keys])
                    initial_step = str(sorted_steps[0]) if sorted_steps else None
                    final_step = str(sorted_steps[-1]) if sorted_steps else None

                    for step_key in sorted(step_keys, key=lambda s: int(s)):
                        sample_id = f"{composition}_{mpid}_{miller}_{termination}_{step_key}"

                        # DFT surface energy comes from static_section[step_key]['dft'] if present
                        dft_surface = None
                        static_step = static_section.get(step_key, {}) if isinstance(static_section.get(step_key, {}), dict) else {}
                        dft_surface = _safe_float(static_step.get("dft", {}).get("surface_energy") if isinstance(static_step.get("dft", {}), dict) else None)

                        # For each model, extract model_surface_energy and residuals for sample_type
                        for model in models:
                            # STATIC
                            static_payload = static_step.get(model) if isinstance(static_step.get(model), dict) else None
                            if static_payload and (static_payload.get("surface_energy") is not None or static_payload.get("surface_energy_residual") is not None):
                                model_surface = _safe_float(static_payload.get("surface_energy"))
                                residual = _safe_float(static_payload.get("surface_energy_residual"))
                                per_model_rows.append({
                                    "sample_id": sample_id,
                                    "composition": composition,
                                    "mpid": mpid,
                                    "miller": miller,
                                    "termination": termination,
                                    "step": int(step_key),
                                    "model": model,
                                    "sample_type": "static",
                                    "model_surface_energy": model_surface,
                                    "dft_surface_energy": dft_surface,
                                    "surface_energy_residual": residual,
                                    "notes": "",
                                })
                                # If this step is the initial/static first step, record for initial-step CSV
                                if initial_step is not None and str(step_key) == initial_step:
                                    initial_step_rows.append({
                                        "sample_id": sample_id,
                                        "composition": composition,
                                        "mpid": mpid,
                                        "miller": miller,
                                        "termination": termination,
                                        "step": int(step_key),
                                        "model": model,
                                        "sample_type": "static",
                                        "model_surface_energy": model_surface,
                                        "dft_surface_energy": dft_surface,
                                        "surface_energy_residual": residual,
                                        "notes": "",
                                    })
                                # If this step is the final/static last step, record for final-step CSV
                                if final_step is not None and str(step_key) == final_step:
                                    final_step_rows.append({
                                        "sample_id": sample_id,
                                        "composition": composition,
                                        "mpid": mpid,
                                        "miller": miller,
                                        "termination": termination,
                                        "step": int(step_key),
                                        "model": model,
                                        "sample_type": "static",
                                        "model_surface_energy": model_surface,
                                        "dft_surface_energy": dft_surface,
                                        "surface_energy_residual": residual,
                                        "notes": "",
                                    })

                            # RELAXED: from_initial and from_final stored under relaxed_section[section][model][step]
                            for section in ("from_initial", "from_final"):
                                section_block = relaxed_section.get(section, {})
                                if not isinstance(section_block, dict):
                                    continue
                                model_block = section_block.get(model, {}) if isinstance(section_block.get(model, {}), dict) else {}
                                model_entry = model_block.get(step_key) if isinstance(model_block.get(step_key), dict) else None
                                if model_entry and (model_entry.get("surface_energy") is not None or model_entry.get("surface_energy_residual") is not None):
                                    model_surface = _safe_float(model_entry.get("surface_energy"))
                                    residual = _safe_float(model_entry.get("surface_energy_residual"))
                                    per_model_rows.append({
                                        "sample_id": sample_id,
                                        "composition": composition,
                                        "mpid": mpid,
                                        "miller": miller,
                                        "termination": termination,
                                        "step": int(step_key),
                                        "model": model,
                                        "sample_type": "relax_init" if section == "from_initial" else "relax_final",
                                        "model_surface_energy": model_surface,
                                        "dft_surface_energy": dft_surface,
                                        "surface_energy_residual": residual,
                                        "notes": "",
                                    })

                            # Correlation row: capture the mace-omat residuals from their native branches.
                            # The row is step-tagged, but the static and bulk values come from the surface-level
                            # static/relaxed blocks for the same slab.
                            mace_static_res = None
                            mace_relax_init_res = None
                            mace_relax_final_res = None
                            mace_bulk_res = None
                            mace_slab_res = None

                            if final_step is not None:
                                static_last_step = static_section.get(final_step, {}) if isinstance(static_section.get(final_step, {}), dict) else {}
                                mace_static_block = static_last_step.get("mace-omat", {}) if isinstance(static_last_step.get("mace-omat", {}), dict) else {}
                                mace_static_res = _safe_float(mace_static_block.get("surface_energy_residual"))

                            mace_bulk_block = bulk_block.get("mace-omat") if isinstance(bulk_block.get("mace-omat"), dict) else None
                            if isinstance(mace_bulk_block, dict):
                                relaxed_bulk = mace_bulk_block.get("relaxed")
                                if isinstance(relaxed_bulk, dict):
                                    mace_bulk_res = _safe_float(relaxed_bulk.get("bulk_energy_residual"))

                            mace_init_section = relaxed_section.get("from_initial", {})
                            if isinstance(mace_init_section, dict):
                                mace_init_model = mace_init_section.get("mace-omat", {})
                                if isinstance(mace_init_model, dict):
                                    mace_init_entry = mace_init_model.get(step_key, {})
                                    if isinstance(mace_init_entry, dict):
                                        mace_relax_init_res = _safe_float(mace_init_entry.get("surface_energy_residual"))
                                        mace_slab_res = _safe_float(mace_init_entry.get("slab_energy_residual"))

                            mace_final_section = relaxed_section.get("from_final", {})
                            if isinstance(mace_final_section, dict):
                                mace_final_model = mace_final_section.get("mace-omat", {})
                                if isinstance(mace_final_model, dict):
                                    mace_final_entry = mace_final_model.get(step_key, {})
                                    if isinstance(mace_final_entry, dict):
                                        mace_relax_final_res = _safe_float(mace_final_entry.get("surface_energy_residual"))

                            if any(v is not None for v in (mace_static_res, mace_relax_init_res, mace_relax_final_res, mace_bulk_res, mace_slab_res)):
                                mace_rows.append({
                                    "sample_id": sample_id,
                                    "composition": composition,
                                    "mpid": mpid,
                                    "miller": miller,
                                    "termination": termination,
                                    "step": int(step_key),
                                    "mace_static_residual": mace_static_res,
                                    "mace_relax_init_residual": mace_relax_init_res,
                                    "mace_relax_final_residual": mace_relax_final_res,
                                    "mace_bulk_residual": mace_bulk_res,
                                    "mace_slab_residual": mace_slab_res,
                                    "notes": "",
                                })

    return per_model_rows, mace_rows, initial_step_rows, final_step_rows


def build_csvs(merged_dir: str, out_dir: str, models: List[str], cores: Optional[int] = None) -> None:
    json_files = sorted(glob.glob(os.path.join(merged_dir, "*.json")))
    if not json_files:
        print("No merged JSON files found")
        return

    os.makedirs(out_dir, exist_ok=True)
    per_model_path = os.path.join(out_dir, "per_model_residuals.csv")
    mace_corr_path = os.path.join(out_dir, "mace_omat_correlation.csv")
    initial_static_path = os.path.join(out_dir, "per_model_residuals_initial_static.csv")
    final_static_path = os.path.join(out_dir, "per_model_residuals_final_static.csv")

    pm_fields = [
        "sample_id",
        "composition",
        "mpid",
        "miller",
        "termination",
        "step",
        "model",
        "sample_type",
        "model_surface_energy",
        "dft_surface_energy",
        "surface_energy_residual",
        "notes",
    ]

    mace_fields = [
        "sample_id",
        "composition",
        "mpid",
        "miller",
        "termination",
        "step",
        "mace_static_residual",
        "mace_relax_init_residual",
        "mace_relax_final_residual",
        "mace_bulk_residual",
        "mace_slab_residual",
        "notes",
    ]

    # prepare CSV writers and stream rows as we get them
    with open(per_model_path, "w", newline="", encoding="utf-8") as pm_f, \
         open(mace_corr_path, "w", newline="", encoding="utf-8") as mc_f, \
         open(initial_static_path, "w", newline="", encoding="utf-8") as init_f, \
         open(final_static_path, "w", newline="", encoding="utf-8") as final_f:
        pm_writer = csv.DictWriter(pm_f, fieldnames=pm_fields)
        mc_writer = csv.DictWriter(mc_f, fieldnames=mace_fields)
        init_writer = csv.DictWriter(init_f, fieldnames=pm_fields)
        final_writer = csv.DictWriter(final_f, fieldnames=pm_fields)
        pm_writer.writeheader()
        mc_writer.writeheader()
        init_writer.writeheader()
        final_writer.writeheader()

        # multiprocessing
        if cores is None:
            cores = min(4, max(1, os.cpu_count() or 1))
        cores = max(1, int(cores))

        if cores == 1:
            for path in json_files:
                pm_rows, mace_rows, init_rows, final_rows = extract_from_file(path, models)
                for r in pm_rows:
                    pm_writer.writerow(r)
                for r in mace_rows:
                    mc_writer.writerow(r)
                for r in init_rows:
                    init_writer.writerow(r)
                for r in final_rows:
                    final_writer.writerow(r)
        else:
            with mp.Pool(processes=cores) as pool:
                # map with chunksize=1 for responsiveness
                for pm_rows, mace_rows, init_rows, final_rows in pool.imap_unordered(partial(extract_from_file, models=models), json_files, chunksize=1):
                    for r in pm_rows:
                        pm_writer.writerow(r)
                    for r in mace_rows:
                        mc_writer.writerow(r)
                    for r in init_rows:
                        init_writer.writerow(r)
                    for r in final_rows:
                        final_writer.writerow(r)

    print(f"Wrote per-model residuals to: {per_model_path}")
    print(f"Wrote mace-omat correlation CSV to: {mace_corr_path}")
    print(f"Wrote per-model initial-step static residuals to: {initial_static_path}")
    print(f"Wrote per-model final-step static residuals to: {final_static_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract FP residuals into CSVs for plotting")
    parser.add_argument("--merged-dir", default=DEFAULT_MERGED_DIR, help="Directory containing merged JSON files")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Directory to write CSV outputs")
    parser.add_argument("--models", nargs="+", default=["mace-omat", "mace-mpa", "mace-mp0"], help="Models to extract")
    parser.add_argument("--cores", type=int, default=None, help="Number of worker processes")
    args = parser.parse_args()

    build_csvs(args.merged_dir, args.out_dir, args.models, cores=args.cores)


if __name__ == "__main__":
    main()