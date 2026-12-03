#!/usr/bin/env python3
"""Step 04: filter the DFT slab trajectories and export the structures evaluated with the FP models.

Filters, in order (defaults are the values used in the paper):
  1. Force convergence (whole trajectory): drop the trajectory if the largest per-atom DFT force on its final frame
     exceeds --fmax-thresh (0.05 eV/A, the OC22 criterion).
  2. Global modified Z score (per step): drop steps with |0.6745 (gamma - median) / MAD| > --z-thresh (5), where the
     median and MAD of the DFT surface energy gamma are taken over all steps of force-converged trajectories.
  3. Rolling median (per step): drop steps whose gamma differs from the median of the 3-step window around them
     (after step 2) by more than --local-thresh (0.05 eV/A^2).
  4. Final frame: drop the whole trajectory if its final frame was removed, so every exported final structure is a
     force-converged frame.

Input:  data/03_merged_dft_jsons/
Output: data/04_filtered_dft_jsons/  (input JSONs with only the surviving steps, slabs and mp-ids)
        data/04_strucs/slab_strucs_{initial,final,all}.json, bulk_strucs.json  (FP model inputs, step 06)
        data/04_strucs/removed_slabs.json  (thresholds, counts, and every removed slab with the stage that removed it)
"""

import argparse
import functools
import glob
import multiprocessing as mp
import os
from typing import List, Tuple

import numpy as np
import ujson
from tqdm import tqdm

print = functools.partial(print, flush=True)

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
IN_DIR = os.path.join(REPO_DIR, "data", "03_merged_dft_jsons")
OUT_JSON_DIR = os.path.join(REPO_DIR, "data", "04_filtered_dft_jsons")
OUT_STRUC_DIR = os.path.join(REPO_DIR, "data", "04_strucs")

OUT_INITIAL = os.path.join(OUT_STRUC_DIR, "slab_strucs_initial.json")
OUT_FINAL = os.path.join(OUT_STRUC_DIR, "slab_strucs_final.json")
OUT_ALL = os.path.join(OUT_STRUC_DIR, "slab_strucs_all.json")
OUT_BULK = os.path.join(OUT_STRUC_DIR, "bulk_strucs.json")
OUT_REMOVED = os.path.join(OUT_STRUC_DIR, "removed_slabs.json")

# Globals for passing thresholds to multiprocessing cleanly
GLOBAL_THRESHOLDS = {}

def init_worker(thresholds):
    global GLOBAL_THRESHOLDS
    GLOBAL_THRESHOLDS = thresholds

def final_step_fmax(t_data: dict):
    """Max per-atom force magnitude (eV/A) on the true final frame of a trajectory."""
    idx = [int(k) for k in t_data.keys() if k.lstrip("-").isdigit()]
    if not idx:
        return None
    forces = t_data[str(max(idx))].get("dft", {}).get("forces")
    if forces is None or len(forces) == 0:
        return None
    return float(np.linalg.norm(np.asarray(forces, dtype=float), axis=1).max())

def is_force_converged(t_data: dict, fmax_thresh: float) -> bool:
    fmax = final_step_fmax(t_data)
    return fmax is not None and fmax <= fmax_thresh

def extract_surface_energies(file_path: str, fmax_thresh: float) -> List[float]:
    """Pass 1 worker: returns all valid surface energies from force-converged trajectories."""
    energies = []
    with open(file_path, "r", encoding="utf-8") as f:
        data = ujson.load(f)
    for comp, comp_data in data.items():
        for mpid, mpid_data in comp_data.items():
            for miller, m_data in mpid_data.get("slabs", {}).items():
                for term, t_data in m_data.items():
                    if not is_force_converged(t_data, fmax_thresh):
                        continue
                    for step, s_data in t_data.items():
                        se = s_data.get("dft", {}).get("surface_energy")
                        if se is not None:
                            energies.append(se)
    return energies

def process_file_worker(file_path: str) -> Tuple[bool, str, dict, dict, dict, dict, dict, list]:
    """
    Pass 2 worker:
      - Applies Force Convergence filter (final frame; removes the entire trajectory)
      - Applies Global Z-score filter (per step)
      - Applies Rolling Median SCF filter (per step)
      - Removes the entire trajectory if its final frame did not survive
      - Collects surviving structures (initial, final, all, bulk)
      - Writes pruned JSON file
    """
    filename = os.path.basename(file_path)
    out_path = os.path.join(OUT_JSON_DIR, filename)

    global_median = GLOBAL_THRESHOLDS["median"]
    global_mad = GLOBAL_THRESHOLDS["mad"]
    z_thresh = GLOBAL_THRESHOLDS["z_thresh"]
    local_thresh = GLOBAL_THRESHOLDS["local_thresh"]
    fmax_thresh = GLOBAL_THRESHOLDS["fmax_thresh"]

    initial_strucs = {}
    final_strucs = {}
    all_strucs = {}
    bulk_strucs = {}
    removed_slabs = []

    stats = {
        "total_steps": 0,
        "removed_force": 0,
        "removed_global": 0,
        "removed_local": 0,
        "removed_final_dropped": 0,
        "surviving_steps": 0,
        "total_slabs": 0,
        "slabs_removed_force": 0,
        "slabs_removed_global": 0,
        "slabs_removed_local": 0,
        "slabs_removed_final_dropped": 0,
        "surviving_slabs": 0,
    }

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = ujson.load(f)

        comps_to_delete = []
        for comp, comp_data in data.items():
            mpids_to_delete = []
            for mpid, mpid_data in comp_data.items():
                # We only keep bulk structure if there is at least one surviving slab
                has_surviving_slabs = False

                slabs = mpid_data.get("slabs", {})
                millers_to_delete = []
                for miller, m_data in slabs.items():
                    terms_to_delete = []
                    for term, t_data in m_data.items():

                        # 1. Format trajectory steps
                        all_idx = []
                        valid_steps = []
                        for step_str, s_data in t_data.items():
                            try:
                                idx_int = int(step_str)
                            except ValueError:
                                continue
                            all_idx.append(idx_int)
                            se = s_data.get("dft", {}).get("surface_energy")
                            if se is not None:
                                valid_steps.append((idx_int, step_str, se, s_data))

                        stats["total_steps"] += len(valid_steps)
                        stats["total_slabs"] += 1
                        valid_steps.sort(key=lambda x: x[0])
                        final_str = str(max(all_idx)) if all_idx else None
                        removed_stage = None
                        surviving_local = {}

                        # 2. Force Convergence Filter (entire trajectory)
                        if not is_force_converged(t_data, fmax_thresh):
                            stats["removed_force"] += len(valid_steps)
                            removed_stage = "force"
                        else:
                            # 3. Global Z-Score Filter
                            surviving_global = []
                            for idx_int, step_str, se, s_data in valid_steps:
                                # Avoid divide-by-zero
                                z = 0.6745 * (se - global_median) / global_mad if global_mad != 0 else 0
                                if abs(z) <= z_thresh:
                                    surviving_global.append((idx_int, step_str, se, s_data))
                                else:
                                    stats["removed_global"] += 1

                            # 4. Local Rolling Median Filter (SCF Check)
                            N = len(surviving_global)
                            for i in range(N):
                                idx_int, step_str, se, s_data = surviving_global[i]

                                # Window of [i-1, i, i+1] where possible
                                window_se = [surviving_global[j][2] for j in range(max(0, i-1), min(N, i+2))]
                                local_med = float(np.median(window_se))

                                if abs(se - local_med) <= local_thresh:
                                    surviving_local[step_str] = s_data
                                else:
                                    stats["removed_local"] += 1

                            # 5. Drop trajectory if the (force-converged) final frame was removed,
                            #    so the exported final structure is never an unconverged frame
                            if not surviving_global:
                                removed_stage = "global"
                            elif not surviving_local:
                                removed_stage = "local"
                            elif final_str not in surviving_local:
                                stats["removed_final_dropped"] += len(surviving_local)
                                surviving_local = {}
                                removed_stage = "final_dropped"

                        stats["surviving_steps"] += len(surviving_local)

                        # Update the trajectory with ONLY surviving steps
                        t_data.clear()
                        t_data.update(surviving_local)

                        if not surviving_local:
                            terms_to_delete.append(term)
                            stats[f"slabs_removed_{removed_stage}"] += 1
                            removed_slabs.append({"comp": comp, "mpid": mpid, "miller": miller,
                                                  "term": term, "stage": removed_stage})
                        else:
                            has_surviving_slabs = True
                            stats["surviving_slabs"] += 1
                            # Extract step geometries
                            sorted_keys = sorted(surviving_local.keys(), key=lambda x: int(x))
                            init_key = sorted_keys[0]
                            final_key = sorted_keys[-1]

                            init_struct = surviving_local[init_key].get("dft", {}).get("structure")
                            final_struct = surviving_local[final_key].get("dft", {}).get("structure")

                            if init_struct:
                                if comp not in initial_strucs: initial_strucs[comp] = {}
                                if mpid not in initial_strucs[comp]: initial_strucs[comp][mpid] = {}
                                if miller not in initial_strucs[comp][mpid]: initial_strucs[comp][mpid][miller] = {}
                                initial_strucs[comp][mpid][miller][term] = init_struct

                            if final_struct:
                                if comp not in final_strucs: final_strucs[comp] = {}
                                if mpid not in final_strucs[comp]: final_strucs[comp][mpid] = {}
                                if miller not in final_strucs[comp][mpid]: final_strucs[comp][mpid][miller] = {}
                                final_strucs[comp][mpid][miller][term] = final_struct

                            for s_key in sorted_keys:
                                s_struct = surviving_local[s_key].get("dft", {}).get("structure")
                                if s_struct:
                                    if comp not in all_strucs: all_strucs[comp] = {}
                                    if mpid not in all_strucs[comp]: all_strucs[comp][mpid] = {}
                                    if miller not in all_strucs[comp][mpid]: all_strucs[comp][mpid][miller] = {}
                                    if term not in all_strucs[comp][mpid][miller]: all_strucs[comp][mpid][miller][term] = {}
                                    all_strucs[comp][mpid][miller][term][s_key] = s_struct

                    for term in terms_to_delete:
                        del m_data[term]
                    if not m_data:
                        millers_to_delete.append(miller)

                for miller in millers_to_delete:
                    del slabs[miller]

                # Extract valid bulk structure
                if has_surviving_slabs:
                    bulk_struct = mpid_data.get("bulk", {}).get("dft", {}).get("structure")
                    if bulk_struct:
                        if comp not in bulk_strucs: bulk_strucs[comp] = {}
                        bulk_strucs[comp][mpid] = bulk_struct
                else:
                    mpids_to_delete.append(mpid)

            for mpid in mpids_to_delete:
                del comp_data[mpid]

            if not comp_data:
                comps_to_delete.append(comp)

        for comp in comps_to_delete:
            del data[comp]

        # Write clean data out natively
        with open(out_path, "w", encoding="utf-8") as fw:
            ujson.dump(data, fw, indent=2, ensure_ascii=False)

        return True, filename, initial_strucs, final_strucs, all_strucs, bulk_strucs, stats, removed_slabs

    except Exception as e:
        return False, f"{filename}: {type(e).__name__}: {e}", {}, {}, {}, {}, {}, []

def merge_nested_dict(d: dict, u: dict) -> dict:
    for k, v in u.items():
        if isinstance(v, dict):
            d[k] = merge_nested_dict(d.get(k, {}), v)
        else:
            d[k] = v
    return d

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fmax-thresh", type=float, default=0.05, help="Max per-atom force (eV/A) on the final frame for a converged trajectory (OC22: 0.05)")
    parser.add_argument("--z-thresh", type=float, default=5.0, help="modified Z-score threshold for the global filter")
    parser.add_argument("--local-thresh", type=float, default=0.05, help="surface-energy deviation (eV/A^2) from the 3-step rolling median")
    parser.add_argument("--in-dir", type=str, default=IN_DIR)
    parser.add_argument("--cores", type=int, default=None)
    args = parser.parse_args()

    os.makedirs(OUT_JSON_DIR, exist_ok=True)
    os.makedirs(OUT_STRUC_DIR, exist_ok=True)

    input_files = sorted(glob.glob(os.path.join(args.in_dir, "*.json")))
    if not input_files:
        raise SystemExit(f"No JSON files found in {args.in_dir}")

    n_processes = args.cores if args.cores is not None else min(mp.cpu_count(), len(input_files))

    print("=" * 60)
    print("STEP 04: OUTLIER FILTERING & STRUCTURE EXTRACTION")
    print(f"Files: {len(input_files)} | Cores: {n_processes}")
    print(f"Force Fmax Thresh: {args.fmax_thresh} | Global Z-Thresh: {args.z_thresh} | Local SCF Thresh: {args.local_thresh}")
    print("=" * 60)

    # ---------------------------------------------------------
    # PASS 1: Read surface energies of force-converged trajectories to compute global stats
    # ---------------------------------------------------------
    print("\n--- PASS 1: Computing Global Surface Energy Statistics (force-converged slabs) ---")
    all_energies = []
    worker = functools.partial(extract_surface_energies, fmax_thresh=args.fmax_thresh)
    with mp.Pool(processes=n_processes) as pool:
        for energies in tqdm(pool.imap_unordered(worker, input_files), total=len(input_files)):
            all_energies.extend(energies)

    if not all_energies:
        raise SystemExit("No surface energies found; check the step 03 outputs")

    all_energies = np.array(all_energies)
    global_median = float(np.median(all_energies))
    global_mad = float(np.median(np.abs(all_energies - global_median)))

    print(f"Steps in Force-Converged Slabs: {len(all_energies):,}")
    print(f"Global Median Surface Energy: {global_median:.4f} eV/A^2")
    print(f"Global MAD: {global_mad:.4f} eV/A^2")

    thresholds = {
        "median": global_median,
        "mad": global_mad,
        "z_thresh": args.z_thresh,
        "local_thresh": args.local_thresh,
        "fmax_thresh": args.fmax_thresh,
    }

    # ---------------------------------------------------------
    # PASS 2: Apply Filters & Extract Target Geometries
    # ---------------------------------------------------------
    print("\n--- PASS 2: Applying Filters and Extracting Structures ---")

    total_initial = {}
    total_final = {}
    total_all = {}
    total_bulk = {}
    total_removed = []

    agg_stats = {}

    success_cnt = 0
    failed = []
    with mp.Pool(processes=n_processes, initializer=init_worker, initargs=(thresholds,)) as pool:
        for ok, fname, init_d, fin_d, all_d, bulk_d, stats, removed in tqdm(pool.imap_unordered(process_file_worker, input_files), total=len(input_files)):
            if ok:
                success_cnt += 1
                merge_nested_dict(total_initial, init_d)
                merge_nested_dict(total_final, fin_d)
                merge_nested_dict(total_all, all_d)
                merge_nested_dict(total_bulk, bulk_d)
                total_removed.extend(removed)

                # Aggregate stats
                for k, v in stats.items():
                    agg_stats[k] = agg_stats.get(k, 0) + v
            else:
                failed.append(fname)
                tqdm.write(f"Failed to process {fname}")

    if failed:
        raise SystemExit(f"{len(failed)} files failed; no structures exported")

    print("\n--- FILTERING SUMMARY ---")
    print(f"Original Processed Steps     : {agg_stats['total_steps']:,}")
    print(f"Removed by Force Filter      : {agg_stats['removed_force']:,}")
    print(f"Removed by Global Filter     : {agg_stats['removed_global']:,}")
    print(f"Removed by Local Filter      : {agg_stats['removed_local']:,}")
    print(f"Removed, Final Frame Dropped : {agg_stats['removed_final_dropped']:,}")
    print(f"Surviving Clean Steps        : {agg_stats['surviving_steps']:,}")
    print(f"\nOriginal Slabs               : {agg_stats['total_slabs']:,}")
    print(f"Slabs Removed (Force)        : {agg_stats['slabs_removed_force']:,}")
    print(f"Slabs Removed (Global)       : {agg_stats['slabs_removed_global']:,}")
    print(f"Slabs Removed (Local)        : {agg_stats['slabs_removed_local']:,}")
    print(f"Slabs Removed (Final Dropped): {agg_stats['slabs_removed_final_dropped']:,}")
    print(f"Surviving Slabs              : {agg_stats['surviving_slabs']:,}")

    # ---------------------------------------------------------
    # WRITE EXPORTED ML STRUCTURES
    # ---------------------------------------------------------
    print("\n--- Exporting Validated ML Structure Inputs ---")

    exports = [
        ("Initial Slab Geometries", OUT_INITIAL, total_initial),
        ("Final Slab Geometries", OUT_FINAL, total_final),
        ("All Slab Geometries", OUT_ALL, total_all),
        ("Matched Bulk Geometries", OUT_BULK, total_bulk),
        ("Removed Slab Records", OUT_REMOVED, {"thresholds": thresholds, "stats": agg_stats, "removed": total_removed}),
    ]

    for name, outpath, data in exports:
        print(f"Writing {name} -> {outpath}")
        with open(outpath, "w", encoding="utf-8") as f:
            ujson.dump(data, f, indent=2, ensure_ascii=False)

    print(f"\nStep 04 complete. Successfully processed {success_cnt}/{len(input_files)} files.")

if __name__ == "__main__":
    main()
