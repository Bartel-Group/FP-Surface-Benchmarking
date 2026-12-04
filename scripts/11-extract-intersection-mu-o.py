"""Extract oxygen chemical potential (mu_o) residuals from intersection phase diagrams.

This script reads computed intersection phase diagrams for each FP model and extracts
the residuals between DFT and FP predictions for oxygen chemical potential (mu_o).

Output: CSV file with columns: model, pair_id, composition, mpid, dft_mu_o_ev, fp_mu_o_ev, residual_mu_o_ev,
and the pair's line differences (slab_1 - slab_2, see step 10) used to bin pairs by slope difference in step 12:
dft_/fp_slope_difference_o_per_a2 and dft_/fp_relative_cleavage_energy_difference_ev_per_a2.
"""
import argparse
import functools
import glob
import json
import os
import multiprocessing as mp
from typing import Any, Dict, List, Optional, Tuple

try:
    import ujson
    USE_UJSON = True
except ImportError:
    USE_UJSON = False

import pandas as pd
from tqdm import tqdm

print = functools.partial(print, flush=True)

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data")
INPUT_DIR = os.path.join(DATA_DIR, "10_intersection_phase_diagrams")
OUTPUT_DIR = os.path.join(DATA_DIR, "11_csvs")

DEFAULT_MODELS = ["mace-omat", "mace-mpa", "mace-mp0"]
LINE_DIFFERENCE_COLUMNS = [
    "dft_slope_difference_o_per_a2",
    "fp_slope_difference_o_per_a2",
    "dft_relative_cleavage_energy_difference_ev_per_a2",
    "fp_relative_cleavage_energy_difference_ev_per_a2",
]

# Global context for worker processes
GLOBAL_CONTEXT: Dict[str, Any] = {}


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        if USE_UJSON:
            return ujson.load(handle)
        return json.load(handle)


def extract_residuals_from_file(file_path: str, model: str) -> List[Dict[str, Any]]:
    """Extract mu_o residuals from a single intersection phase diagram JSON.
    
    Returns list of dicts: {model, pair_id, composition, mpid, dft_mu_o_ev, fp_mu_o_ev, residual_mu_o_ev}
    """
    data = load_json(file_path)
    if not isinstance(data, dict):
        return []

    residuals = []
    
    for composition, comp_data in data.items():
        if not isinstance(comp_data, dict):
            continue
        
        for mpid, mpid_data in comp_data.items():
            if mpid == "metadata" or not isinstance(mpid_data, dict):
                continue
            
            pairs = mpid_data.get("pairs", [])
            if not isinstance(pairs, list):
                continue
            
            for pair in pairs:
                if not isinstance(pair, dict):
                    continue
                
                # Only extract pairs with valid (non-None) residuals
                residual = pair.get("residual_mu_o_ev")
                if residual is None:
                    continue
                
                dft_mu = pair.get("dft_mu_o_ev")
                fp_mu = pair.get("fp_mu_o_ev")
                pair_id = pair.get("pair_id")
                
                if dft_mu is None or fp_mu is None or pair_id is None:
                    continue
                
                residuals.append({
                    "model": model,
                    "pair_id": pair_id,
                    "composition": composition,
                    "mpid": mpid,
                    "dft_mu_o_ev": float(dft_mu),
                    "fp_mu_o_ev": float(fp_mu),
                    "residual_mu_o_ev": float(residual),
                    **{column: float(pair[column]) for column in LINE_DIFFERENCE_COLUMNS},
                })
    
    return residuals


def init_worker(context: Dict[str, Any]) -> None:
    """Initialize worker process with shared context."""
    global GLOBAL_CONTEXT
    GLOBAL_CONTEXT.update(context)


def worker_process_model_file(args_tuple: Tuple[str, str]) -> Tuple[bool, str, str, List[Dict[str, Any]], Optional[str]]:
    """Process a single (model, file_path) pair for residual extraction.
    
    Returns: (success, model, file_path, residuals_list, error_msg or None)
    """
    model, file_path = args_tuple
    
    try:
        residuals = extract_residuals_from_file(file_path, model)
        return True, model, file_path, residuals, None
    except Exception as e:
        return False, model, file_path, [], str(e)


def build_csvs(residuals_by_model: Dict[str, List[Dict[str, Any]]], output_dir: str) -> None:
    """Build and write CSV files from extracted residuals."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Combine all residuals into a single DataFrame
    all_residuals = []
    for model, residuals in residuals_by_model.items():
        all_residuals.extend(residuals)
    
    if not all_residuals:
        print("Warning: No valid residuals found to write.")
        return
    
    df = pd.DataFrame(all_residuals)
    
    # Write combined CSV
    csv_path = os.path.join(output_dir, "intersection_mu_o_residuals.csv")
    df.to_csv(csv_path, index=False)
    print(f"Wrote intersection mu_o residuals to: {csv_path}")
    print(f"  Total residuals: {len(df):,}")
    print(f"  Models: {sorted(df['model'].unique())}")
    print(f"  Per-model counts: {dict(df['model'].value_counts().sort_index())}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract oxygen chemical potential (mu_o) residuals from intersection phase diagrams"
    )
    parser.add_argument(
        "--input-dir",
        default=INPUT_DIR,
        help="Directory containing intersection phase diagram JSONs (per-model subdirs)",
    )
    parser.add_argument(
        "--output-dir",
        default=OUTPUT_DIR,
        help="Directory to write CSV outputs",
    )
    parser.add_argument(
        "--models",
        nargs='*',
        default=DEFAULT_MODELS,
        help="Space-separated list of FP models to extract (default: mace-omat mace-mpa mace-mp0)",
    )
    parser.add_argument(
        "--cores",
        type=int,
        default=None,
        help="Number of worker processes (default: CPU count)",
    )
    args = parser.parse_args()

    models = args.models if args.models else DEFAULT_MODELS
    if not models:
        raise ValueError("No models specified via --models")

    print(f"Models to extract: {', '.join(models)}")
    
    # Collect input files from per-model directories
    work_queue = []
    for model in models:
        model_dir = os.path.join(args.input_dir, model)
        if not os.path.isdir(model_dir):
            print(f"Warning: Model directory not found: {model_dir}")
            continue
        
        file_paths = sorted(glob.glob(os.path.join(model_dir, "*.json")))
        if not file_paths:
            print(f"Warning: No JSON files found in {model_dir}")
            continue
        
        for file_path in file_paths:
            work_queue.append((model, file_path))
    
    if not work_queue:
        raise FileNotFoundError(f"No JSON files found in {args.input_dir}")

    print(f"Found {len(work_queue)} (model, file) pairs to process")
    
    n_processes = args.cores if args.cores is not None else min(mp.cpu_count(), len(work_queue))
    n_processes = max(1, n_processes)
    print(f"Processing with {n_processes} cores\n")

    worker_context = {}

    residuals_by_model = {model: [] for model in models}
    error_count = 0

    with mp.Pool(
        processes=n_processes,
        initializer=init_worker,
        initargs=(worker_context,),
    ) as pool:
        for success, model, file_path, residuals, err in tqdm(
            pool.imap_unordered(worker_process_model_file, work_queue),
            total=len(work_queue),
            desc="Extracting mu_o residuals"
        ):
            if success:
                residuals_by_model[model].extend(residuals)
            else:
                error_count += 1
                tqdm.write(f"Error processing {model}/{os.path.basename(file_path)}: {err}")

    if error_count:
        raise RuntimeError(f"{error_count} (model, file) pairs failed; see the errors above")
    print("\nAll files processed successfully.")

    build_csvs(residuals_by_model, args.output_dir)


if __name__ == "__main__":
    main()
