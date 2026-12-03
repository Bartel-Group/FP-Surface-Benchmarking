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

from tqdm import tqdm

print = functools.partial(print, flush=True)

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data")
INPUT_DIR = os.path.join(DATA_DIR, "7_merged_fp_jsons")
OUTPUT_DIR = os.path.join(DATA_DIR, "10_intersection_phase_diagrams")

SLOPE_KEY = "excess_surface_oxygen_density"
INTERCEPT_KEY = "cleavage_energy"
DEFAULT_MODELS = ["mace-omat", "mace-mpa", "mace-mp0"]
FP_RELAX_KEY = "from_initial"
DFT_KEY = "dft"

SLOPE_TOL = 1e-3

# Note: surface residual cropping/filter thresholds removed — include all slabs

# Global context for worker processes
GLOBAL_CONTEXT: Dict[str, Any] = {}


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        if USE_UJSON:
            return ujson.load(handle)
        return json.load(handle)


def dump_json(path: str, payload: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        if USE_UJSON:
            ujson.dump(payload, handle, indent=2, ensure_ascii=False)
        else:
            json.dump(payload, handle, indent=2, ensure_ascii=False)


def build_residual_index(csv_path: str) -> Dict[str, Dict[str, float]]:
    """Load surface energy residuals CSV and build per-model lookup by slab ID.
    
    Returns: {model: {slab_id: residual_value}}
    where slab_id = f"{composition}_{mpid}_{miller}_{termination}"
    """
    try:
        import pandas as pd
    except ImportError:
        print(f"Warning: pandas not available, skipping residual filtering")
        return {}
    
    if not os.path.exists(csv_path):
        print(f"Warning: Residuals CSV not found at {csv_path}, skipping filtering")
        return {}
    
    df = pd.read_csv(csv_path)
    
    residual_index = {}
    for model in DEFAULT_MODELS:
        residual_index[model] = {}
    
    for _, row in df.iterrows():
        model = row.get("model")
        if model not in residual_index:
            continue
        
        composition = row.get("composition")
        mpid = row.get("mpid")
        miller = row.get("miller")
        termination = row.get("termination")
        residual = row.get("surface_energy_residual")
        
        if None in [composition, mpid, miller, termination, residual]:
            continue
        
        slab_id = f"{composition}_{mpid}_{miller}_{termination}"
        residual_index[model][slab_id] = abs(float(residual))
    
    total_entries = sum(len(v) for v in residual_index.values())
    print(f"Loaded {total_entries} residual entries from {csv_path}")
    
    return residual_index


def extract_terms(entry: Optional[Dict[str, Any]]) -> Optional[Dict[str, float]]:
    if not isinstance(entry, dict):
        return None
    slope = entry.get(SLOPE_KEY)
    intercept = entry.get(INTERCEPT_KEY)
    if slope is None or intercept is None:
        return None
    try:
        return {SLOPE_KEY: float(slope), INTERCEPT_KEY: float(intercept)}
    except (TypeError, ValueError):
        return None


def last_numeric_step(step_container: Dict[str, Any]) -> Optional[str]:
    numeric_steps: List[str] = []
    for step_key, step_value in step_container.items():
        if not str(step_key).isdigit():
            continue
        if isinstance(step_value, dict) and DFT_KEY in step_value:
            numeric_steps.append(str(step_key))
    if not numeric_steps:
        return None
    return max(numeric_steps, key=lambda value: int(value))


def get_relaxed_fp_entry(term_data: Dict[str, Any], model: str) -> Optional[Dict[str, float]]:
    relaxed = term_data.get("relaxed", {})
    if not isinstance(relaxed, dict):
        return None
    from_initial = relaxed.get(FP_RELAX_KEY, {})
    if not isinstance(from_initial, dict):
        return None
    model_block = from_initial.get(model, {})
    if not isinstance(model_block, dict):
        return None
    numeric_keys = [key for key in model_block.keys() if str(key).isdigit()]
    if not numeric_keys:
        return None
    first_key = min(numeric_keys, key=lambda value: int(value))
    return extract_terms(model_block.get(first_key, {}))


def get_last_dft_entry(term_data: Dict[str, Any]) -> Optional[Dict[str, float]]:
    static_block = term_data.get("static", {})
    if not isinstance(static_block, dict):
        return None
    step_key = last_numeric_step(static_block)
    if step_key is None:
        return None
    return extract_terms(static_block.get(step_key, {}).get(DFT_KEY))


def intersection_mu(left: Dict[str, float], right: Dict[str, float]) -> Optional[float]:
    slope_delta = left[SLOPE_KEY] - right[SLOPE_KEY]
    if abs(slope_delta) <= SLOPE_TOL:
        return None
    return (right[INTERCEPT_KEY] - left[INTERCEPT_KEY]) / slope_delta


def normalize_pair_id(slab_a: Dict[str, str], slab_b: Dict[str, str]) -> str:
    left = f"{slab_a['miller']}_{slab_a['termination']}"
    right = f"{slab_b['miller']}_{slab_b['termination']}"
    if left <= right:
        return f"{left}__{right}"
    return f"{right}__{left}"


def collect_valid_slabs(mpid_data: Dict[str, Any], model: str, composition: str, mpid: str, residual_index: Dict[str, Dict[str, float]]) -> List[Dict[str, Any]]:
    slabs = mpid_data.get("slabs", {})
    if not isinstance(slabs, dict):
        return []

    valid_slabs: List[Dict[str, Any]] = []
    model_residuals = residual_index.get(model, {})
    
    for miller, miller_data in slabs.items():
        if not isinstance(miller_data, dict):
            continue
        for termination, term_data in miller_data.items():
            if not isinstance(term_data, dict):
                continue

            dft_entry = get_last_dft_entry(term_data)
            fp_entry = get_relaxed_fp_entry(term_data, model)
            if dft_entry is None or fp_entry is None:
                continue

            # No residual-based filtering: include all slabs with valid DFT and FP terms
            valid_slabs.append(
                {
                    "miller": str(miller),
                    "termination": str(termination),
                    "dft": dft_entry,
                    "fp": fp_entry,
                }
            )

    return valid_slabs


def filter_slabs_by_lowest_energy_per_slope(slabs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Filter slabs to keep only the lowest energy (intercept) line for each slope group.
    
    Slabs are grouped by DFT slope (within SLOPE_TOL). For each slope group,
    only the slab with the lowest DFT intercept (cleavage_energy) is retained.
    This is more physically meaningful than comparing all parallel lines.
    
    Returns: filtered list of slabs
    """
    if len(slabs) <= 1:
        return slabs
    
    # Group slabs by DFT slope
    slope_groups: Dict[int, List[Dict[str, Any]]] = {}
    
    for slab in slabs:
        dft_slope = slab["dft"][SLOPE_KEY]
        
        # Find which existing group this slab belongs to
        found_group = False
        for group_id, group_slabs in slope_groups.items():
            if abs(dft_slope - group_slabs[0]["dft"][SLOPE_KEY]) <= SLOPE_TOL:
                group_slabs.append(slab)
                found_group = True
                break
        
        if not found_group:
            # Create new slope group
            group_id = len(slope_groups)
            slope_groups[group_id] = [slab]
    
    # For each slope group, keep only the lowest energy (intercept) slab
    filtered_slabs: List[Dict[str, Any]] = []
    for group_slabs in slope_groups.values():
        # Sort by intercept (lower is lower energy) and take the first
        lowest_energy_slab = min(group_slabs, key=lambda s: s["dft"][INTERCEPT_KEY])
        filtered_slabs.append(lowest_energy_slab)
    
    return filtered_slabs


def build_pair_records(slabs: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    pair_records: List[Dict[str, Any]] = []
    stats = {"pairs_total": 0, "pairs_parallel": 0, "pairs_valid": 0, "slabs_before_filter": len(slabs)}

    # Filter slabs to keep only lowest energy per slope
    filtered_slabs = filter_slabs_by_lowest_energy_per_slope(slabs)
    stats["slabs_after_filter"] = len(filtered_slabs)

    for i in range(len(filtered_slabs)):
        for j in range(i + 1, len(filtered_slabs)):
            left = filtered_slabs[i]
            right = filtered_slabs[j]
            stats["pairs_total"] += 1

            dft_mu = intersection_mu(left["dft"], right["dft"])
            fp_mu = intersection_mu(left["fp"], right["fp"])
            if dft_mu is None or fp_mu is None:
                stats["pairs_parallel"] += 1
                pair_records.append(
                    {
                        "pair_id": normalize_pair_id(left, right),
                        "slab_1": {"miller": left["miller"], "termination": left["termination"]},
                        "slab_2": {"miller": right["miller"], "termination": right["termination"]},
                        "dft_mu_o_ev": dft_mu,
                        "fp_mu_o_ev": fp_mu,
                        "residual_mu_o_ev": None,
                        "parallel_warning": True,
                    }
                )
                continue

            stats["pairs_valid"] += 1
            pair_records.append(
                {
                    "pair_id": normalize_pair_id(left, right),
                    "slab_1": {"miller": left["miller"], "termination": left["termination"]},
                    "slab_2": {"miller": right["miller"], "termination": right["termination"]},
                    "dft_mu_o_ev": dft_mu,
                    "fp_mu_o_ev": fp_mu,
                    "residual_mu_o_ev": fp_mu - dft_mu,
                    "parallel_warning": False,
                }
            )

    pair_records.sort(key=lambda record: record["pair_id"])
    return pair_records, stats


def process_composition_file_for_model(file_path: str, model: str, residual_index: Dict[str, Dict[str, float]]) -> Tuple[str, Dict[str, Any]]:
    data = load_json(file_path)
    if not isinstance(data, dict) or not data:
        return os.path.basename(file_path), {}

    output: Dict[str, Any] = {}
    for composition, comp_data in data.items():
        if not isinstance(comp_data, dict):
            continue

        comp_output: Dict[str, Any] = {}
        for mpid, mpid_data in comp_data.items():
            if mpid == "metadata" or not isinstance(mpid_data, dict):
                continue

            slabs = collect_valid_slabs(mpid_data, model, composition, mpid, residual_index)
            pair_records, stats = build_pair_records(slabs)
            comp_output[mpid] = {
                "n_valid_slabs": len(slabs),
                "n_pairs_total": stats["pairs_total"],
                "n_pairs_valid": stats["pairs_valid"],
                "n_pairs_parallel": stats["pairs_parallel"],
                "pairs": pair_records,
            }

        output[composition] = comp_output

    return os.path.basename(file_path), output


def init_worker(context: Dict[str, Any]) -> None:
    """Initialize worker process with shared context."""
    global GLOBAL_CONTEXT
    GLOBAL_CONTEXT.update(context)


def worker_process_file_model(args_tuple: Tuple[str, str]) -> Tuple[bool, str, str, Optional[str]]:
    """Process a single (file_path, model) pair.
    
    Returns: (success, file_path, model, error_msg or None)
    """
    file_path, model = args_tuple
    output_dir = GLOBAL_CONTEXT["output_dir"]
    residual_index = GLOBAL_CONTEXT.get("residual_index", {})
    
    try:
        filename, payload = process_composition_file_for_model(file_path, model, residual_index)
        model_out_dir = os.path.join(output_dir, model)
        os.makedirs(model_out_dir, exist_ok=True)
        out_path = os.path.join(model_out_dir, filename)
        dump_json(out_path, payload)
        return True, file_path, model, None
    except Exception as e:
        return False, file_path, model, str(e)


def old_main() -> None:
    parser = argparse.ArgumentParser(description="Compute phase 7 oxygen chemical potential intersections")
    parser.add_argument(
        "--input-dir",
        default=INPUT_DIR,
        help="Directory containing merged phase 5 JSONs",
    )
    parser.add_argument(
        "--output-dir",
        default=OUTPUT_DIR,
        help="Directory to write phase 7 JSONs",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    input_paths = sorted(glob.glob(os.path.join(args.input_dir, "*.json")))
    if not input_paths:
        raise FileNotFoundError(f"No JSON files found in {args.input_dir}")

    print(f"Found {len(input_paths)} composition JSON files")
    for file_path in tqdm(input_paths, desc="Computing intersections"):
        filename, payload = process_composition_file(file_path)
        out_path = os.path.join(args.output_dir, filename)
        dump_json(out_path, payload)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute phase 7 oxygen chemical potential intersections")
    parser.add_argument(
        "--input-dir",
        default=INPUT_DIR,
        help="Directory containing merged phase 5 JSONs",
    )
    parser.add_argument(
        "--output-dir",
        default=OUTPUT_DIR,
        help="Directory to write phase 7 JSONs",
    )
    parser.add_argument(
        "--models",
        nargs='*',
        default=DEFAULT_MODELS,
        help="Space-separated list of FP models to process (default: mace-omat mace-mpa mace-mp0)",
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

    input_paths = sorted(glob.glob(os.path.join(args.input_dir, "*.json")))
    if not input_paths:
        raise FileNotFoundError(f"No JSON files found in {args.input_dir}")

    print(f"Found {len(input_paths)} composition JSON files")
    print(f"Models: {', '.join(models)}")
    
    # No surface-residual filtering: proceed with empty residual index
    residual_index = {}
    
    # Pre-create output directories
    for model in models:
        model_out_dir = os.path.join(args.output_dir, model)
        os.makedirs(model_out_dir, exist_ok=True)

    # Build work queue: (file_path, model) pairs
    work_queue = [(f, m) for m in models for f in input_paths]
    
    n_processes = args.cores if args.cores is not None else min(mp.cpu_count(), len(work_queue))
    n_processes = max(1, n_processes)
    print(f"Processing {len(work_queue)} (file, model) pairs with {n_processes} cores\n")

    worker_context = {
        "output_dir": args.output_dir,
        "residual_index": residual_index,
    }

    error_count = 0
    with mp.Pool(
        processes=n_processes,
        initializer=init_worker,
        initargs=(worker_context,),
    ) as pool:
        for success, file_path, model, err in tqdm(
            pool.imap_unordered(worker_process_file_model, work_queue),
            total=len(work_queue),
            desc="Computing intersections"
        ):
            if not success:
                error_count += 1
                tqdm.write(f"Error processing {os.path.basename(file_path)} ({model}): {err}")

    if error_count == 0:
        print("\nAll files processed successfully.")
    else:
        print(f"\nCompleted with {error_count} errors.")


if __name__ == "__main__":
    main()