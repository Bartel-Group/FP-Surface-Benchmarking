import os
import sys
import glob
import json
import argparse
import multiprocessing as mp
from typing import Dict, List, Tuple, Any
from tqdm import tqdm

try:
    import ujson
    USE_UJSON = True
except ImportError:
    USE_UJSON = False

try:
    from pydmclab.core.struc import SlabTools
    from pymatgen.core.structure import Structure
    HAS_SLABTOOLS = True
except ImportError:
    HAS_SLABTOOLS = False

# Force flush for real-time output in HPC logs
import functools
print = functools.partial(print, flush=True)

# --- PATHS ---
SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
DATA_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "data"))
COMPOSITION_DIR = os.path.join(DATA_DIR, "1_composition_jsons_from_trajectories")
OUTPUT_DIR = os.path.join(DATA_DIR, "3_merged_dft_jsons")

DFT_DIR = os.path.join(DATA_DIR, "..", "dft")
DFT_WITH_U = os.path.join(DFT_DIR, "with-u-vals", "data", "results.json")
DFT_WITHOUT_U = os.path.join(DFT_DIR, "without-u-vals", "data", "results.json")

# Used to bypass pickling overhead during multiprocessing
GLOBAL_DFT_DATA = {}

def load_recomputed_bulk_data(json_path: str, functional: str) -> Dict[str, dict]:
    """Loads results.json from bulk relaxation, mapping mp-id -> dft stats."""
    dft_map = {}
    if not os.path.exists(json_path):
        print(f"Warning: Missing DFT result file: {json_path}")
        return dft_map
        
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = ujson.load(f) if USE_UJSON else json.load(f)
            
        for key, v in data.items():
            # Keys are typically "Ag1Co1O2--mp-19178--{mag}--{xc}-{type}"
            mpid = None
            if "--" in key:
                for part in key.split("--"):
                    if part.startswith("mp-"):
                        mpid = part
                        break
            else:
                mpid = key
                
            if not mpid or not mpid.startswith("mp-"):
                continue
                
            structure = v.get("structure", None)
            results = v.get("results", {})
            e_per_at = results.get("E_per_at", None)
            
            # Only use DFT results that converged
            is_converged = results.get("convergence", False)
            if not is_converged:
                continue
            
            if structure is not None and e_per_at is not None:
                dft_map[mpid] = {
                    "structure": structure,
                    "e_per_at": e_per_at,
                    "e_tot": e_per_at * len(structure.get("sites", [])),
                    "functional": functional
                }
    except Exception as e:
        print(f"Error loading {json_path}: {e}")
        
    return dft_map


def init_worker(dft_data):
    """Initializer for multiprocessing pool, binds global unpickled memory reference."""
    global GLOBAL_DFT_DATA
    GLOBAL_DFT_DATA = dft_data


def process_file_worker(file_path: str, out_dir: str) -> Tuple[bool, str, str]:
    """
    Reads a single JSON, injects bulk DFT, calculates SlabTools metrics locally, 
    and writes out the updated copy in a single I/O pass.
    """
    filename = os.path.basename(file_path)
    out_path = os.path.join(out_dir, filename)
    
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = ujson.load(f) if USE_UJSON else json.load(f)
            
        # Iterate over composition and mp-ids
        for comp, comp_data in list(data.items()):
            mpids_to_delete = []
            for mpid, mpid_data in comp_data.items():
                if mpid == "metadata":
                    continue
                    
                b_data = GLOBAL_DFT_DATA.get(mpid)
                if not b_data:
                    mpids_to_delete.append(mpid)
                    continue
                    
                # 1) Inject bulk structural stats
                if "bulk" not in mpid_data:
                    mpid_data["bulk"] = {}
                mpid_data["bulk"]["dft"] = b_data
                
                # 2) Calculate properties for existing slabs inside this phase
                if HAS_SLABTOOLS:
                    bulk_e_per_at = b_data["e_per_at"]
                    bulk_struc_dict = b_data["structure"]
                    bulk_struc_obj = None

                    slabs_dict = mpid_data.get("slabs", {})
                    for miller_idx, miller_data in slabs_dict.items():
                        for term_idx, term_data in miller_data.items():
                            for step_idx, step_data in term_data.items():
                                if "dft" not in step_data:
                                    continue
                                
                                dft_data = step_data["dft"]
                                slab_struc_dict = dft_data.get("structure", None)
                                slab_e_per_at = dft_data.get("e_per_at")
                                
                                if slab_struc_dict is None or slab_e_per_at is None:
                                    continue
                                
                                try:
                                    if bulk_struc_obj is None:
                                        bulk_struc_obj = Structure.from_dict(bulk_struc_dict)
                                        
                                    slab_struc_obj = Structure.from_dict(slab_struc_dict)
                                    
                                    st = SlabTools(
                                        slab_structure=slab_struc_obj,
                                        slab_e_per_at=slab_e_per_at,
                                        reduced_bulk_composition=bulk_struc_obj,
                                        bulk_e_per_at=bulk_e_per_at
                                    )

                                    excess_surface_oxygen_density = 0.0
                                    try:
                                        if not st.is_stoich:
                                            possible_scenarios = st.possible_off_stoichiometries
                                            if possible_scenarios:
                                                for scenario in possible_scenarios:
                                                    excess_or_deficient_amts = scenario["excess_or_deficient_amts"]
                                                    total_atoms = sum(
                                                        abs(amt) for amt in excess_or_deficient_amts.values()
                                                    )
                                                    oxygen_count = abs(excess_or_deficient_amts.get("O", 0))
                                                    scenario["variable_element_percentage"] = (
                                                        (oxygen_count / total_atoms) * 100
                                                        if total_atoms > 0
                                                        else 0
                                                    )

                                                possible_scenarios.sort(
                                                    key=lambda x: x["variable_element_percentage"], reverse=True
                                                )

                                                surface_area = st.surface_area(verbose=False)
                                                if surface_area > 0:
                                                    n_oxygen = possible_scenarios[0]["excess_or_deficient_amts"].get("O", 0)
                                                    excess_surface_oxygen_density = n_oxygen / (2 * surface_area)
                                    except Exception:
                                        excess_surface_oxygen_density = None
                                    
                                    dft_data["surface_energy"] = st.surface_energy(
                                        variable_element="O",
                                        standard="dmc",
                                        functional="pbe",
                                        verbose=False
                                    )
                                    dft_data["cleavage_energy"] = st.cleavage_energy(
                                        variable_element="O",
                                        verbose=False
                                    )
                                    dft_data["excess_surface_oxygen_density"] = excess_surface_oxygen_density
                                    
                                except Exception as ev:
                                    dft_data["surface_energy"] = None
                                    dft_data["cleavage_energy"] = None
                                    dft_data["excess_surface_oxygen_density"] = None
                                    dft_data["_slabtools_error"] = str(ev)
            
            # Remove mpids that lacked converged bulk data
            for mpid in mpids_to_delete:
                del comp_data[mpid]
                
            # If the composition is now empty (or only has metadata), delete it entirely
            non_meta_keys = [k for k in comp_data.keys() if k != "metadata"]
            if not non_meta_keys:
                del data[comp]
            
        with open(out_path, "w", encoding="utf-8") as fw:
            if USE_UJSON:
                ujson.dump(data, fw, indent=2, ensure_ascii=False)
            else:
                json.dump(data, fw, indent=2, ensure_ascii=False)
                
        return True, filename, ""
    except Exception as e:
        return False, filename, str(e)


def process_wrapper(args):
    # Minimal unpacker for pool.imap
    return process_file_worker(*args)


def main():
    parser = argparse.ArgumentParser(description="Phase 3: Merge DFT and Calculate Validations")
    parser.add_argument("--composition-dir", type=str, default=COMPOSITION_DIR)
    parser.add_argument("--out-dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--cores", type=int, default=None)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    
    if not HAS_SLABTOOLS:
        print("CRITICAL WARNING: pydmclab.SlabTools is missing! Energies will not be computed.")

    print("=" * 60)
    print("PHASE 3: MERGE DFT AND CALCULATE VALIDATIONS")
    print("=" * 60)

    print("Loading recomputed bulk DFT dictionaries...")
    dft_combined = load_recomputed_bulk_data(DFT_WITH_U, "GGA_U")
    dft_without = load_recomputed_bulk_data(DFT_WITHOUT_U, "GGA")
    dft_combined.update(dft_without)
    print(f"Total valid MP-IDs found in DFT results: {len(dft_combined)}")

    input_files = sorted(glob.glob(os.path.join(args.composition_dir, "*.json")))
    if not input_files:
        print(f"No files found in {args.composition_dir}. Exiting.")
        return

    n_processes = args.cores if args.cores is not None else min(mp.cpu_count(), len(input_files))
    print(f"Processing {len(input_files)} composition JSONs using {n_processes} cores...")

    task_args = [(f, args.out_dir) for f in input_files]

    success_cnt = 0
    with mp.Pool(processes=n_processes, initializer=init_worker, initargs=(dft_combined,)) as pool:
        for ok, fname, err in tqdm(pool.imap_unordered(process_wrapper, task_args), total=len(task_args)):
            if ok:
                success_cnt += 1
            else:
                tqdm.write(f"Error processing {fname}: {err}")

    print(f"\nMerge/Computation task complete. Processed {success_cnt}/{len(input_files)} files successfully.")

if __name__ == "__main__":
    main()