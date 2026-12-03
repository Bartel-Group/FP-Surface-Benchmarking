#!/usr/bin/env python3
"""
Phase 2: Prepare Evaluation Inputs (Query MP & Extract Slabs)

This script performs two main preparation steps for the benchmarking workflow:
1. Bulk: Extracts mp- IDs from composition JSONs, splits them by 'U_ELEMENTS',
   queries the Materials Project API, and saves the bulk structures.
2. Slabs: Extracts standard (all steps), initial (step 0), and final (max step) slab structures
   from the composition JSONs into dedicated JSON files for the FP benchmarking workflow.
   It processes chunks dynamically to keep a low memory footprint.
"""

import os
import glob
import argparse
import multiprocessing as mp
import gc
from collections import defaultdict
from typing import List, Dict, Any, Tuple
from tqdm import tqdm
from pymatgen.core import Composition
import json

try:
    import ujson
    USE_UJSON = True
except ImportError:
    USE_UJSON = False

# Force flush for real-time output in HPC logs
import functools
print = functools.partial(print, flush=True)

# Important for CBartel Group conventions
U_ELEMENTS = {"Co", "Cr", "Fe", "Mn", "Mo", "Ni", "V", "W"}

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
DATA_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "data"))
DFT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "dft"))

DEFAULT_COMPOSITION_DIR = os.path.join(DATA_DIR, "1_composition_jsons_from_trajectories")

DEFAULT_WITH_U_OUT = os.path.join(DFT_DIR, "with-u-vals", "data", "2_bulk_with_u_query.json")
DEFAULT_WITHOUT_U_OUT = os.path.join(DFT_DIR, "without-u-vals", "data", "2_bulk_without_u_query.json")

DEFAULT_SLAB_FULL_OUT = os.path.join(DATA_DIR, "2_strucs", "2_slab_strucs_full.json")
DEFAULT_SLAB_INITIAL_OUT = os.path.join(DATA_DIR, "2_strucs", "2_slab_strucs_initial.json")
DEFAULT_SLAB_FINAL_OUT = os.path.join(DATA_DIR, "2_strucs", "2_slab_strucs_final.json")

def split_mp_ids_by_u(mp_ids_list: List[str], composition_mapping: Dict[str, list]) -> Tuple[List[str], List[str]]:
    """Split mp_ids into those containing U elements and those without."""
    with_u = set()
    without_u = set()
    
    for mp_id in mp_ids_list:
        comps = composition_mapping.get(mp_id, [])
        has_u = False
        for comp_str in comps:
            try:
                comp = Composition(comp_str)
                elements = {el.symbol for el in comp.elements}
                if elements.intersection(U_ELEMENTS):
                    has_u = True
                    break
            except Exception as e:
                print(f"Warning: Could not parse composition {comp_str}: {e}")
                
        if has_u:
            with_u.add(mp_id)
        else:
            without_u.add(mp_id)
            
    return sorted(list(with_u)), sorted(list(without_u))


def extract_mpids_from_chunk(file_paths: List[str]) -> Dict[str, List[str]]:
    """Helper to extract MP IDs over a chunk of files."""
    local_map = defaultdict(list)
    for comp_file in file_paths:
        try:
            with open(comp_file, "r", encoding="utf-8") as f:
                comp_data = ujson.load(f) if USE_UJSON else json.load(f)
            composition = list(comp_data.keys())[0]
            for mpid in comp_data[composition].keys():
                local_map[mpid].append(composition)
        except Exception:
            pass
    return dict(local_map)


def process_composition_file_chunk(file_paths: List[str]) -> Dict[str, Dict[str, Any]]:
    """
    Process chunks of composition files. Extracts full, initial, and final structures
    simultaneously from the hierarchical dictionaries to save execution time.
    """
    results = {"full": {}, "initial": {}, "final": {}}

    for comp_file in file_paths:
        try:
            with open(comp_file, "r", encoding="utf-8") as f:
                comp_data = ujson.load(f) if USE_UJSON else json.load(f)

            composition = list(comp_data.keys())[0]
            composition_content = comp_data[composition]

            for ex_type in ["full", "initial", "final"]:
                results[ex_type][composition] = {}

            for mpid, mpid_data in composition_content.items():
                if "slabs" not in mpid_data:
                    continue

                slabs_data = mpid_data["slabs"]

                for ex_type in ["full", "initial", "final"]:
                    results[ex_type][composition][mpid] = {}

                for miller_index, miller_data in slabs_data.items():
                    for ex_type in ["full", "initial", "final"]:
                        results[ex_type][composition][mpid][miller_index] = {}

                    for termination_index, termination_data in miller_data.items():
                        for ex_type in ["full", "initial", "final"]:
                            results[ex_type][composition][mpid][miller_index][termination_index] = {}

                        final_step_index = None
                        final_structure = None

                        for step_index, step_data in termination_data.items():
                            if "dft" in step_data and "structure" in step_data["dft"]:
                                structure = step_data["dft"]["structure"]
                                
                                # Full Extraction (All steps)
                                results["full"][composition][mpid][miller_index][termination_index][step_index] = structure

                                # Initial Extraction (Step 0)
                                try:
                                    if int(step_index) == 0:
                                        results["initial"][composition][mpid][miller_index][termination_index]["0"] = structure
                                except ValueError:
                                    pass

                                # Final Extraction Tracker (Max Step)
                                try:
                                    step_num = int(step_index)
                                    if final_step_index is None or step_num > final_step_index:
                                        final_step_index = step_num
                                        final_structure = structure
                                except ValueError:
                                    pass

                        # Commit the tracked final structure
                        if final_step_index is not None and final_structure is not None:
                            results["final"][composition][mpid][miller_index][termination_index][str(final_step_index)] = final_structure

        except Exception as e:
            tqdm.write(f"  Error processing {comp_file}: {e}")
            continue
        finally:
            if "comp_data" in locals(): del comp_data
            if "composition_content" in locals(): del composition_content

    gc.collect()
    return results


def merge_chunk_results(all_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Combines chunk mappings efficiently ensuring steps are sorted."""
    merged_structures = {}

    for chunk in all_chunks:
        for composition, comp_data in chunk.items():
            if composition not in merged_structures:
                merged_structures[composition] = {}
            for mpid, mpid_data in comp_data.items():
                if mpid not in merged_structures[composition]:
                    merged_structures[composition][mpid] = {}
                for miller_index, miller_data in mpid_data.items():
                    if miller_index not in merged_structures[composition][mpid]:
                        merged_structures[composition][mpid][miller_index] = {}
                    for termination_index, termination_data in miller_data.items():
                        if termination_index not in merged_structures[composition][mpid][miller_index]:
                            merged_structures[composition][mpid][miller_index][termination_index] = {}
                        for step_index, structure_dict in termination_data.items():
                            merged_structures[composition][mpid][miller_index][termination_index][step_index] = structure_dict

    del all_chunks
    gc.collect()

    # Apply sorting guarantees
    for comp in merged_structures:
        for mpid in merged_structures[comp]:
            for miller in merged_structures[comp][mpid]:
                for term in merged_structures[comp][mpid][miller]:
                    step_data = merged_structures[comp][mpid][miller][term]
                    merged_structures[comp][mpid][miller][term] = dict(sorted(step_data.items(), key=lambda x: int(x[0])))

    return merged_structures


def main():
    parser = argparse.ArgumentParser(description="Phase 2: Prepare Evaluation Inputs (Query MP IDs)")
    parser.add_argument("--composition-dir", type=str, default=DEFAULT_COMPOSITION_DIR, help="Directory with composition JSONs")
    parser.add_argument("--with-u-out", type=str, default=DEFAULT_WITH_U_OUT, help="Path for bulk MP query results (with U)")
    parser.add_argument("--without-u-out", type=str, default=DEFAULT_WITHOUT_U_OUT, help="Path for bulk MP query results (without U)")
    parser.add_argument("--cores", type=int, default=None, help="Number of multiprocessing cores")
    parser.add_argument("--chunk-size", type=int, default=50, help="Number of files per chunk")

    args = parser.parse_args()

    for out_path in [args.with_u_out, args.without_u_out]:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

    print("=" * 60)
    print("PHASE 2: PREPARE EVALUATION INPUTS")
    print("=" * 60)

    comp_files = sorted(glob.glob(os.path.join(args.composition_dir, "*.json")))
    if not comp_files:
        print(f"Error: No JSON files found in {args.composition_dir}")
        return

    n_processes = args.cores if args.cores is not None else min(mp.cpu_count(), max(1, len(comp_files) // args.chunk_size))
    file_chunks = [comp_files[i:i+args.chunk_size] for i in range(0, len(comp_files), args.chunk_size)]
    print(f"Using {n_processes} cores over {len(file_chunks)} file chunks.")

    # STEP 1: Query MP IDs
    print("\n--- STEP 1: Query Materials Project ---")
    try:
        from pydmclab.hpc.helpers import get_query
    except ImportError:
        print("ERROR: pydmclab not installed. Ensure you run this script in the correct environment.")
        return

    print("Extracting MP IDs from compositions...")
    mp_id_to_comps = defaultdict(list)
    
    if n_processes > 1:
        with mp.Pool(processes=n_processes) as pool:
            for chunk_res in tqdm(pool.imap_unordered(extract_mpids_from_chunk, file_chunks), total=len(file_chunks), desc="Parsing MP IDs"):
                for mpid, comps in chunk_res.items():
                    mp_id_to_comps[mpid].extend(comps)
    else:
        for chunk in tqdm(file_chunks, total=len(file_chunks), desc="Parsing MP IDs"):
            chunk_res = extract_mpids_from_chunk(chunk)
            for mpid, comps in chunk_res.items():
                mp_id_to_comps[mpid].extend(comps)

    all_mp_ids = list(mp_id_to_comps.keys())
    with_u, without_u = split_mp_ids_by_u(all_mp_ids, mp_id_to_comps)
    print(f"Found {len(all_mp_ids)} MP IDs. Split results: {len(with_u)} with U, {len(without_u)} without U.")

    mp_key = os.environ.get("MP_KEY", "")
    if not mp_key:
        print("WARNING: MP_KEY environment variable not set. Using empty key (queries may fail).")

    for u_type, u_list, current_out in [("With U", with_u, args.with_u_out), ("Without U", without_u, args.without_u_out)]:
        if u_list:
            print(f"Querying {len(u_list)} bulk properties ({u_type})...")
            out_dir = os.path.dirname(current_out)
            savename = os.path.basename(current_out)
            
            original_cwd = os.getcwd()
            os.chdir(out_dir)
            try:
                get_query(
                    api_key=mp_key,
                    search_for=u_list,
                    max_Ehull=1000,
                    max_polymorph_energy=1000,
                    max_strucs_per_cmpd=1000,
                    max_sites_per_structure=1000,
                    include_sub_phase_diagrams=False,
                    include_structure=True,
                    properties=None,
                    additional_criteria={},
                    data_dir=out_dir,
                    savename=savename,
                    remake=True,
                )
                print(f"[{u_type}] Saved to: {current_out}")
            except Exception as e:
                print(f"Error querying {u_type}: {e}")
            finally:
                os.chdir(original_cwd)

    print("\nAll Phase 2 evaluation preparation steps complete.")

if __name__ == "__main__":
    main()