#!/usr/bin/env python3
"""Step 03: add the DFT bulk reference to every composition JSON and compute DFT surface energies.

For each mp-id with a converged DFT bulk calculation (dft/*/data/results.json[.gz]), the bulk structure and energy
are stored under {comp: {mpid: {"bulk": {"dft": ...}}}} and every slab frame gets, via pydmclab SlabTools,
  surface_energy                 (O as the variable element, dmc/PBE standard)
  cleavage_energy
  excess_surface_oxygen_density  (excess or deficient O per unit area; 0 for stoichiometric slabs)
mp-ids without a converged bulk calculation are dropped.

Input:  data/01_composition_jsons/   Output: data/03_merged_dft_jsons/
"""

import argparse
import functools
import glob
import gzip
import json
import multiprocessing as mp
import os
from typing import Dict, Tuple

import ujson
from pydmclab.core.struc import SlabTools
from pymatgen.core.structure import Structure
from tqdm import tqdm

print = functools.partial(print, flush=True)

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
COMPOSITION_DIR = os.path.join(REPO_DIR, "data", "01_composition_jsons")
OUTPUT_DIR = os.path.join(REPO_DIR, "data", "03_merged_dft_jsons")
DFT_WITH_U = os.path.join(REPO_DIR, "dft", "with-u-vals", "data", "results.json")
DFT_WITHOUT_U = os.path.join(REPO_DIR, "dft", "without-u-vals", "data", "results.json")

# Used to bypass pickling overhead during multiprocessing
GLOBAL_DFT_DATA = {}

def load_recomputed_bulk_data(json_path: str, functional: str) -> Dict[str, dict]:
    """Loads results.json from bulk relaxation, mapping mp-id -> dft stats."""
    dft_map = {}
    if os.path.exists(json_path):
        opener = open
    elif os.path.exists(json_path + ".gz"):
        opener, json_path = gzip.open, json_path + ".gz"
    else:
        raise FileNotFoundError(f"Missing DFT result file: {json_path}[.gz]")
    print(f"Reading {json_path}")

    try:
        with opener(json_path, "rt", encoding="utf-8") as f:
            data = ujson.load(f)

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
        raise RuntimeError(f"Error loading {json_path}") from e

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
            data = ujson.load(f)
            
        # Iterate over composition and mp-ids
        for comp, comp_data in list(data.items()):
            mpids_to_delete = []
            for mpid, mpid_data in comp_data.items():
                b_data = GLOBAL_DFT_DATA.get(mpid)
                if not b_data:
                    mpids_to_delete.append(mpid)
                    continue
                    
                # 1) Inject bulk structural stats
                if "bulk" not in mpid_data:
                    mpid_data["bulk"] = {}
                mpid_data["bulk"]["dft"] = b_data
                
                # 2) Calculate properties for existing slabs inside this phase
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
                
            # If the composition has no mp-ids left, delete it entirely
            if not comp_data:
                del data[comp]
            
        with open(out_path, "w", encoding="utf-8") as fw:
            ujson.dump(data, fw, indent=2, ensure_ascii=False)
                
        return True, filename, ""
    except Exception as e:
        return False, filename, str(e)


def process_wrapper(args):
    # Minimal unpacker for pool.imap
    return process_file_worker(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--composition-dir", type=str, default=COMPOSITION_DIR)
    parser.add_argument("--out-dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--cores", type=int, default=None)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    
    print("=" * 60)
    print("STEP 03: MERGE DFT BULK REFERENCES AND COMPUTE SURFACE ENERGIES")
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