#!/usr/bin/env python3
"""Step 01: convert the raw OC22 clean-slab DFT relaxation trajectories into one JSON per bulk composition.

Clean slabs are the OC22 metadata entries with
  - nads == 0, no 'ads_symbols', and 'clean' in the traj_id
  - a Materials Project bulk (bulk_id starting with 'mp-')
which gives 14,948 trajectories in 2,768 bulk compositions.

Output: <out-dir>/<composition>.json with the layout
  {composition: {mpid: {"slabs": {miller: {termination: {step: {"dft": {structure, e_tot, e_per_at, forces}}}}}}}}
where
  - composition is the reduced bulk formula (pydmclab CompTools(bulk_symbols).pretty),
  - miller is the Miller index as a string of absolute values ([2, 2, -1] -> "221"),
  - termination numbers ("0", "1", ...) are assigned in the order the trajectories appear in
    oc22_metadata.pkl, separately for each (composition, mpid, miller),
  - step numbers ("0", "1", ...) are the frames of the trajectory in order.

A summary (composition -> mp-ids and OC22 traj_ids) is written to data/01_composition_summary.json.
"""

import argparse
import json
import multiprocessing as mp
import os
import pickle
from collections import defaultdict

from ase.io import read
from pydmclab.core.comp import CompTools
from pymatgen.io.ase import AseAtomsAdaptor
from tqdm import tqdm

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
RAW_DIR = os.path.join(REPO_DIR, "data", "raw")
DEFAULT_METADATA = os.path.join(RAW_DIR, "oc22_metadata.pkl")
DEFAULT_TRAJ_DIR = os.path.join(RAW_DIR, "oc22_trajectories", "trajectories", "oc22", "raw_trajs")
DEFAULT_OUT_DIR = os.path.join(REPO_DIR, "data", "01_composition_jsons")
DEFAULT_SUMMARY = os.path.join(REPO_DIR, "data", "01_composition_summary.json")


def is_clean_slab(entry):
    traj_id = entry.get("traj_id")
    return (
        traj_id is not None
        and entry.get("nads") == 0
        and "clean" in traj_id
        and "ads_symbols" not in entry
        and str(entry.get("bulk_id", "")).startswith("mp-")
    )


def miller_to_string(miller_index):
    return "".join(str(abs(i)) for i in miller_index)


def group_by_composition(metadata):
    """Return {composition: [(mpid, miller, termination, traj_id), ...]} in metadata order."""
    groups = defaultdict(list)
    n_terms = defaultdict(int)
    for entry in metadata.values():
        if not is_clean_slab(entry):
            continue
        comp = CompTools(entry["bulk_symbols"]).pretty
        mpid = entry["bulk_id"]
        miller = miller_to_string(entry["miller_index"])
        term = n_terms[(comp, mpid, miller)]
        n_terms[(comp, mpid, miller)] += 1
        groups[comp].append((mpid, miller, term, entry["traj_id"]))
    return groups


def read_trajectory(traj_file):
    steps = {}
    for i, atoms in enumerate(read(traj_file, index=":")):
        e_tot = atoms.get_total_energy()
        steps[str(i)] = {
            "dft": {
                "structure": AseAtomsAdaptor.get_structure(atoms).as_dict(),
                "e_tot": e_tot,
                "e_per_at": e_tot / len(atoms),
                "forces": atoms.get_forces().tolist(),
            }
        }
    return steps


def process_composition(args):
    comp, slabs, traj_dir, out_dir, remake = args
    out_file = os.path.join(out_dir, f"{comp}.json")
    if not remake and os.path.exists(out_file):
        return comp, "skipped", None

    try:
        data = {}
        for mpid, miller, term, traj_id in slabs:
            terms = data.setdefault(mpid, {"slabs": {}})["slabs"].setdefault(miller, {})
            terms[str(term)] = read_trajectory(os.path.join(traj_dir, f"{traj_id}.traj"))
        with open(out_file, "w") as f:
            json.dump({comp: data}, f, indent=2)
        return comp, "written", None
    except Exception as e:
        if os.path.exists(out_file):
            os.remove(out_file)
        return comp, "failed", f"{type(e).__name__}: {e}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metadata", default=DEFAULT_METADATA, help="OC22 oc22_metadata.pkl")
    parser.add_argument("--traj-dir", default=DEFAULT_TRAJ_DIR, help="directory of extracted OC22 .traj files")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--summary", default=DEFAULT_SUMMARY)
    parser.add_argument("--cores", type=int, default=1)
    parser.add_argument("--compositions", nargs="+", help="only these compositions (default: all)")
    parser.add_argument("--remake", action="store_true", help="overwrite existing composition files")
    args = parser.parse_args()

    with open(args.metadata, "rb") as f:
        metadata = pickle.load(f)
    groups = group_by_composition(metadata)
    print(f"{sum(len(v) for v in groups.values())} clean-slab trajectories in {len(groups)} compositions")

    if args.compositions:
        missing = set(args.compositions) - set(groups)
        if missing:
            raise SystemExit(f"Unknown compositions: {sorted(missing)}")
        groups = {c: groups[c] for c in args.compositions}

    os.makedirs(args.out_dir, exist_ok=True)
    tasks = [(c, s, args.traj_dir, args.out_dir, args.remake) for c, s in groups.items()]
    status = defaultdict(list)
    with mp.Pool(args.cores) as pool:
        for comp, result, err in tqdm(pool.imap_unordered(process_composition, tasks), total=len(tasks)):
            status[result].append(comp)
            if err:
                print(f"FAILED {comp}: {err}", flush=True)

    summary = {
        "n_compositions": len(groups),
        "n_trajectories": sum(len(v) for v in groups.values()),
        "written": len(status["written"]),
        "skipped_existing": len(status["skipped"]),
        "failed": sorted(status["failed"]),
        "compositions": {
            c: {
                "mpids": sorted({s[0] for s in slabs}),
                "n_trajectories": len(slabs),
                "traj_ids": {f"{s[0]}_{s[1]}_{s[2]}": s[3] for s in slabs},
            }
            for c, slabs in sorted(groups.items())
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.summary)), exist_ok=True)
    with open(args.summary, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"written {summary['written']}, skipped {summary['skipped_existing']}, failed {len(summary['failed'])}")
    if status["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
