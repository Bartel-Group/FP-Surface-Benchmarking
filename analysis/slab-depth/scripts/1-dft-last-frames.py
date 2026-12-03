#!/usr/bin/env python3
"""
Step 1: collect the last frame of every DFT slab relaxation, and the DFT bulk cells, into data/.

For each composition JSON (one per parent bulk composition) in data/07_merged_fp_jsons (repository root),
and each slab in it, take the last frame that (i) has an FP entry for all three models (i.e. its FP energy
was merged) and (ii) has its vacuum along c (the widest empty gap, measured perpendicular to the other two
cell vectors, lies along c). Save, unchanged from the merged JSON:
  - that frame's DFT structure (pymatgen dict), DFT forces (eV/A) and each model's stored total energy
    (used in step 3 to check that the FP forces belong to this frame)
  - the DFT bulk cell (pymatgen dict) of every mp-id of the composition (reference for coordination)

Output: data/1_dft_last_frames/<composition>.json.gz
  {"composition": ..., "bulk": {mpid: structure}, "slabs": [{"mpid", "hkl", "term", "frame",
   "structure", "forces", "e_tot": {model: eV}}, ...]}
This is the only DFT input to steps 3-4.
"""

import argparse
import glob
import gzip
import json
import os
import warnings
from multiprocessing import Pool

import numpy as np
from pymatgen.core import Structure

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
REPO_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
ROOT_DIR = os.path.abspath(os.path.join(REPO_DIR, "..", ".."))  # repository root
DFT_DIR = os.path.join(ROOT_DIR, "data", "07_merged_fp_jsons")
OUT_DIR = os.path.join(REPO_DIR, "data", "1_dft_last_frames")
MODELS = ["mace-mp0", "mace-mpa", "mace-omat"]


def vacuum_along_c(structure_dict):
    """True if the widest empty gap (A, perpendicular to the other two cell vectors) is along c."""
    s = Structure.from_dict(structure_dict)
    cell = s.lattice.matrix
    frac = s.frac_coords % 1.0
    widths = []
    for i in range(3):
        f = np.sort(frac[:, i])
        gap = np.max(np.diff(np.append(f, f[0] + 1)))
        normal = np.cross(*[cell[j] for j in range(3) if j != i])
        widths.append(gap * abs(cell[i] @ normal) / np.linalg.norm(normal))
    return widths[2] > max(widths[0], widths[1])


def last_frame(static):
    """Key of the last frame with all models present and vacuum along c, else None."""
    for k in sorted(static, key=int, reverse=True):
        fr = static[k]
        if all(m in fr for m in MODELS) and vacuum_along_c(fr["dft"]["structure"]):
            return k
    return None


def process(path):
    name = os.path.basename(path)[:-5]
    out = os.path.join(OUT_DIR, f"{name}.json.gz")
    if os.path.exists(out):                            # already done (lets failed array tasks be resubmitted);
        return                                         # delete data/1_dft_last_frames/ to redo after code changes
    with open(path) as f:
        data = json.load(f)
    result = {"composition": name, "bulk": {}, "slabs": []}       # empty composition files ({}) stay empty
    for comp, mats in data.items():
        result["composition"] = comp
        for mpid, mat in mats.items():
            result["bulk"][mpid] = mat["bulk"]["dft"]["structure"]
            for hkl, terms in mat["slabs"].items():
                for term, slab in terms.items():
                    k = last_frame(slab.get("static", {}))
                    if k is None:
                        continue
                    fr = slab["static"][k]
                    result["slabs"].append(dict(mpid=mpid, hkl=hkl, term=term, frame=int(k),
                                                structure=fr["dft"]["structure"], forces=fr["dft"]["forces"],
                                                e_tot={m: fr[m]["e_tot"] for m in MODELS}))
    with gzip.open(out + ".tmp", "wt") as f:          # write to a temporary file, then rename, so an
        json.dump(result, f)                           # interrupted job never leaves a truncated output
    os.replace(out + ".tmp", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk", type=int, default=0, help="which chunk of the composition files to process")
    parser.add_argument("--n-chunks", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    files = sorted(glob.glob(os.path.join(DFT_DIR, "*.json")), key=os.path.getsize, reverse=True)
    files = files[args.chunk::args.n_chunks]          # largest-first round robin balances the chunks
    print(f"chunk {args.chunk}/{args.n_chunks}: {len(files)} composition files", flush=True)
    with Pool(args.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(process, files), 1):
            if i % 100 == 0:
                print(f"{i} / {len(files)}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
