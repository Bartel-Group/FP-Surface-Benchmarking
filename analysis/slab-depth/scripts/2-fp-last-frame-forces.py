#!/usr/bin/env python3
"""
Step 2: FP forces for the frames selected in step 1, one model at a time.

The FP results for all slab frames are in data/fp-evaluations/<model>/prediction/all-slabs/data/
consolidated_results.json (~12 GB, keyed "<formula>_<mpid>_<hkl>_<term>_<frame>"). The file is written with
indent=2, so every top-level key starts a line with exactly two spaces and a quote; it is streamed in chunks
and split there, never loaded whole. Only the frames selected in step 1 are kept.

Output: data/2_fp_last_frame_forces/<model>.npz with keys, energy (eV), offsets, forces (eV/A).
"""

import argparse
import glob
import gzip
import json
import os

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
REPO_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
ROOT_DIR = os.path.abspath(os.path.join(REPO_DIR, "..", ".."))  # repository root
FP_DIR = os.path.join(ROOT_DIR, "data", "fp-evaluations")
IN_DIR = os.path.join(REPO_DIR, "data", "1_dft_last_frames")
OUT_DIR = os.path.join(REPO_DIR, "data", "2_fp_last_frame_forces")
KEY_START = b'\n  "'
CHUNK_BYTES = 256 * 1024 ** 2


def iter_entries(path):
    """Yield (key, json bytes) for every top-level entry of the consolidated results file."""
    with open(path, "rb") as fh:
        buf = fh.read(CHUNK_BYTES)
        buf = buf[buf.index(KEY_START) + len(KEY_START):]
        while True:
            more = fh.read(CHUNK_BYTES)
            parts = (buf + more).split(KEY_START)
            if more:
                buf = parts.pop()                      # possibly incomplete; finish it in the next round
            for p in parts:
                k = p.index(b'"')
                body = p[p.index(b"{", k):].rstrip()
                if not more and p is parts[-1]:
                    body = body[:-1].rstrip()          # closing brace of the whole file
                yield p[:k].decode(), body.rstrip(b",")
            if not more:
                return


def selected_keys():
    """Keys "<composition>_<mpid>_<hkl>_<term>_<frame>" of the frames saved in step 1."""
    keys = set()
    for f in glob.glob(os.path.join(IN_DIR, "*.json.gz")):
        with gzip.open(f, "rt") as fh:
            d = json.load(fh)
        keys.update(f"{d['composition']}_{s['mpid']}_{s['hkl']}_{s['term']}_{s['frame']}" for s in d["slabs"])
    return keys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["mace-mp0", "mace-mpa", "mace-omat"])
    args = parser.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    want = selected_keys()
    print(f"{len(want):,} frames selected in step 1", flush=True)
    src = os.path.join(FP_DIR, args.model, "prediction", "all-slabs", "data", "consolidated_results.json")
    keys, energy, forces = [], [], []
    for key, body in iter_entries(src):
        if key in want:
            e = json.loads(body)
            keys.append(key)
            energy.append(e["energy"])
            forces.append(np.asarray(e["forces"], float))
    missing = want - set(keys)
    print(f"{args.model}: found {len(keys):,} of {len(want):,} frames; missing {len(missing)}", flush=True)
    np.savez(os.path.join(OUT_DIR, f"{args.model}.npz"), keys=np.array(keys), energy=np.array(energy),
             offsets=np.cumsum([0] + [len(f) for f in forces]), forces=np.concatenate(forces))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
