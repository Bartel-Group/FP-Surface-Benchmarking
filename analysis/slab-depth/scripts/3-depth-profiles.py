#!/usr/bin/env python3
"""
Step 3: per-composition sums of force error and coordination vs depth, for the slabs in the figure.

Reads only data/ (steps 1-2). For each slab frame saved in step 1:
  - kept if converged (largest per-atom |F_DFT| < 0.05 eV/A) and at least 10 A thick (so every kept slab has
    atoms at all depths 0-5 A)
  - check: each model's FP energy from step 2 must equal the energy stored for that frame in the merged JSON
    (proves the FP forces belong to the right frame), and the atom counts must match
  - depth: distance (A) along the surface normal n = unit(a x b) to the nearer outermost atomic plane, with the
    slab made whole across the periodic boundary at the middle of the vacuum gap; thickness = h_max - h_min
  - coordination: for each cation element of an mp-id, the M-O cutoff is 1.4 x the shortest M-O distance in
    that mp-id's DFT bulk cell. Cations count O neighbours within their cutoff; O counts cation neighbours,
    each pair within the cutoff of its cation. Fraction of bulk = CN / mean CN of the same element in the bulk.
  - force error of a model = |F_model - F_DFT|, the magnitude of the per-atom force-error vector
Sums are kept per bulk composition, 0.25 A depth bin and group (0 = O, 1 = cation).

Output: data/3_depth_profiles.npz
  compositions; depth_edges; n_atoms[comp, dbin, group]; ferr_sum[comp, dbin, model, group];
  n_cn[comp, dbin, group]; cn_frac_sum[comp, dbin, group]
"""

import argparse
import glob
import gzip
import json
import os
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from ase.neighborlist import neighbor_list
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
REPO_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DFT_DIR = os.path.join(REPO_DIR, "data", "1_dft_last_frames")
FP_DIR = os.path.join(REPO_DIR, "data", "2_fp_last_frame_forces")
OUT = os.path.join(REPO_DIR, "data", "3_depth_profiles.npz")
MODELS = ["mace-mp0", "mace-mpa", "mace-omat"]
CONVERGED_FMAX = 0.05          # eV/A
MIN_THICKNESS = 10.0           # A
CN_CUTOFF_MULT = 1.4
DEPTH_EDGES = np.arange(0, 5.0001, 0.25)
FP = {}                        # model -> (key index, energy, offsets, forces), loaded once per worker


def load_fp():
    for m in MODELS:
        z = np.load(os.path.join(FP_DIR, f"{m}.npz"))
        FP[m] = ({k: i for i, k in enumerate(z["keys"])}, z["energy"], z["offsets"], z["forces"])


def to_atoms(structure_dict):
    return AseAtomsAdaptor.get_atoms(Structure.from_dict(structure_dict))


def depth_and_thickness(atoms):
    """Heights along the normal n = unit(a x b), with the slab unwrapped at the middle of the vacuum gap."""
    cell = atoms.cell.array
    n = np.cross(cell[0], cell[1])
    n /= np.linalg.norm(n)
    frac = atoms.get_scaled_positions(wrap=False).copy()
    fc = frac[:, 2] % 1.0
    order = np.sort(fc)
    gaps = np.diff(np.append(order, order[0] + 1.0))
    cut = order[np.argmax(gaps)] + gaps.max() / 2
    frac[:, 2] = fc - (fc > cut)
    h = (frac @ cell) @ n
    return np.minimum(h.max() - h, h - h.min()), h.max() - h.min()


def bulk_cutoffs(bulk):
    """{cation element: CN_CUTOFF_MULT x shortest M-O distance in the bulk cell}."""
    s = np.array(bulk.get_chemical_symbols())
    i, j, d = neighbor_list("ijd", bulk, 5.0)
    cuts = {}
    for el in sorted(set(s) - {"O"}):
        m = (s[i] == el) & (s[j] == "O")
        if m.any():
            cuts[el] = CN_CUTOFF_MULT * d[m].min()
    return cuts


def coordination(atoms, cuts):
    """Cation-O coordination per atom; NaN for elements without a cutoff."""
    s = np.array(atoms.get_chemical_symbols())
    if not cuts:
        return np.full(len(atoms), np.nan)
    is_o = s == "O"
    i, j, d = neighbor_list("ijd", atoms, max(cuts.values()))
    cation = np.where(is_o[i], s[j], s[i])
    bonded = (is_o[i] != is_o[j]) & (d <= np.array([cuts.get(c, 0.0) for c in cation]))
    cn = np.bincount(i[bonded], minlength=len(atoms)).astype(float)
    cn[~(is_o | np.isin(s, list(cuts)))] = np.nan
    return cn


def process(path):
    """Sums for one composition file, and counts of frames / converged / kept slabs."""
    with gzip.open(path, "rt") as f:
        d = json.load(f)
    nd, nm = len(DEPTH_EDGES) - 1, len(MODELS)
    a = np.zeros((nd, 2)); e = np.zeros((nd, nm, 2)); c = np.zeros((nd, 2)); cf = np.zeros((nd, 2))
    refs = {}
    counts = [0, 0, 0]
    for slab in d["slabs"]:
        counts[0] += 1
        f_dft = np.asarray(slab["forces"], float)
        fdft = np.linalg.norm(f_dft, axis=1)
        if fdft.max() >= CONVERGED_FMAX:
            continue
        counts[1] += 1
        atoms = to_atoms(slab["structure"])
        depth, thickness = depth_and_thickness(atoms)
        if thickness < MIN_THICKNESS:
            continue
        counts[2] += 1
        key = f"{d['composition']}_{slab['mpid']}_{slab['hkl']}_{slab['term']}_{slab['frame']}"
        ferr = np.empty((len(atoms), nm))
        for k, m in enumerate(MODELS):
            index, energy, offsets, forces = FP[m]
            i = index[key]
            if abs(energy[i] - slab["e_tot"][m]) > 1e-6:
                raise ValueError(f"{m} energy mismatch for {key}")
            f_m = forces[offsets[i]:offsets[i + 1]]
            if f_m.shape != f_dft.shape:
                raise ValueError(f"{m} atom count mismatch for {key}")
            ferr[:, k] = np.linalg.norm(f_m - f_dft, axis=1)
        if slab["mpid"] not in refs:                     # cutoffs and bulk reference CN, once per mp-id
            bulk = to_atoms(d["bulk"][slab["mpid"]])
            cuts = bulk_cutoffs(bulk)
            ref = pd.Series(coordination(bulk, cuts)).groupby(bulk.get_chemical_symbols()).mean().to_dict()
            refs[slab["mpid"]] = (cuts, ref)
        cuts, ref = refs[slab["mpid"]]
        els = atoms.get_chemical_symbols()
        frac = coordination(atoms, cuts) / np.array([ref.get(el, np.nan) for el in els])
        db = np.searchsorted(DEPTH_EDGES, depth, side="right") - 1
        g = (np.array(els) != "O").astype(int)
        ok = db < nd                                       # atoms deeper than 5 A are not used
        np.add.at(a, (db[ok], g[ok]), 1.0)
        for k in range(nm):
            np.add.at(e[:, k], (db[ok], g[ok]), ferr[ok, k])
        okc = ok & np.isfinite(frac)                       # atoms of elements without an M-O bond in the bulk have no value
        np.add.at(c, (db[okc], g[okc]), 1.0)
        np.add.at(cf, (db[okc], g[okc]), frac[okc])
    return d["composition"], (a, e, c, cf), counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    files = sorted(glob.glob(os.path.join(DFT_DIR, "*.json.gz")))
    with Pool(args.workers, initializer=load_fp) as pool:
        results = pool.map(process, files)                 # results keep the sorted file order
    kept = [(name, sums) for name, sums, _ in results if sums[0].sum()]
    counts = np.sum([cnt for _, _, cnt in results], axis=0)
    a, e, c, cf = (np.array(x) for x in zip(*[sums for _, sums in kept]))
    np.savez(OUT, compositions=np.array([name for name, _ in kept]), depth_edges=DEPTH_EDGES, models=np.array(MODELS),
             n_atoms=a, ferr_sum=e, n_cn=c, cn_frac_sum=cf)
    print(f"slab last frames: {counts[0]:,}; converged: {counts[1]:,}; kept (>= {MIN_THICKNESS} A): {counts[2]:,}; "
          f"bulk compositions kept: {len(kept):,}")
    print("all FP energies matched the merged JSON; DONE")


if __name__ == "__main__":
    main()
