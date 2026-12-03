#!/usr/bin/env python3
"""
Step 5: per-atom displacement of FP from-initial relaxations from the DFT-relaxed slab, vs depth below the surface.

Slab set (Method C, independent of steps 1-4): the slabs of figures/mace_omat_surface_residuals_from_initial_broken.png,
i.e. the rows of FP-benchmarking-concise/data/8_csvs/per_model_residuals.csv with sample_type "relax_init", a
residual with |residual| <= 1 eV/A^2 (the plot's filter) and all three models present (13,023 slabs). For each:
  - DFT-relaxed structure: the final DFT frame in data/7_merged_fp_jsons (the step of the relax_init row, which must
    be the slab's last static step). Checked: largest per-atom |F_DFT| < 0.05 eV/A and vacuum along c
  - kept if at least 10 A thick (depth and thickness from depth_and_thickness() of step 3, on the DFT structure)
  - FP-relaxed structure: final structure of FP-evaluations/<model>/relaxation/initial-step-slabs, with the slabs of
    initial-step-slabs-rerun replaced by their rerun (as script 7 does, --relaxed-init-override). Checked: converged,
    final energy equals the relax_init e_tot in the merged JSON, same species sequence and cell (1e-6 A)
  - displacement vectors r_FP - r_DFT with the fractional difference wrapped to [-0.5, 0.5) (minimum image in the DFT
    cell); drift = mean displacement vector of the slab; d = |dv - drift| and d_raw = |dv|
  - (dv - drift) split into its component along n = unit(a x b) (dz) and in plane (d_ip)
  - out-of-plane strain: per slab, dz = a + eps (h - h_centre) is fitted on the interior atoms (depth >= 2.5 A), with h
    the height along n in the DFT slab; d_sr = |(dv - drift) - (a + eps (h - h_centre)) n|, i.e. d with the slab's
    uniform out-of-plane stretch (and its normal shift) removed, so that an interlayer-spacing error accumulated
    from the centre outwards does not count as displacement of the surface atoms
  - slab thickness along n (expansion / contraction): DFT = h_max - h_min of the unwrapped DFT slab; FP = the same for
    h + dv . n (FP heights from the minimum-image displacements, so atoms wrapped across the cell do not matter)
Atoms at depth 0-5 A are pooled over slabs in the 0.25 A bins of step 3, per model and group (O / cation / all).

Output: data/5_rmsd_by_depth.csv (one row per model, group, depth bin), data/5_rmsd_by_depth_summary.txt,
data/5_slab_thickness_change.csv (one row per slab and model), and
data/5_per_atom_displacements.npz (per-atom values behind the CSV, for checks; not needed for plotting)
"""

import argparse
import glob
import importlib.util
import json
import os
import warnings
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
REPO_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
FPB_DIR = "/projects/standard/cbartel/shared/projects/ocp/FP-benchmarking-concise"
MERGED_DIR = os.path.join(FPB_DIR, "data", "7_merged_fp_jsons")
RESIDUALS_CSV = os.path.join(FPB_DIR, "data", "8_csvs", "per_model_residuals.csv")
RELAX_DIR = os.path.join(FPB_DIR, "FP-evaluations", "{model}", "relaxation", "{run}", "data", "consolidated_results.json")
OUT_CSV = os.path.join(REPO_DIR, "data", "5_rmsd_by_depth.csv")
OUT_SUMMARY = os.path.join(REPO_DIR, "data", "5_rmsd_by_depth_summary.txt")
OUT_THICKNESS = os.path.join(REPO_DIR, "data", "5_slab_thickness_change.csv")
OUT_ATOMS = os.path.join(REPO_DIR, "data", "5_per_atom_displacements.npz")
MODELS = ["mace-mp0", "mace-mpa", "mace-omat"]
ABS_RESIDUAL_CUTOFF = 1.0      # eV/A^2, ABS_FILTER_CUTOFF of scripts/9-plot_mace_omat_surface_residuals.py
CELL_TOL = 1e-6                # A
ENERGY_TOL = 1e-6              # eV
STRAIN_FIT_MIN_DEPTH = 2.5     # A, atoms used to fit the out-of-plane strain


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPT_DIR, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s1 = load_module("step1", "1-dft-last-frames.py")     # vacuum_along_c
s3 = load_module("step3", "3-depth-profiles.py")      # filters, to_atoms, depth_and_thickness, DEPTH_EDGES
DEPTH_EDGES = s3.DEPTH_EDGES
FP = {}                        # model -> {(comp, mpid, hkl, term): (converged, energy, cell, frac, species)}, set before the Pool forks
SLABS = {}                     # comp -> {(mpid, hkl, term): step}


def heights(atoms):
    """Heights along n = unit(a x b) with the slab unwrapped as in s3.depth_and_thickness, and n."""
    cell = atoms.cell.array
    n = np.cross(cell[0], cell[1])
    n /= np.linalg.norm(n)
    frac = atoms.get_scaled_positions(wrap=False).copy()
    fc = frac[:, 2] % 1.0
    order = np.sort(fc)
    gaps = np.diff(np.append(order, order[0] + 1.0))
    cut = order[np.argmax(gaps)] + gaps.max() / 2
    frac[:, 2] = fc - (fc > cut)
    return (frac @ cell) @ n, n


def compact(structure):
    cell = np.array(structure["lattice"]["matrix"], float)
    frac = np.array([site["abc"] for site in structure["sites"]], float)
    return cell, frac, tuple(site["species"][0]["element"] for site in structure["sites"])


def parse_key(key):
    comp, mpid, hkl, term = key.rsplit("_", 3)
    return comp, mpid, hkl, term


def load_fp(model):
    """Final structures of the from-initial relaxations, with the rerun set replaced (dropped if the rerun failed)."""
    with open(RELAX_DIR.format(model=model, run="initial-step-slabs")) as f:
        res = {parse_key(k): v for k, v in json.load(f).items()}
    with open(RELAX_DIR.format(model=model, run="initial-step-slabs-rerun")) as f:
        rerun = {parse_key(k): v for k, v in json.load(f).items()}
    with open(os.path.join(FPB_DIR, "data", "4_strucs", "4_slab_strucs_initial_rerun.json")) as f:
        rerun_slabs = [(c, m, h, t) for c, cd in json.load(f).items() for m, md in cd.items() for h, hd in md.items() for t in hd]
    for k in rerun_slabs:
        res.pop(k, None)
    res.update(rerun)
    wanted = {(c, *k) for c, slabs in SLABS.items() for k in slabs}
    return {k: (bool(v["converged"]), float(v["final_energy"]), *compact(v["final_structure"]))
            for k, v in res.items() if k in wanted}, len(rerun_slabs), len(wanted & set(rerun_slabs))


def process(path):
    """Per-atom displacements and per-slab drift for the set's slabs in one merged composition file."""
    with open(path) as f:
        data = json.load(f)
    counts = Counter()
    atoms_out, drift_out, slab_ids = [], [], []
    for comp, mats in data.items():
        for (mpid, hkl, term), step in sorted(SLABS.get(comp, {}).items()):
            slab = mats[mpid]["slabs"][hkl][term]
            if step != max(map(int, slab["static"])):
                raise ValueError(f"relax_init step {step} is not the last frame of {comp} {mpid} {hkl} {term}")
            fr = slab["static"][str(step)]["dft"]
            counts["in set"] += 1
            if np.linalg.norm(np.asarray(fr["forces"], float), axis=1).max() >= s3.CONVERGED_FMAX:
                counts["dropped: DFT final frame not converged"] += 1
                continue
            if not s1.vacuum_along_c(fr["structure"]):
                counts["dropped: vacuum not along c"] += 1
                continue
            atoms = s3.to_atoms(fr["structure"])
            depth, thickness = s3.depth_and_thickness(atoms)
            if thickness < s3.MIN_THICKNESS:
                counts[f"dropped: thinner than {s3.MIN_THICKNESS:g} A"] += 1
                continue
            counts["kept"] += 1
            h, normal = heights(atoms)
            if not np.allclose(np.minimum(h.max() - h, h - h.min()), depth):
                raise ValueError(f"heights do not reproduce the step-3 depth for {comp} {mpid} {hkl} {term}")
            hc = h - (h.max() + h.min()) / 2
            interior = depth >= STRAIN_FIT_MIN_DEPTH
            cell, frac, species = compact(fr["structure"])
            db = np.searchsorted(DEPTH_EDGES, depth, side="right") - 1
            ok = db < len(DEPTH_EDGES) - 1                 # atoms deeper than 5 A are not used
            g = (np.array(species) != "O").astype(int)     # 0 = O, 1 = cation
            sid = len(slab_ids)
            slab_ids.append(f"{comp}_{mpid}_{hkl}_{term}_{step}")
            for k, m in enumerate(MODELS):
                entry = FP[m].get((comp, mpid, hkl, term))
                if entry is None:
                    counts[f"{m} missing"] += 1
                    continue
                converged, energy, fcell, ffrac, fspecies = entry
                if not converged:
                    counts[f"{m} unconverged"] += 1
                    continue
                key = f"{comp}_{mpid}_{hkl}_{term}"
                if abs(energy - slab["relaxed"]["from_initial"][m][str(step)]["e_tot"]) > ENERGY_TOL:
                    raise ValueError(f"{m} final energy does not match the merged JSON for {key}")
                if fspecies != species:
                    raise ValueError(f"{m} atom count or species order differs from DFT for {key}")
                if np.abs(fcell - cell).max() > CELL_TOL:
                    raise ValueError(f"{m} cell differs from DFT for {key}")
                df = ffrac - frac
                df -= np.floor(df + 0.5)                   # wrap to [-0.5, 0.5)
                dv = df @ cell
                drift = dv.mean(axis=0)
                dvc = dv - drift
                d, d_raw = np.linalg.norm(dvc, axis=1), np.linalg.norm(dv, axis=1)
                dz = dvc @ normal
                d_ip = np.linalg.norm(dvc - np.outer(dz, normal), axis=1)
                eps, a0 = np.polyfit(hc[interior], dz[interior], 1)
                dz_sr = dz - (a0 + eps * hc)
                d_sr = np.sqrt(d_ip ** 2 + dz_sr ** 2)
                n = ok.sum()
                atoms_out.append(np.column_stack([np.full(n, k), np.full(n, sid), db[ok], g[ok], d[ok], d_raw[ok], depth[ok],
                                                  dz[ok], d_ip[ok], dz_sr[ok], d_sr[ok]]))
                h_fp = h + dv @ normal
                drift_out.append((k, sid, np.linalg.norm(drift), eps, interior.sum(), thickness, h_fp.max() - h_fp.min()))
    return os.path.basename(path), counts, atoms_out, drift_out, slab_ids


def stats_rows(model, group, db, slab, d, d_raw, dz, d_ip, dz_sr, d_sr):
    rows = []
    for b in range(len(DEPTH_EDGES) - 1):
        m = db == b
        lo, hi = DEPTH_EDGES[b], DEPTH_EDGES[b + 1]
        rows.append(dict(model=model, group=group, depth_lo=round(lo, 4), depth_hi=round(hi, 4), depth=round((lo + hi) / 2, 4),
                         n_atoms=int(m.sum()), n_slabs=len(np.unique(slab[m])),
                         mean_disp=d[m].mean(), rms_disp=np.sqrt((d[m] ** 2).mean()), median_disp=np.median(d[m]),
                         mean_disp_raw=d_raw[m].mean(), rms_disp_raw=np.sqrt((d_raw[m] ** 2).mean()),
                         rms_disp_normal=np.sqrt((dz[m] ** 2).mean()),
                         rms_disp_inplane_per_axis=np.sqrt((d_ip[m] ** 2).mean() / 2),
                         mean_disp_strain_removed=d_sr[m].mean(), rms_disp_strain_removed=np.sqrt((d_sr[m] ** 2).mean()),
                         median_disp_strain_removed=np.median(d_sr[m]),
                         rms_disp_normal_strain_removed=np.sqrt((dz_sr[m] ** 2).mean())))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    res = pd.read_csv(RESIDUALS_CSV, usecols=["composition", "mpid", "miller", "termination", "step", "model",
                                              "sample_type", "surface_energy_residual"],
                      dtype={"miller": str, "termination": str})
    res = res[(res["sample_type"] == "relax_init") & res["model"].isin(MODELS) & res["surface_energy_residual"].notna()
              & (res["surface_energy_residual"].abs() <= ABS_RESIDUAL_CUTOFF)]
    keys = ["composition", "mpid", "miller", "termination", "step"]
    n_models = res.groupby(keys)["model"].nunique()
    for (comp, mpid, hkl, term, step) in n_models[n_models == len(MODELS)].index:
        SLABS.setdefault(comp, {})[(mpid, hkl, term)] = int(step)
    n_set = sum(map(len, SLABS.values()))
    print(f"slabs in the from-initial residual figure with all {len(MODELS)} models: {n_set:,}", flush=True)

    fp_info = {}
    for m in MODELS:
        FP[m], n_rerun, n_rerun_in_set = load_fp(m)
        fp_info[m] = n_rerun_in_set
        print(f"{m}: {len(FP[m]):,} from-initial relaxations of set slabs loaded "
              f"({n_rerun_in_set} of the {n_rerun} rerun slabs are in the set)", flush=True)

    files = sorted(glob.glob(os.path.join(MERGED_DIR, "*.json")), key=os.path.getsize, reverse=True)
    files = [p for p in files if os.path.basename(p)[:-5] in SLABS]
    with Pool(args.workers) as pool:
        results = []
        for i, r in enumerate(pool.imap_unordered(process, files), 1):
            results.append(r)
            if i % 200 == 0:
                print(f"{i} / {len(files)} composition files", flush=True)

    counts = Counter()
    atoms, drifts, slab_ids = [], [], []
    for _, c, a, dr, ids in sorted(results, key=lambda r: r[0]):
        counts.update(c)
        offset = len(slab_ids)
        for x in a:
            x[:, 1] += offset
            atoms.append(x)
        drifts += [(k, sid + offset, *v) for k, sid, *v in dr]
        slab_ids += ids
    if counts["in set"] != n_set:
        raise ValueError(f"found {counts['in set']} of {n_set} set slabs in the merged JSONs")
    atoms = np.concatenate(atoms)
    model_i, slab_i, db, g = (atoms[:, i].astype(int) for i in range(4))
    d, d_raw, depth, dz, d_ip, dz_sr, d_sr = (atoms[:, i] for i in range(4, 11))
    drifts = np.array(drifts)
    np.savez_compressed(OUT_ATOMS, models=np.array(MODELS), slab_ids=np.array(slab_ids), depth_edges=DEPTH_EDGES,
                        model=model_i, slab=slab_i, dbin=db, group=g, depth=depth, d=d, d_raw=d_raw,
                        dz=dz, d_ip=d_ip, dz_sr=dz_sr, d_sr=d_sr,
                        drift_model=drifts[:, 0].astype(int), drift_slab=drifts[:, 1].astype(int), drift=drifts[:, 2],
                        eps=drifts[:, 3], n_fit_atoms=drifts[:, 4].astype(int), thickness=drifts[:, 5], thickness_fp=drifts[:, 6])
    th = pd.DataFrame({"slab_id": np.array(slab_ids)[drifts[:, 1].astype(int)], "model": np.array(MODELS)[drifts[:, 0].astype(int)],
                       "thickness_dft": drifts[:, 5], "thickness_fp": drifts[:, 6]})
    th["thickness_change"] = th.thickness_fp - th.thickness_dft
    th["thickness_change_rel"] = th.thickness_change / th.thickness_dft
    th.to_csv(OUT_THICKNESS, index=False, float_format="%.6g")

    rows = []
    for k, m in enumerate(MODELS):
        for group, sel in (("all", model_i == k), ("O", (model_i == k) & (g == 0)), ("cation", (model_i == k) & (g == 1))):
            rows += stats_rows(m, group, db[sel], slab_i[sel], d[sel], d_raw[sel], dz[sel], d_ip[sel], dz_sr[sel], d_sr[sel])
    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False, float_format="%.6g")

    lines = [f"Slab set: {n_set:,} slabs of figures/mace_omat_surface_residuals_from_initial_broken.png "
             f"(relax_init residual for all {len(MODELS)} models, |residual| <= {ABS_RESIDUAL_CUTOFF:g} eV/A^2)"]
    for reason in sorted(k for k in counts if k.startswith("dropped")):
        lines.append(f"  {reason}: {counts[reason]:,}")
    lines.append(f"  kept (converged DFT final frame, vacuum along c, >= {s3.MIN_THICKNESS:g} A thick): {counts['kept']:,} slabs "
                 f"from {len({s.rsplit('_', 4)[0] for s in slab_ids}):,} bulk compositions")
    lines.append("")
    for k, m in enumerate(MODELS):
        sel = model_i == k
        dm = drifts[drifts[:, 0] == k, 2]
        lines.append(f"{m}:")
        lines.append(f"  from-initial relaxations missing: {counts[f'{m} missing']}; unconverged: {counts[f'{m} unconverged']} "
                     f"(rerun relaxations used for {fp_info[m]} set slabs)")
        lines.append(f"  slabs used: {len(dm):,}")
        lines.append(f"  atoms at depth 0-5 A: {sel.sum():,} ({(sel & (g == 0)).sum():,} O, {(sel & (g == 1)).sum():,} cations)")
        lines.append(f"  removed drift |mean displacement| (A): mean {dm.mean():.4f}, median {np.median(dm):.4f}, "
                     f"95th percentile {np.percentile(dm, 95):.4f}, max {dm.max():.4f}")
        em = drifts[drifts[:, 0] == k, 3]
        lines.append(f"  out-of-plane strain eps (fit on atoms at depth >= {STRAIN_FIT_MIN_DEPTH:g} A; > 0: FP slab thicker than DFT): "
                     f"mean {em.mean():+.4f}, median {np.median(em):+.4f}, 5th/95th percentile {np.percentile(em, 5):+.4f} / "
                     f"{np.percentile(em, 95):+.4f}, |eps| > 1%: {(np.abs(em) > 0.01).sum():,} slabs, |eps| > 5%: {(np.abs(em) > 0.05).sum():,}")
        dt = th[th.model == m].thickness_change
        lines.append(f"  slab thickness change FP - DFT (A, > 0: expanded): mean {dt.mean():+.4f}, median {dt.median():+.4f}, "
                     f"mean |change| {dt.abs().mean():.4f}, median |change| {dt.abs().median():.4f}; "
                     f"expanded {(dt > 0).sum():,}, contracted {(dt < 0).sum():,} slabs")
    summary = "\n".join(lines)
    with open(OUT_SUMMARY, "w") as f:
        f.write(summary + "\n")
    print(summary)
    first, last = out[(out.group == "all") & (out.depth_lo == 0)], out[(out.group == "all") & (out.depth_hi == 5)]
    for m in MODELS:
        for col in ["rms_disp", "rms_disp_strain_removed", "rms_disp_normal", "rms_disp_inplane_per_axis"]:
            print(f"{m}: {col} all atoms, 0-0.25 A: {first[first.model == m][col].item():.4f} A; "
                  f"4.75-5 A: {last[last.model == m][col].item():.4f} A")
    print("DONE")


if __name__ == "__main__":
    main()
