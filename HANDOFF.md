# Handoff: preparing this repo for publication

> Working notes for whoever continues this cleanup (person or coding agent). **Delete this file before the repo is
> made public or merged for release.**

## Goal

This repo holds the minimum code needed to reproduce the results of the paper benchmarking the MACE foundation
potentials (MACE-MP-0, MACE-MPA-0, MACE-OMat-0) on OC22 oxide surface thermodynamics. It should read as if the
pipeline in `README.md` had been run once, cleanly, from the raw OC22 data:

- **Method C is the only filter method.** The paper's work switched from an earlier "Method A" filter partway
  through; nothing about Method A, or the 72-slab "rerun" set it created, belongs in this repo.
- **All paths are relative to the repo.** Inputs and outputs live in `data/` (not tracked), never in personal or
  cluster paths. No API keys in the code (the Materials Project key comes from `MP_KEY`).
- **Analyses that are not in the paper stay out.** That covers the softening analyses and the reviewer-response
  scripts (`comment-edit-scripts`).

## Where things stand (2026-12-04)

The code came from `FP-benchmarking-concise/` on the MSI cluster (`/projects/standard/cbartel/shared/projects/ocp/`;
not a git repo, no backups, never modify it). Branch `cleanup` holds the work, one commit per pipeline stage, on top
of a first commit that copied the original scripts unchanged, so `git diff 1a74e69 HEAD -- <file>` shows every
change made to a script.

Done on the cluster:

- Steps 00-16, `dft/`, `forward-pass-workflow/` and `analysis/slab-depth/` cleaned: repo-relative paths,
  Method A and rerun code removed, dead code removed, non-MACE model support removed, silent error handling made
  to fail loudly, paper thresholds made the script defaults.
- Step 01 (`01-extract-and-format-trajectories.py`) was rebuilt because the original was lost. Terminations are
  numbered in the order trajectories appear in `oc22_metadata.pkl`, which is what the original did.
- DFT bulk references ship gzipped in `dft/*/data/` (MP query, calculated structures, VASP results).
- Verified against the original outputs on the cluster: steps 01, 03, 04, 07, 08, 10 and 11 reproduce them
  exactly or to floating-point noise on test subsets. Step 06 builds the same settings as all 15 original model
  runs. The step 09 and 12-14 figures are pixel-identical to the originals, except the static surface-energy
  violin, which used an unseeded random subsample and is now seeded.

## Remaining work

1. **Merge the locally plotted figures: done for `surface-benchmarking-paper/` (2026-12-04).** The ten paper
   figures made there now each have one script in this repo (README "Figures" table). Every one was checked on
   the laptop copies of the CSVs: pixel-identical to the paper PNG, except the static surface-residual violin,
   whose subsample is now seeded (only the violin outlines change, 0.26 % of pixels). Still to do:
   - **Rerun steps 10 and 11 on the cluster.** The slope-bucket panels of step 12 read four new columns of
     `intersection_mu_o_residuals.csv` (pair slope and cleavage-energy differences), replacing the laptop-only
     `intersection_mu_o_debug_pairs.csv`. To check the rerun, compare the MACE-OMat-0 rows with
     `surface-benchmarking-paper/figure-plotting/intersection_mu_o_error_vs_slope.csv` (same 18,443 pairs; |slope
     difference| and |dft - fp relative cleavage-energy difference| should match), then rerun step 12 and compare
     with the paper figure.
   - Paper figures made in other repositories (SI): not yet collected.
   - Step 08 still writes `per_model_residuals_{initial,final}_static.csv`, which no paper figure reads any more.
2. **Environment file.** Add an `environment.yml` (or similar). Versions used for the results: mace-torch 0.3.12,
   torch 2.9.0, pymatgen 2025.5.28, ase 3.25.0, numpy 1.26.4, pandas 2.3.0, matplotlib 3.10.3, seaborn 0.13.2,
   scipy 1.15.3, ujson 5.10.0, tqdm 4.67.1, and pydmclab at commit `40d8ed1` (github.com/Bartel-Group/pydmclab).
3. **OC22 download URLs.** The README's "Input data" table has TODO placeholders for the trajectory tarball and
   `oc22_metadata.pkl` URLs. The paper author will supply them.
4. **Delete this file**, then review the full diff and merge `cleanup`.

## Data the plotting scripts read

These are produced on the cluster and are not in git; copy them to the same paths under `data/` locally (e.g. with
`scp`) to run plotting scripts.

| File | Made by | Contents |
|---|---|---|
| `data/08_csvs/per_model_residuals.csv` | step 08 | one row per sample, model and sample type (`static`, `relax_init`, `relax_final`); DFT and FP surface energies and residual |
| `data/08_csvs/per_model_residuals_initial_static.csv`, `..._final_static.csv` | step 08 | static residuals on the first / final kept DFT frame only |
| `data/08_csvs/mace_omat_correlation.csv` | step 08 | MACE-OMat-0 surface, bulk and slab residuals per sample |
| `data/08_csvs/static_{slab,bulk}_energy_residuals_mace_omat.csv.gz` | step 15 | per-atom slab and bulk energy residuals behind the static violin |
| `data/11_csvs/intersection_mu_o_residuals.csv` | step 11 | DFT and FP O chemical potential at each slab-pair crossing, and the pair's slope and cleavage-energy differences |
| `analysis/slab-depth/data/3_depth_profiles.npz`, `4_..._values.csv` | slab-depth steps 3-4 | force error and coordination vs depth |
| `analysis/slab-depth/data/5_rmsd_by_depth.csv`, `5_slab_thickness_change.csv` | slab-depth step 5 | displacement vs depth (SI) |

On the cluster these currently exist under the old layout in `FP-benchmarking-concise/` (`data/8_csvs/`,
`data/11_csvs/`, `fp-slab-forces-concise/data/`). They were made by the original scripts, whose outputs the
cleaned scripts were verified to reproduce.

## How to work

- Commit in small steps, one topic per commit, with a message that says what changed and why.
- When changing a script, check its output against the existing output (same CSV rows and values, or
  pixel-identical figures) unless the change is meant to alter it; then say what changed and why.
- Errors should stop the run: no `try/except` that prints and carries on, no silent fallbacks.
- Keep only what the paper needs. When unsure whether something is used in the paper, ask rather than keep or
  delete it.
