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

Done on the cluster (step numbers as they were then; the laptop work below merged steps 13-14 and renumbered
15-16 to 14-15):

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

## Done on the laptop (2026-12-04)

Every paper figure (main text and SI) now has one script in this repo; README "Figures" lists them. The laptop
versions of the plotting scripts (`surface-benchmarking-paper/`, `mbe-WF-tuning/dev/`,
`ml-surface-science/FP-surface-benchmarking/`, `ml-surface-science/relative-energy-trends/reprod-mochizuki2023/`)
were ported and checked against the paper PNGs: pixel-identical, except

- the static surface-residual violin, whose random subsample is now seeded (violin outlines only, 0.26 % of pixels);
- the RuO2(110) figure (main-text Fig. 1), deliberately changed: it plotted gamma computed at 600 K against a
  mu_O / p_O2 axis computed at 700 K. Both are now at 600 K, which moves the O^cus/O^bridge crossing from -0.82 to
  -0.69 eV (the author will update the text, which says -0.8 eV). Drawn the old way, the ported script reproduces
  the paper figure exactly.

## Remaining work

1. **Cluster tasks** (below): done 2026-12-04. A: steps 10-12 rerun on MSI (jobs 8751421-3); every check held
   (rows and original columns identical, mu_O identity to 2e-11, step-12 log values as listed). B: both producers
   found and ported (`analysis/dft-reference-checks/`). The scratch calc paths inside the shipped pydmclab
   `results.json.gz` files stay (author's decision).
   **Laptop follow-ups** (the cluster has no Arial, so figures are rendered on the laptop):
   - `data/11_csvs/intersection_mu_o_residuals.csv` is committed (force-added; `data/` is otherwise untracked) so it
     arrives with `git pull`. Rerun step 12: `figures/intersection_mu_o_residuals_slope_buckets.png` must not change.
     Then `git rm --cached` the CSV before release.
   - The MP vs recomputed bulk energy table now leaves out the 3 bulks whose Materials Project energy was r2SCAN
     only (3,236 points; MAE 0.037, RMSE 0.050 eV/atom, was 0.041 / 0.133). Rerun
     `analysis/dft-reference-checks/scripts/plot-mp-vs-recomputed-bulk-energies.py` and commit the new
     `figures/bulk_energies_comparison_*.png`; the author updates the SI figure and any N / MAE quoted in the text.
2. **Environment file.** Add an `environment.yml` (or similar). Versions used for the results: mace-torch 0.3.12,
   torch 2.9.0, pymatgen 2025.5.28, ase 3.25.0, numpy 1.26.4, pandas 2.3.0, matplotlib 3.10.3, seaborn 0.13.2,
   scipy 1.15.3, ujson 5.10.0, tqdm 4.67.1, and pydmclab at commit `40d8ed1` (github.com/Bartel-Group/pydmclab).
   mace-torch must be 0.3.12: with 0.3.13, pydmclab `40d8ed1` fails in `config_from_atoms` (unexpected
   `charges_key`). scikit-learn is no longer needed.
3. **OC22 download URLs.** The README's "Input data" table has TODO placeholders for the trajectory tarball and
   `oc22_metadata.pkl` URLs. The paper author will supply them.
4. **Delete this file**, then review the full diff and merge `cleanup`.

## Cluster tasks (for the agent on MSI)

Work in a clone of this repo on branch `cleanup` (`git pull` first). Never modify `FP-benchmarking-concise/`
(`/projects/standard/cbartel/shared/projects/ocp/`); read from it only. Commit and push results to `cleanup`; data
outputs stay untracked under `data/`.

### A. Rerun steps 10, 11 and 12

Steps 10 and 11 now also record, for every slab pair, the slope and intercept differences of its two surface-energy
lines; step 12 (the mu_O^crit violin + slope-bucket figure) reads them as four new columns of
`data/11_csvs/intersection_mu_o_residuals.csv` (`dft_/fp_slope_difference_o_per_a2`,
`dft_/fp_relative_cleavage_energy_difference_ev_per_a2`). The code was tested on the laptop only.

1. Step 10 reads `data/07_merged_fp_jsons/`. If that does not exist in the clone, link the existing merged JSONs
   (read-only use): `ln -s <ocp>/FP-benchmarking-concise/data/7_merged_fp_jsons data/07_merged_fp_jsons`.
2. From `scripts/`: `j=$(sbatch --parsable 10-sub-compute-intersection-phase-diagrams.sh)`, then
   `j=$(sbatch --parsable --dependency=afterok:$j 11-sub-extract-intersection-mu-o.sh)`, then
   `sbatch --dependency=afterok:$j 12-sub-plot-intersection-mu-o-residuals.sh`. Steps 10 and 11 now stop on any
   worker error; check `logs/`.
3. Checks, all of which must hold:
   - The original seven columns of the new `data/11_csvs/intersection_mu_o_residuals.csv` equal
     `FP-benchmarking-concise/data/11_csvs/intersection_mu_o_residuals.csv` (same rows; sort both by
     model, composition, mpid, pair_id): 18,443 mace-omat, 18,522 mace-mpa and 18,487 mace-mp0 rows.
   - On every row, `dft_mu_o_ev == -dft_relative_cleavage_energy_difference_ev_per_a2 /
     dft_slope_difference_o_per_a2` and the same for `fp_` (to ~1e-9).
   - The step-12 log reports 18,386 common pairs, 9,291 pairs with |delta Gamma_O| <= 0.028 and 9,095 above, and
     medians |delta mu_O^crit| 0.4735 / 0.1781 eV and cleavage-energy error 5.683 / 9.246 meV/A^2 (these are the
     values the paper figure was made with).
4. Report the results. The author copies the new `data/11_csvs/intersection_mu_o_residuals.csv` to the laptop
   and reruns step 12: the tracked `figures/intersection_mu_o_residuals_slope_buckets.png` was made from a CSV built
   on the laptop from the old step-11 CSV and the per-pair slope CSV, and must not change (`git status` clean).

### B. Find the producers of the two shipped DFT-check CSVs

`analysis/dft-reference-checks/inputs/` ships two CSVs whose producing scripts are not on the laptop (see that
folder's README). Search the cluster project directories (e.g. `grep -rl` in `/projects/standard/cbartel/shared/
projects/ocp/` and the author's home and scratch) for the column names and file names:

- `mp_vs_recomputed_bulk_energies.csv.gz` was `bulk_energies_comparison.csv` with columns `composition, mpid,
  queried_e_per_at, recomputed_e_per_at` (3,239 converged bulks; the queried values are Materials Project GGA(+U)
  energies, which for ~1,600 mp-ids are not the entries in `dft/*/data/query.json.gz`).
- `reoriented_vs_standard_bulk.csv.gz` was `surface_energy_comparison_paired.csv` (and `..._clean.csv`) with
  columns `E_bulk_reoriented, E_bulk_standard, surf_energy_reoriented, surf_energy_standard, kpoint_setting,
  u_setting` (8 compounds; VASP runs of reoriented and standard bulk cells, two k-point settings).

For each, add the producing script (and the VASP launch/collect scripts and compiled results of the reoriented-cell
calculations, gzipped, if they exist) under `analysis/dft-reference-checks/`, cleaned to repo paths and `MP_KEY`,
check that it reproduces the shipped CSV, and replace the TODOs in that README. If nothing is found, report that.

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

The RuO2, perovskite and DFT-check analyses under `analysis/` run from their tracked `inputs/` on a laptop.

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
