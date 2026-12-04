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

## Done on the cluster (2026-12-04)

- **Steps 10-12 rerun** (MSI jobs 8751421-3). Every check held: the original seven columns of
  `data/11_csvs/intersection_mu_o_residuals.csv` equal the original CSV (18,443 mace-omat, 18,522 mace-mpa,
  18,487 mace-mp0 rows); `mu_O = -cleavage_diff / slope_diff` on every row to 2e-11; the step-12 log reports 18,386
  pairs, 9,291 / 9,095, medians 0.4735 / 0.1781 eV and 5.683 / 9.246 meV/A^2. The cluster has no Arial, so its
  step-12 PNG was not committed.
- **DFT-check CSV producers found and ported** (`analysis/dft-reference-checks/`, see its README):
  `build-mp-vs-recomputed-bulk-energies.py` (queried MP energies shipped as `inputs/mp_queried_bulk_energies.csv.gz`;
  `--requery` compares with today's MP) and `build-reoriented-vs-standard-bulk.py` with the eight VASP sets in
  `reoriented-bulks/`. Both reproduce the shipped tables.
- **Three r2SCAN-only bulks dropped** from the MP vs recomputed table: Nb13AgO33 (mp-1210284), KTi4O8 (mp-1211178),
  KV3O7 (mp-1211528). Their 2025 MP energy was r2SCAN, not comparable with our GGA(+U) energies. The shipped table
  is the old one without those three lines: 3,236 points, MAE 0.037 / RMSE 0.050 eV/atom (was 3,239, 0.041 / 0.133).
- The `/scratch.global/<user>/...` calc paths inside the shipped pydmclab `results.json.gz` files stay (author's
  decision).

## Remaining work (laptop)

1. **Step 12 check.** `data/11_csvs/intersection_mu_o_residuals.csv` is committed (force-added; `data/` is
   otherwise untracked). After `git pull`, run `python scripts/12-plot-intersection-mu-o-residuals.py`; the log must
   show the values above and `figures/intersection_mu_o_residuals_slope_buckets.png` must not change
   (`git status` clean). Then `git rm --cached data/11_csvs/intersection_mu_o_residuals.csv` and commit (the file
   stays on disk).
2. **MP vs recomputed bulk energy figure.** Run
   `python analysis/dft-reference-checks/scripts/plot-mp-vs-recomputed-bulk-energies.py`. It should report 3,236 pairs,
   MAE 0.0374, RMSE 0.0503, mean error 0.0241, R^2 0.9988. Commit the new `figures/bulk_energies_comparison_*.png`.
   The author replaces the SI figure and updates any N or MAE quoted in the text.
3. **Environment file.** Add an `environment.yml` (or similar). Versions used for the results: mace-torch 0.3.12,
   torch 2.9.0, pymatgen 2025.5.28, ase 3.25.0, numpy 1.26.4, pandas 2.3.0, matplotlib 3.10.3, seaborn 0.13.2,
   scipy 1.15.3, ujson 5.10.0, tqdm 4.67.1, and pydmclab at commit `40d8ed1` (github.com/Bartel-Group/pydmclab).
   mace-torch must be 0.3.12: with 0.3.13, pydmclab `40d8ed1` fails in `config_from_atoms` (unexpected
   `charges_key`). scikit-learn is no longer needed. `requests` is needed for `--requery` in
   `build-mp-vs-recomputed-bulk-energies.py`.
4. **OC22 download URLs.** The README's "Input data" table has TODO placeholders for the trajectory tarball and
   `oc22_metadata.pkl` URLs. The paper author will supply them.
5. **Delete this file**, then review the full diff and merge `cleanup`.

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
