# FP-Surface-Benchmarking

Code to reproduce the benchmark of the MACE foundation potentials (MACE-MP-0, MACE-MPA-0, MACE-OMat-0) on the
surface energies and surface thermodynamics of the clean oxide slabs in the Open Catalyst 2022 (OC22) dataset.

The pipeline starts from the raw OC22 DFT relaxation trajectories, adds DFT bulk references, filters the
trajectories, evaluates the three models (single points and relaxations), and computes surface-energy residuals,
the O chemical potentials at which slabs cross (surface phase diagrams), and the figures.

## Repository layout

```
scripts/                  pipeline steps 00-16 (Python scripts and their SLURM submit scripts)
dft/                      DFT bulk reference calculations (VASP via pydmclab) and their shipped results
forward-pass-workflow/    batched SLURM evaluation of the MACE models (used by step 06)
analysis/slab-depth/      force error, coordination and displacement vs depth below the surface
analysis/ruo2-surface-phase-diagram/, analysis/perovskite-reconstructions/, analysis/dft-reference-checks/,
                          analysis/interface-energies/
                          the RuO2(110) example, the perovskite reconstruction rankings, the DFT reference checks and the interface energies
data/                     all inputs and outputs (created by the pipeline; not tracked)
figures/                  every paper figure, from the scripts below (tracked)
logs/                     job logs (not tracked)
```

## Requirements

`conda env create -f environment.yml` creates the environment used for the results: Python 3.10, mace-torch 0.3.12,
torch 2.9.0, pymatgen 2025.5.28, ase 3.25.0, numpy 1.26.4, pandas 2.3.0, matplotlib 3.10.3, seaborn 0.13.2 and
[pydmclab](https://github.com/Bartel-Group/pydmclab) at commit `40d8ed1` (which does not run with mace-torch
0.3.13). The figures use the Arial font.

The submit scripts are written for the Minnesota Supercomputing Institute; change the `#SBATCH` account and
partition lines (and `dft/launcher.py`, `scripts/06-baseline-fp-configs.json`) for another cluster.

## Input data

Download into `data/raw/` (from the OC22 section of the fairchem
[DATASET.md](https://github.com/facebookresearch/fairchem/blob/oc22/DATASET.md)):

| File | URL | md5 |
|---|---|---|
| `oc22_trajectories.tar.gz` (34 GB; 80 GB extracted) | https://dl.fbaipublicfiles.com/opencatalystproject/data/oc22/oc22_trajectories.tar.gz | `977b6be1cbac6864e63c4c7fbf8a3fce` |
| `oc22_metadata.pkl` | https://dl.fbaipublicfiles.com/opencatalystproject/data/oc22/oc22_metadata.pkl | `13dc06c6510346d8a7f614d5b26c8ffa` |

The OC22 dataset (Tran et al., ACS Catal. 13, 3066 (2023)) is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The DFT bulk references are included in `dft/*/data/` (gzipped): the Materials Project query, the structures that
were calculated, and the compiled VASP results. Step 03 reads them directly, so the VASP calculations do not have to
be rerun.

## Running the pipeline

Run the submit scripts from `scripts/` (`sbatch <script>`), each after the previous step has finished.

| Step | Command | Output |
|---|---|---|
| 00 | `sbatch 00-sub-extract-oc22.sh` | `data/raw/oc22_trajectories/` |
| 01 | `sbatch 01-sub-extract-and-format-trajectories.sh` | `data/01_composition_jsons/`: the 14,948 clean-slab trajectories, one JSON per bulk composition (2,768) |
| 02 | `python 02-prepare-dft-inputs.py` | `dft/*/data/mpids_*.txt`: bulks to calculate, with and without Hubbard U |
| (dft) | optional, see below | `dft/*/data/results.json` |
| 03 | `sbatch 03-sub-merge-dft.sh` | `data/03_merged_dft_jsons/`: bulk references and DFT surface energies |
| 04 | `sbatch 04-sub-filter-outliers-and-extract-strucs.sh` | `data/04_filtered_dft_jsons/`, `data/04_strucs/`: filtered trajectories and FP input structures |
| 05 | `sbatch 05-create-prebatches.sh` | `data/fp-evaluations/prebatched-data/` |
| 06 | `./06-run-fp-models.sh <model> <workflow> <data>` (see below) | `data/fp-evaluations/<model>/<workflow>/<data>/` |
| 07 | `sbatch 07-sub-merge-fp-results.sh` | `data/07_merged_fp_jsons/`: DFT and FP energies and surface energies |
| 08 | `sbatch 08-sub-extract-residual-csvs.sh` | `data/08_csvs/`: surface-energy residuals |
| 09 | `sbatch 09-sub-plot-mace-omat-*.sh` (two scripts) | surface-energy residual and initial-vs-final figures |
| 10 | `sbatch 10-sub-compute-intersection-phase-diagrams.sh` | `data/10_intersection_phase_diagrams/` |
| 11 | `sbatch 11-sub-extract-intersection-mu-o.sh` | `data/11_csvs/intersection_mu_o_residuals.csv`: mu_O at each slab-pair crossing, with the pair's slope and cleavage-energy differences |
| 12-13 | `sbatch 12-sub-*.sh`, `13-sub-*.sh` | O chemical potential residual, pressure-ratio and temperature-difference figures |
| 14 | `sbatch 14-sub-count-dft-stats.sh` | `data/14_dft_stats/`: dataset counts |
| 15 | `sbatch 15-sub-extract-static-energy-residuals.sh` | `data/08_csvs/static_*_energy_residuals_mace_omat.csv.gz`: per-atom slab and bulk energy residuals |
| 16 | `sbatch 16-sub-plot-mace-omat-bulk-slab-energy-residuals.sh` | per-atom bulk and slab energy residual figures |

**Step 04 (filtering).** A slab trajectory is kept if the largest per-atom DFT force on its final frame is below
0.05 eV/Å (the OC22 criterion). Within kept trajectories, steps are removed whose DFT surface energy has a modified
Z score above 5 (median and MAD over all steps of the force-converged slabs) or deviates by more than 0.05 eV/Å² from
the 3-step rolling median. A trajectory whose final frame is removed is dropped entirely.

**Step 06 (FP models).** For each model (`mace-mp0`, `mace-mpa`, `mace-omat`), run

```
./06-run-fp-models.sh <model> prediction all-slabs     # single point on every kept DFT frame
./06-run-fp-models.sh <model> prediction bulk          # single point on the DFT-relaxed bulks
./06-run-fp-models.sh <model> relaxation bulk          # cell relaxed
./06-run-fp-models.sh <model> relaxation initial-step-slabs
./06-run-fp-models.sh <model> relaxation final-step-slabs
```

and, when the jobs have finished, the same commands with `collect-only` as a fourth argument. Relaxations use FIRE
with fmax = 0.03 eV/Å and at most 1,500 steps; slab cells are fixed. `setup-only` prepares a run without submitting it.

**DFT bulk references (optional).** To redo the VASP calculations, run from `dft/`
`sbatch sub_launcher.sh with-u-vals --launch` and `sbatch sub_launcher.sh without-u-vals --launch`, then rerun
the launcher without `--launch` when the jobs finish to compile `results.json`. The shipped `query.json.gz` and
`strucs.json.gz` are reused, so the calculated structures are the same as in the paper.

**Materials Project API key.** No key is stored in this repository. A key is only needed to query Materials
Project again (i.e. if `dft/*/data/query.json.gz` is removed); add your own with `export MP_KEY=<your key>` before
running `dft/launcher.py`.

## Figures

Each figure in the paper is made by one script, and all of them write to `figures/` at the top of the repository,
where the paper figures (and the single panels the combined figures are assembled from) are tracked. The plotting
scripts only read the CSVs under `data/`, so they can be rerun on a laptop once those are copied over.

| Figure | Script |
|---|---|
| `mace_omat_surface_residuals_static_broken.png`, `mace_omat_surface_residuals_from_initial_broken.png` | `scripts/09-plot-mace-omat-surface-residuals.py` |
| `mace_omat_initial_vs_final_combined.png` | `scripts/09-plot-mace-omat-initial-vs-final-surface-energies.py` |
| `intersection_mu_o_residuals_slope_buckets.png` | `scripts/12-plot-intersection-mu-o-residuals.py` |
| `intersection_mu_o_pressure_temperature_combined.png`, `intersection_mu_o_thermochem_fit.png` | `scripts/13-plot-intersection-mu-o-pressure-temperature.py` |
| `mace_omat_residuals_from_initial_bulk_slab_residuals_combined.png`, `mace_omat_static_bulk_slab_residuals_combined.png` | `scripts/16-plot-mace-omat-bulk-slab-energy-residuals.py` |
| `force_error_and_coordination_by_depth.png` | `analysis/slab-depth/scripts/4-plot-force-error-and-coordination-by-depth.py` |
| `thickness_change_and_rmsd_by_depth.png` | `analysis/slab-depth/scripts/6-plot-thickness-change-and-rmsd.py` |
| `RuO2-surface-energies-dft-mace-stability-lines.png` | `analysis/ruo2-surface-phase-diagram/scripts/2-plot-surface-phase-diagram.py` |
| `relative_energies_static_vs_relaxed.png` | `analysis/perovskite-reconstructions/scripts/4-plot-relative-energies-static-vs-relaxed.py` |
| `bulk_energies_comparison_combined.png` | `analysis/dft-reference-checks/scripts/plot-mp-vs-recomputed-bulk-energies.py` |
| `bulk_energy_comparison_combined.png`, `surface_energy_comparison_combined.png` | `analysis/dft-reference-checks/scripts/plot-reoriented-vs-standard-bulk.py` |
| `interfacial_energy_dft_vs_mace_omat_combined.png` | `analysis/interface-energies/scripts/plot-interfacial-energies-dft-vs-mace.py` |

The violins of the static surface-energy residuals are drawn from a fixed-seed random subsample of 50,000 values per
model; all other figures use every value.

## Slab depth analysis

`analysis/slab-depth/` computes the FP force error and cation–O coordination versus depth below the surface
(steps 1–4), and the slab thickness change and displacement of the FP-relaxed atoms from the DFT-relaxed slab
versus depth (steps 5–6). It reads
`data/07_merged_fp_jsons`, `data/08_csvs` and `data/fp-evaluations`; see its README.

## Other analyses

Each runs on a laptop from the inputs shipped in its folder; see its README.

- `analysis/ruo2-surface-phase-diagram/`: RuO2(110) surface phase diagram from DFT slab energies (main-text figure 1).
- `analysis/perovskite-reconstructions/`: MACE-OMat-0 ranking of stoichiometric perovskite (001) reconstructions
  against DFT, static and relaxed (main-text figure 8).
- `analysis/dft-reference-checks/`: recomputed vs Materials Project bulk energies, and reoriented vs standard bulk
  cells (SI).
- `analysis/interface-energies/`: MACE-OMat-0 vs DFT interfacial energies of perovskite (001)/(001) interfaces (SI).
