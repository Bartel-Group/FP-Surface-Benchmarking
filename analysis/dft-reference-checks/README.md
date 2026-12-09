# DFT reference checks

Two checks of the DFT bulk references used for the surface energies (SI figures). Both scripts run on a laptop from
the shipped inputs and write to the repository's `figures/`.

| Script | Figure | Input |
|---|---|---|
| `scripts/plot-mp-vs-recomputed-bulk-energies.py` | `bulk_energies_comparison_combined.png`: our recomputed bulk energies (OC22-compatible settings) vs Materials Project | `inputs/mp_vs_recomputed_bulk_energies.csv.gz` |
| `scripts/plot-reoriented-vs-standard-bulk.py` | `bulk_energy_comparison_combined.png` and `surface_energy_comparison_combined.png`: bulk and surface energies with surface-oriented vs standard bulk cells | `inputs/reoriented_vs_standard_bulk.csv.gz` |

The two input tables are made by `scripts/build-mp-vs-recomputed-bulk-energies.py` and
`scripts/build-reoriented-vs-standard-bulk.py` (the second needs pydmclab), described below.

## Inputs

**`mp_vs_recomputed_bulk_energies.csv.gz`**: one row per bulk whose recomputed DFT calculation converged and whose
Materials Project energy is GGA or GGA+U (3,236 mp-ids): `queried_e_per_at`, the Materials Project energy per atom,
and `recomputed_e_per_at`, our energy from `dft/*/data/results.json.gz`. The plotting script checks the recomputed
column against those files. `scripts/build-mp-vs-recomputed-bulk-energies.py` builds it (to `data/`) and checks it
against the shipped file.

The queried energy is the uncorrected energy per atom of the mp-id's Materials Project computed structure entry,
taking GGA if present, else GGA+U (2,207 GGA, 1,029 GGA+U). Three converged bulks had only an r2SCAN entry in the
query, Nb13AgO33 (mp-1210284), KTi4O8 (mp-1211178) and KV3O7 (mp-1211528); an r2SCAN energy is not comparable with
our GGA(+U) energy (2.8-5.3 eV/atom apart), so they are left out. An earlier version of the figure included them
(3,239 points; mean absolute difference 0.041, RMSE 0.133 eV/atom, against 0.037 and 0.050 without them).

The queried energies are not the entries of `dft/*/data/query.json.gz` for every mp-id (for about half, that query
returned a different calculation): they come from a separate query of all OC22 mp-ids made in July 2025, shipped as
`inputs/mp_queried_bulk_energies.csv.gz` (with the functional and entry id of each, the three r2SCAN ones included).
`--requery` fetches them again (needs `MP_KEY`) and reports what changed; in December 2026, 11 mp-ids had no entry,
12 GGA(+U) energies differed by up to 0.065 eV/atom, and the three mp-ids above had a GGA(+U) entry.

**`reoriented_vs_standard_bulk.csv.gz`**: DFT slab frames of 8 compounds with the bulk energy per atom of the
standard Materials Project cell (`E_bulk_standard`) and of the bulk cell reoriented so that its c axis is normal to
the slab surface (`E_bulk_reoriented`), each with two k-point settings (VASP `KSPACING`, and a line density of 30),
and the surface energy computed with each bulk reference. The plots use the line-density-30 rows (102 slab frames).
`scripts/build-reoriented-vs-standard-bulk.py` builds it (to `data/`) and checks it against the shipped file (same
rows and values; it also fills `E_slab` on the 12 rows without a reoriented bulk, which the shipped file leaves empty).

It reads the bulk calculations in `reoriented-bulks/` and the slab frames in `inputs/reoriented_bulk_slab_frames.json.gz`:
the first and last DFT frame of every termination of these slabs, taken from the OC22 composition JSONs of an earlier
version of this pipeline (before the Method C filter). With `--slab-json-dir data/04_filtered_dft_jsons` the frames
come from this pipeline's step 04 instead; that gives 110 line-density-30 pairs instead of 102 (more terminations of
BaNiO3, CaCuO2 and SrO2, none of BaO (211)) and a mean absolute surface-energy difference of 0.41 instead of
0.38 meV/A^2 (maximum 1.67 meV/A^2 in both).

## Reoriented bulk calculations

`reoriented-bulks/` holds the eight VASP (pydmclab) sets behind that table, `<bulk>-<kpoints>-<u>`: standard or
reoriented cells, KSPACING or line density 30, and GGA+U (AlVO4, BaNiO3, NiO, NiTiO3; Ni 6.2, V 3.25 eV) or GGA
(BaAlO3, BaO, CaCuO2, SrO2). Each set's `data/` ships the calculated structures, the compiled results and, for the
standard sets, the Materials Project query (gzipped). `launcher.py` (via `sub_launcher.sh <set> [--launch]`) prepares
and runs a set with the settings of the original runs (configs identical); `generate-reoriented-bulks.py` makes the
reoriented cells from the relaxed standard KSPACING bulks (it reproduces the shipped structures).
