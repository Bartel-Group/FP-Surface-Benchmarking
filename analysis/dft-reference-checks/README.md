# DFT reference checks

Two checks of the DFT bulk references used for the surface energies (SI figures). Both scripts run on a laptop from
the shipped inputs and write to the repository's `figures/`.

| Script | Figure | Input |
|---|---|---|
| `scripts/plot-mp-vs-recomputed-bulk-energies.py` | `bulk_energies_comparison_combined.png`: our recomputed bulk energies (OC22-compatible settings) vs Materials Project | `inputs/mp_vs_recomputed_bulk_energies.csv.gz` |
| `scripts/plot-reoriented-vs-standard-bulk.py` | `bulk_energy_comparison_combined.png` and `surface_energy_comparison_combined.png`: bulk and surface energies with surface-oriented vs standard bulk cells | `inputs/reoriented_vs_standard_bulk.csv.gz` |

## Inputs

**`mp_vs_recomputed_bulk_energies.csv.gz`**: one row per bulk whose recomputed DFT calculation converged (3,239
mp-ids): `queried_e_per_at`, the Materials Project GGA(+U) energy per atom, and `recomputed_e_per_at`, our energy
from `dft/*/data/results.json.gz`. The script checks the recomputed column against those files. The queried energies
are not the entries of `dft/*/data/query.json.gz` for every mp-id (for about half, that query returned a different
calculation), so they come from a separate Materials Project query; TODO: add the script that made this file.

**`reoriented_vs_standard_bulk.csv.gz`**: DFT slab frames of 8 compounds with the bulk energy per atom of the
standard Materials Project cell (`E_bulk_standard`) and of the bulk cell reoriented so that its c axis is normal to
the slab surface (`E_bulk_reoriented`), each with two k-point settings (VASP `KSPACING`, and a line density of 30),
and the surface energy computed with each bulk reference. The plots use the line-density-30 rows (102 slab frames). TODO: add the
calculations and script that made this file.
