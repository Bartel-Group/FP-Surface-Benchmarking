# Perovskite (001) reconstructions

Main-text figure 8, `figures/relative_energies_static_vs_relaxed.png`: MACE-OMat-0 surface energies of four
stoichiometric (001) reconstructions (CE, Check, Stripe, Zigzag) of nine perovskite oxides, (a) as single points on the
DFT-relaxed slabs and (b) after MACE-OMat-0 relaxation, coloured by whether MACE-OMat-0 ranks each reconstruction
within its compound as DFT does.

## Run

From this folder (CPU is enough; step 2 takes the longest, about an hour):

```bash
python scripts/1-static-energies.py
python scripts/2-relaxed-energies.py
python scripts/3-surface-energies.py
python scripts/4-plot-relative-energies-static-vs-relaxed.py
```

| Step | Output |
|---|---|
| 1 | `data/1_static_energies.json`: MACE-OMat-0 energy per atom of each DFT slab and of its Materials Project bulk |
| 2 | `data/2_relaxed_energies.json`: the same after relaxing each slab (FIRE, fmax 0.03 eV/Å, ≤ 1,500 steps, fixed cell) |
| 3 | `data/3_surface_energies.json`: surface energy, MACE-OMat-0 rank and DFT rank of every slab, static and relaxed |
| 4 | `figures/relative_energies_static_vs_relaxed.png` |

## Inputs

- `inputs/mochizuki2023-slabs/`: the DFT-relaxed reconstructed slabs of Y. Mochizuki, H.-J. Sung, T. Gake and
  F. Oba, Chem. Mater. 35, 2047 (2023), https://doi.org/10.1021/acs.chemmater.2c03615, as
  `<mp-id>_<formula>_<reconstruction>.cif`, redistributed under CC BY 4.0 (attribution and changes in that folder's
  README).
- `inputs/mp_bulk_structures.json.gz`: the Materials Project structure of each mp-id (the bulk reference; MACE-OMat-0
  single point, not relaxed).
- The DFT ranking of the reconstructions, from the same paper, is `DFT_RANK` in step 3.

The slabs are stoichiometric, so the surface energies do not depend on μ_O.
