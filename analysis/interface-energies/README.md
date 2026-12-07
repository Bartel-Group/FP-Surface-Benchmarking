# Interface energies

MACE-OMat-0 interfacial energies of 65 perovskite (001)/(001) interfaces compared with DFT (SI figure). The script
runs on a laptop from the shipped inputs and writes to the repository's `figures/`.

| Script | Figure | Input |
|---|---|---|
| `scripts/plot-interfacial-energies-dft-vs-mace.py` | `interfacial_energy_dft_vs_mace_omat_combined.png`: (a) parity plot and (b) histogram of MACE-OMat-0 - DFT interfacial energies | `inputs/dft_interfaces.json.gz`, `inputs/mace_omat_interfaces.json.gz` |

## Inputs

**`dft_interfaces.json.gz`**: the post-processed DFT (GGA static, pydmclab) results of the 65 interfaces, keyed
`<space group>--<compound 1>_<facet>--<compound 2>_<facet>--<magnetic configuration>--<calculation>`. Each entry
holds the structure and, in `results.gamma`, the interfacial energy in eV/A^2.

**`mace_omat_interfaces.json.gz`**: the MACE-OMat-0 results for the same interfaces, keyed
`<compound 1>_<mp-id>_<facet>_<compound 2>_<mp-id>_<facet>`, with the relaxed structure and the interfacial energy
(`gamma`, eV/A^2).

The script matches the two by compound and facet pair (it stops if any interface is missing from either file) and
plots the energies in meV/A^2: N = 65, MAE 12.9, median absolute error 4.7, RMSE 24.4, mean error -2.6 meV/A^2,
R^2 0.926.
