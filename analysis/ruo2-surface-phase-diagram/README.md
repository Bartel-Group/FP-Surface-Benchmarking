# RuO2(110) surface phase diagram

Main-text figure 1, `figures/RuO2-surface-energies-dft-mace-stability-lines.png`:

- (a) DFT surface energies γ(μ_O) of RuO2(110)-O^cus (O-rich), -O^bridge (stoichiometric) and -Ru (O-poor), with
  Γ_O, the O^cus cleavage energy and μ_O^crit (O^cus/O^bridge crossing, −0.69 eV) marked.
- (b) an illustration of how an error in the relative cleavage energy moves μ_O^crit: the stable-termination
  envelope from DFT (solid) and from illustrative "FP" lines (dashed).

## Run

From this folder:

```bash
python scripts/1-illustrative-fp-energies.py      # MACE-MPA-0; seconds on a CPU
python scripts/2-plot-surface-phase-diagram.py
```

## Inputs and method

`inputs/dft_results.json.gz`: VASP results (structure, energy per atom, convergence) for the RuO2(110) slabs of the
three terminations (`"0"` O^cus, Ru18O38; `"1"` O^bridge, Ru20O40; `"2"` Ru, Ru20O38) and the RuO2 bulk reference
cell (`"reference-bulk"`, Ru4O8), all with the OC22-compatible settings. These calculations were run outside this
repository and are shipped compiled.

γ is computed with pydmclab `SlabTools` at T = 600 K over p_O2 = 10^-25 to 10^20 atm and plotted against μ_O at the
same T and p_O2 (γ as a function of μ_O does not depend on T; T only sets the p_O2 axis). The bulk reference is the
RuO2 cell scaled to the slab's Ru count.

The "FP" lines of panel (b) are an illustration, not a benchmark result: step 1 takes MACE-MPA-0 single points on the
DFT structures and adds a fixed energy per atom to each (`OFFSETS` in the script); step 2 draws their envelope shifted
by −0.1 eV in μ_O, with the O^bridge line raised by 5 meV/Å².
