# fp-slab-forces-concise

Minimal workflow for `figures/force_error_and_coordination_by_depth.png`: foundation-potential force error and cation–O coordination
vs depth below the surface, on the relaxed (last, converged) frames of DFT slab relaxations at least 10 Å
thick.

Inputs (read-only): `FP-benchmarking-concise/data/7_merged_fp_jsons` (DFT structures, forces, merged FP
energies) and `FP-benchmarking-concise/FP-evaluations/<model>/prediction/all-slabs/data/consolidated_results.json`
(FP forces).

## Run

From `scripts/`:

```bash
j1=$(sbatch --parsable 1-sub-dft-last-frames.sh)
j2=$(sbatch --parsable --dependency=afterok:$j1 2-sub-fp-last-frame-forces.sh)
sbatch --dependency=afterok:$j2 3-sub-depth-profiles.sh
```

then, when step 3 has finished (or to redo steps 3–4 from `data/` alone: `sbatch 3-sub-depth-profiles.sh`, then):

```bash
python 4-plot-force-error-and-coordination-by-depth.py
```

Step 1 skips compositions whose output already exists (so failed tasks can simply be resubmitted); delete
`data/1_dft_last_frames/` before rerunning it after changing the code or inputs.

Only steps 1–2 read the shared inputs; `data/` then holds everything else needed, so steps 3–4 can be rerun
(and checked) from this folder alone (~170 MB).

Environment: the `uma` conda env (numpy, pandas, pymatgen, ase, matplotlib). Logs go to `calcs/`.

## Steps

| Script | Output |
|---|---|
| `1-dft-last-frames.py` | `data/1_dft_last_frames/<composition>.json.gz`: each slab's last-frame structure, DFT forces and stored FP energies, and the DFT bulk cell of every mp-id |
| `2-fp-last-frame-forces.py` | `data/2_fp_last_frame_forces/<model>.npz`: FP forces of those frames |
| `3-depth-profiles.py` | `data/3_depth_profiles.npz`: depth, coordination and force error computed from steps 1–2; per-composition sums vs depth for the kept slabs |
| `4-plot-force-error-and-coordination-by-depth.py` | `figures/force_error_and_coordination_by_depth.png` and `data/4_force_error_and_coordination_by_depth_values.csv` (every plotted value) |
| `5-rmsd-by-depth.py` (`sbatch 5-sub-rmsd-by-depth.sh`, independent of steps 1–4) | `data/5_rmsd_by_depth.csv`: displacement of FP from-initial relaxations from the DFT-relaxed slab, per model, group (all / O / cation) and depth bin; `data/5_rmsd_by_depth_summary.txt`; `data/5_slab_thickness_change.csv` (FP − DFT slab thickness per slab and model); `data/5_per_atom_displacements.npz` (per-atom values, for checks) |

## Methods

**Data.** DFT slab relaxation trajectories of oxide surfaces from OC22 (VASP, PBE+U, all atoms relaxed),
as merged in `7_merged_fp_jsons`. OC22 does not provide bulk references, so for each slab's parent mp-id
we took the Materials Project structure and relaxed it ourselves with VASP using the same pseudopotentials
as OC22; these DFT bulk cells are the reference for coordination (below). Foundation-potential
(FP) forces and energies for every trajectory frame come from single-point predictions with MACE-MP-0,
MACE-MPA-0 and MACE-OMat-0 (checkpoints `medium`, `medium-mpa-0` and `medium-omat-0`) on the DFT frame
structures.

**Frame selection.** For each slab (bulk composition, mp-id, Miller index, termination) we take the last frame of
its DFT relaxation that has an FP prediction from all three models and has its vacuum gap along the third
cell vector (the widest empty gap, measured perpendicular to the other two cell vectors, lies along c).
Each model's FP energy for that frame must equal the energy stored in the merged JSON, which confirms the
FP forces belong to the right frame.

**Filters.** A slab is kept if (i) its final frame is converged, i.e. the largest per-atom DFT force
magnitude |F_DFT| = (Fx² + Fy² + Fz²)^½ is below 0.05 eV/Å, the OC22 convergence criterion, and (ii) it is
at least 10 Å thick in that frame, so that every kept slab has atoms at all depths from 0 to 5 Å from both
surfaces. Of 13,759 slabs, 13,125 are converged and 9,913 (from 2,314 bulk compositions) pass both filters.

**Depth.** The surface normal is n = (a × b)/|a × b|, where a and b are the in-plane cell vectors. The slab
is made whole across the periodic boundary by cutting at the middle of the vacuum gap in the fractional c
coordinate, and each atom's height is h = r · n. Depth is the distance to the nearer outermost atomic
plane, d = min(h_max − h, h − h_min), and thickness is h_max − h_min.

**Coordination.** Only cation–O bonds are counted. For each mp-id and cation element M, the bond cutoff is
1.4 × the shortest M–O distance in the DFT bulk cell. A cation's coordination number (CN) is the number of
O atoms within its cutoff; an O's CN is the number of cations within the cutoff of each cation–O pair (the
cutoff of that pair's cation). The bulk reference is the mean CN of the same element in the same mp-id's bulk
cell, computed the same way. The plotted quantity is each atom's CN divided by that reference (fraction of
bulk). Atoms of elements with no O neighbour in the bulk have no value and are left out (160 of 664,558 atoms).

**Force error.** For each atom and model, the force error is the magnitude of the force-error vector,
|ΔF| = (ΔFx² + ΔFy² + ΔFz²)^½ with ΔF = F_FP − F_DFT (eV/Å). Panel a marks the OC22 convergence
criterion (0.05 eV/Å) as a dashed line. The frames are relaxed DFT structures, so the DFT forces themselves are small
(largest per-atom magnitude below 0.05 eV/Å).

**Binning and averaging.** Atoms with depth 0–5 Å are grouped in 0.25 Å bins (664,558 atoms: 362,716 O and
301,842 cations). Each plotted point is the mean over all atoms in its bin, pooled over all kept slabs:
force error |ΔF| per model over all atoms (panel a), and the coordination fraction of cations (panel b).

**Displacement (step 5).** Step 5 uses the Method C data and its own slab set: the 13,023 slabs of
`FP-benchmarking-concise/figures/mace_omat_surface_residuals_from_initial_broken.png`, i.e. the slabs with a converged
from-initial relaxation (surface-energy residual, |residual| ≤ 1 eV/Å²) for all three models. The DFT-relaxed
reference is each slab's final DFT frame in `data/7_merged_fp_jsons` (all converged, largest |F_DFT| < 0.05 eV/Å);
slabs at least 10 Å thick in that frame are kept (9,836 slabs from 2,300 bulk compositions; 659,212 atoms at depth
0–5 Å: 359,445 O and 299,767 cations). The FP-relaxed structure is the final structure of each model's relaxation
started from the DFT initial frame (FIRE, fmax 0.03 eV/Å, fixed cell), with the 72 slabs of the Method C rerun set
taken from `initial-step-slabs-rerun`, as in the merged JSONs; each final energy is checked against the merged JSON.
Per atom, the displacement vector is r_FP − r_DFT with the fractional difference wrapped to [−0.5, 0.5) (minimum
image in the DFT cell, which the FP relaxation does not change). Because all atoms are free, the slab's mean
displacement vector (rigid drift) is subtracted before taking the magnitude d; raw values are also reported. Depth
and bins are as above, on the DFT-relaxed slab, and each value pools all atoms in its bin: mean d, median d and
RMSD = ⟨d²⟩^½. The drift-removed displacement is also split into its component along n (`rms_disp_normal`) and its
in-plane part, reported per axis (`rms_disp_inplane_per_axis` = (⟨d_ip²⟩/2)^½) so the two compare directly. Because
the cell is fixed in-plane but free along n, an interlayer-spacing error accumulates from the slab centre outwards;
to remove it, a uniform out-of-plane strain dz = a + ε(h − h_centre) is fitted per slab on the atoms at depth ≥ 2.5 Å
and subtracted from every atom (`*_strain_removed` columns; ε per slab in `5_per_atom_displacements.npz`). Slab
expansion / contraction is the change in thickness along n, FP − DFT (positive: expanded), with the DFT thickness
from the unwrapped DFT slab and the FP heights taken as h_DFT + Δr·n from the minimum-image displacements.

**Numbers behind the figure.** Slabs are grouped by the composition of the bulk they were cut from (one
merged JSON per composition), whatever the slab's own stoichiometry; a bulk composition can have several
polymorphs (mp-ids), each with several slabs.

| | Slabs | Bulk compositions | Atoms |
|---|---|---|---|
| Final frames of all slab relaxations | 13,759 | 2,563 | 1,206,792 |
| Converged (largest \|F_DFT\| < 0.05 eV/Å) | 13,125 | 2,489 | 1,149,319 |
| Converged and ≥ 10 Å thick (used) | 9,913 | 2,314 (2,884 polymorphs, i.e. mp-ids) | 917,241 |
| Atoms at depth 0–5 Å in the used slabs (plotted) | | | 664,558 (362,716 O, 301,842 cations) |
