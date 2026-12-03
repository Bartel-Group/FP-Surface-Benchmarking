# forward-pass-workflow

Batched, SLURM-parallel evaluation of the MACE foundation potentials on the step 04 structures, called by
`scripts/06-run-fp-models.sh` (run that rather than these scripts directly).

- `prediction_workflow.py`: single-point energies and forces on given structures.
- `relaxation_workflow.py`: FIRE relaxations (cell relaxed for bulks, fixed for slabs).
- `config/mlip_config_loader.py`: default settings, overridden by `scripts/06-baseline-fp-configs.json`
  and the `section.key=value` overrides that step 06 passes with `--config-override`.
- `templates/`: the Python and SLURM scripts written into each batch directory; models are loaded through
  `pydmclab.mlp.mace` (MACE-MP-0 `medium`, MACE-MPA-0 `medium-mpa-0`, MACE-OMat-0 `medium-omat-0`).
- `utils/`: batching and prebatch reuse, script generation, SLURM submission, and result collection.

For a run directory `data/fp-evaluations/<model>/<workflow>/<data>/`, the workflow writes batch inputs and
jobs to `calcs/` and the collected results to `data/consolidated_results.json`, which step 07 reads.
