"""DFT bulk reference calculations (VASP via pydmclab) for the OC22 bulks.

Usage (pydmclab expects to run from a <set>/scripts directory; sub_launcher.sh does this):
    cd dft/with-u-vals/scripts    && python ../../launcher.py with-u-vals    [--launch]
    cd dft/without-u-vals/scripts && python ../../launcher.py without-u-vals [--launch]

with-u-vals:    GGA+U for bulks containing Co, Cr, Fe, Mn, Mo, Ni, V or W (mp-ids from step 02)
without-u-vals: GGA for all other bulks

Each set's data/ directory ships the Materials Project query (query.json.gz), the structures that were
calculated (strucs.json.gz) and the compiled VASP results (results.json.gz) used by step 03. If query.json /
strucs.json are missing they are unpacked from the .gz files, so a rerun uses the same structures and needs no
Materials Project API key. Without the .gz files, set MP_KEY to query Materials Project; mp-ids that the query does
not return are left out.

Calculations are written to <set>/calcs/. Without --launch the calculation directories and submission scripts
are prepared but not submitted; rerun the launcher after the jobs finish to compile results.json.
"""

import argparse
import gzip
import os
import shutil

import pydmclab.hpc
from pydmclab.data.configs import load_base_configs
from pydmclab.hpc.helpers import (
    get_analysis_configs,
    get_gs,
    get_launch_configs,
    get_launch_dirs,
    get_query,
    get_results,
    get_slurm_configs,
    get_strucs,
    get_sub_configs,
    get_thermo_results,
    get_vasp_configs,
    purge_bad_vasp_o_files,
    submit_calcs,
)
from pydmclab.utils.handy import write_json

DFT_DIR = os.path.dirname(os.path.realpath(__file__))

# Hubbard U values (eV) for the with-u-vals set
U_VALUES = {"Co": 3.32, "Cr": 3.7, "Fe": 5.3, "Mn": 3.9, "Mo": 4.38, "Ni": 6.2, "V": 3.25, "W": 6.2}

SETS = {
    "with-u-vals": {"mpids_file": "mpids_with_u.txt", "xc": "ggau", "incar": {"NELM": 60, "LDAUU": U_VALUES}},
    "without-u-vals": {"mpids_file": "mpids_without_u.txt", "xc": "gga", "incar": {"NELM": 60}},
}


def unpack_if_missing(data_dir, name):
    path = os.path.join(data_dir, name)
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        with gzip.open(path + ".gz", "rb") as fin, open(path, "wb") as fout:
            shutil.copyfileobj(fin, fout)


def build_configs(xc, incar_mods):
    configs = load_base_configs()
    configs.update(
        get_vasp_configs(
            standard="dmc",
            dont_relax_cell=False,
            incar_mods={"all-all": incar_mods},
            kpoints_mods={"all-all": {"line_density": [30, 30, 30], "force_gamma": True}},
            potcar_mods=None,
            flexible_convergence_criteria=False,
            compare_static_and_relax_energies=0.1,
            special_functional=False,
            COHPSteps=2000,
            reciprocal_kpoints_density_for_lobster=100,
            bandstructure_symprec=0.1,
            bandstructure_kpoints_line_density=20,
        )
    )
    configs.update(
        get_slurm_configs(
            total_nodes=1,
            cores_per_node=8,
            walltime_in_hours=95,
            mem_per_core="all",
            partition="msismall,msidmc",
            error_file="log.e",
            output_file="log.o",
            account="cbartel",
        )
    )
    configs.update(
        get_sub_configs(
            relaxation_xcs=[xc],
            static_addons={},
            prioritize_relaxes=True,
            start_with_loose=False,
            custom_calc_list=None,
            restart_these_calcs=None,
            submit_calculations_in_parallel=True,
            machine="msi",
            mpi_command="mpirun",
            vasp_version=6,
        )
    )
    configs.update(get_launch_configs(n_afm_configs=0, override_mag=False, ID_specific_vasp_configs=None))
    configs.update(
        get_analysis_configs(
            only_calc="static",
            only_xc=None,
            analyze_structure=True,
            analyze_mag=False,
            analyze_charge=False,
            analyze_dos=False,
            analyze_bonding=False,
            analyze_phonons=False,
            exclude=None,
            remake_results=False,
            verbose=False,
        )
    )
    return configs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("set", choices=sorted(SETS))
    parser.add_argument("--launch", action="store_true", help="submit the VASP jobs")
    args = parser.parse_args()
    settings = SETS[args.set]

    scripts_dir = os.path.join(DFT_DIR, args.set, "scripts")
    if os.path.realpath(os.getcwd()) != scripts_dir:
        raise SystemExit(f"Run from {scripts_dir} (pydmclab uses the working directory)")
    data_dir = os.path.join(DFT_DIR, args.set, "data")
    calcs_dir = os.path.join(DFT_DIR, args.set, "calcs")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(calcs_dir, exist_ok=True)

    # pydmclab's job scripts call passer.py / collector.py from the working directory
    pydmclab_hpc = os.path.dirname(pydmclab.hpc.__file__)
    for name in ("passer.py", "collector.py"):
        shutil.copyfile(os.path.join(pydmclab_hpc, name), os.path.join(scripts_dir, name))

    configs = write_json(build_configs(settings["xc"], settings["incar"]), os.path.join(scripts_dir, "configs.json"))

    for name in ("query.json", "strucs.json"):
        unpack_if_missing(data_dir, name)
    with open(os.path.join(data_dir, settings["mpids_file"])) as f:
        mpids = [line.strip() for line in f if line.strip()]

    query = get_query(
        api_key=os.environ.get("MP_KEY"),
        search_for=mpids,
        max_Ehull=100,
        max_polymorph_energy=100,
        max_strucs_per_cmpd=1000,
        max_sites_per_structure=1000,
        include_sub_phase_diagrams=False,
        include_structure=True,
        conventional=True,
        properties=None,
        data_dir=data_dir,
        savename="query.json",
        remake=False,
    )
    strucs = get_strucs(query=query, data_dir=data_dir, savename="strucs.json", remake=False, force_supercell=True)

    launch_dirs = get_launch_dirs(
        strucs=strucs,
        magmoms=None,
        user_configs=configs,
        make_launch_dirs=True,
        data_dir=data_dir,
        calcs_dir=calcs_dir,
        savename="launch_dirs.json",
        remake=True,
    )
    purge_bad_vasp_o_files(head_dir=calcs_dir, safety="off", verbose=True)
    submit_calcs(
        launch_dirs=launch_dirs,
        user_configs=configs,
        ready_to_launch=args.launch,
        n_procs=configs["n_procs_for_submission"],
    )

    results = get_results(launch_dirs=launch_dirs, user_configs=configs, data_dir=data_dir, remake=True)
    gs = get_gs(results=results, calc_types_to_search=("static",), data_dir=data_dir, remake=True)
    get_thermo_results(results=results, gs=gs, data_dir=data_dir, remake=True)


if __name__ == "__main__":
    main()
