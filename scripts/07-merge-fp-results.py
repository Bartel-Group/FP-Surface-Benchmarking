import os
import re
import glob
import json
import argparse
import multiprocessing as mp
from typing import Any, Dict, Optional, Tuple

from tqdm import tqdm

try:
    import ujson
    USE_UJSON = True
except ImportError:
    USE_UJSON = False

try:
    from pydmclab.core.struc import SlabTools
    HAS_SLABTOOLS = True
except ImportError:
    HAS_SLABTOOLS = False

# Force flush for real-time output in HPC logs
import functools
print = functools.partial(print, flush=True)

from pymatgen.core import Structure

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data")
INPUT_COMPOSITION_DIR = os.path.join(DATA_DIR, "4_filtered_dft_jsons")
OUTPUT_COMPOSITION_DIR = os.path.join(DATA_DIR, "7_merged_fp_jsons")
METADATA_DIR = os.path.join(SCRIPT_DIR, "..", "metadata")
FP_EVALS_DIR = os.path.join(SCRIPT_DIR, "..", "FP-evaluations")

BULK_KEY_RE = re.compile(r"^(?P<composition>.+)_(?P<mpid>mp-\d+)$")
SLAB_KEY_RE = re.compile(
    r"^(?P<composition>.+)_(?P<mpid>mp-\d+)_(?P<miller>[^_]+)_(?P<termination>[^_]+)_(?P<step>[^_]+)$"
)
# Relaxation slabs use 4-part keys without step index: composition_mpid_miller_termination
SLAB_RELAXATION_KEY_RE = re.compile(
    r"^(?P<composition>.+)_(?P<mpid>mp-\d+)_(?P<miller>[^_]+)_(?P<termination>[^_]+)$"
)

GLOBAL_CONTEXT: Dict[str, Any] = {}

MODEL_CONFIG = {
    "mace-mp0": {"standard": "mp_matbench"},
    "mace-mpa": {"standard": "mp_matbench"},
    "mace-omat": {"standard": "omat"},
}


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        if USE_UJSON:
            return ujson.load(f)
        return json.load(f)


def dump_json(path: str, payload: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        if USE_UJSON:
            ujson.dump(payload, f, indent=2, ensure_ascii=False)
        else:
            json.dump(payload, f, indent=2, ensure_ascii=False)


def parse_bulk_key(key: str) -> Optional[Tuple[str, str]]:
    m = BULK_KEY_RE.match(key)
    if not m:
        return None
    return m.group("composition"), m.group("mpid")


def parse_slab_key(key: str) -> Optional[Tuple[str, str, str, str, str]]:
    m = SLAB_KEY_RE.match(key)
    if not m:
        return None
    return (
        m.group("composition"),
        m.group("mpid"),
        m.group("miller"),
        m.group("termination"),
        m.group("step"),
    )


def parse_slab_relaxation_key(key: str) -> Optional[Tuple[str, str, str, str]]:
    """Parse 4-part slab key from relaxation results (no step index)."""
    m = SLAB_RELAXATION_KEY_RE.match(key)
    if not m:
        return None
    return (
        m.group("composition"),
        m.group("mpid"),
        m.group("miller"),
        m.group("termination"),
    )


def to_e_per_at(total_energy: Any, structure_dict: Dict[str, Any]) -> Optional[float]:
    if total_energy is None or not isinstance(structure_dict, dict):
        return None
    sites = structure_dict.get("sites", [])
    n_atoms = len(sites)
    if n_atoms <= 0:
        return None
    try:
        return float(total_energy) / float(n_atoms)
    except Exception:
        return None


def init_worker(context: Dict[str, Any]) -> None:
    global GLOBAL_CONTEXT
    GLOBAL_CONTEXT = context


def aggregate_stats(total: Dict[str, int], inc: Dict[str, int]) -> None:
    for key, value in inc.items():
        total[key] = total.get(key, 0) + int(value)


def compute_fp_thermo(
    slab_structure: Dict[str, Any],
    slab_e_per_at: float,
    bulk_structure: Dict[str, Any],
    bulk_e_per_at: float,
    standard: str,
) -> Tuple[Optional[float], Optional[float], Optional[str]]:
    if not HAS_SLABTOOLS:
        return None, None, "SlabTools unavailable"

    try:
        if isinstance(slab_structure, dict):
            slab_structure = Structure.from_dict(slab_structure)
        if isinstance(bulk_structure, dict):
            bulk_structure = Structure.from_dict(bulk_structure)

        st = SlabTools(
            slab_structure=slab_structure,
            slab_e_per_at=slab_e_per_at,
            reduced_bulk_composition=bulk_structure,
            bulk_e_per_at=bulk_e_per_at,
        )
        gamma = st.surface_energy(
            variable_element="O",
            standard=standard,
            verbose=False,
        )
        cleavage = st.cleavage_energy(variable_element="O", verbose=False)
        return gamma, cleavage, None
    except Exception as exc:
        return None, None, str(exc)


def max_step_and_gamma(term_data: Dict[str, Any]) -> Tuple[Optional[str], Optional[float], Optional[float]]:
    numeric_steps = []
    for step_key, step_data in term_data.items():
        try:
            _ = int(step_key)
        except ValueError:
            continue
        dft_entry = step_data.get("dft", {})
        if not isinstance(dft_entry, dict):
            continue
        numeric_steps.append(step_key)

    if not numeric_steps:
        return None, None, None

    max_step = max(numeric_steps, key=lambda k: int(k))
    max_dft = term_data[max_step].get("dft", {})
    if not isinstance(max_dft, dict):
        return max_step, None, None

    return (
        max_step,
        max_dft.get("surface_energy"),
        max_dft.get("excess_surface_oxygen_density"),
    )


def is_positive_energy(value: Optional[float]) -> bool:
    return value is not None and value > 0.0


def process_file_worker(file_path: str) -> Tuple[bool, str, Dict[str, Dict[str, int]], str]:
    """
    Process a single composition file, merging ALL models.
    Returns stats keyed by model name.
    """
    models = GLOBAL_CONTEXT["models"]
    output_dir = GLOBAL_CONTEXT["output_dir"]
    all_indexes = GLOBAL_CONTEXT["all_indexes"]
    model_configs = GLOBAL_CONTEXT["model_configs"]
    
    filename = os.path.basename(file_path)
    out_path = os.path.join(output_dir, filename)
    
    # Initialize stats per model
    stats_by_model = {}
    for model_name in models:
        stats_by_model[model_name] = {
            "files": 1,
            "mpids": 0,
            "steps_seen": 0,
            "static_steps_merged": 0,
            "relaxed_init_steps_merged": 0,
            "relaxed_final_steps_merged": 0,
            "static_steps_positive_fp_removed": 0,
            "relaxed_init_steps_positive_fp_removed": 0,
            "relaxed_final_steps_positive_fp_removed": 0,
            "static_steps_missing_fp": 0,
            "relaxed_steps_missing_fp": 0,
            "steps_missing_dft": 0,
            "relaxed_mpids_missing_bulk": 0,
            "bulk_static_merged": 0,
            "bulk_relaxed_merged": 0,
        }
    
    try:
        data = load_json(file_path)
        
        # Process data: composition -> mpid -> miller -> term -> model (NEW STRUCTURE)
        for composition, comp_data in data.items():
            if not isinstance(comp_data, dict):
                continue

            for mpid, mpid_data in comp_data.items():
                if mpid == "metadata" or not isinstance(mpid_data, dict):
                    continue

                # Process bulk data for each model
                for model in models:
                    stats = stats_by_model[model]
                    model_cfg = model_configs[model]
                    model_standard = model_cfg["standard"]
                    indexes = all_indexes[model]
                    
                    stats["mpids"] += 1
                    
                    bulk_data = mpid_data.get("bulk", {})
                    if not isinstance(bulk_data, dict):
                        bulk_data = {}
                        mpid_data["bulk"] = bulk_data

                    # Ensure clean rerun for this model (place model at top-level)
                    if model in bulk_data:
                        del bulk_data[model]

                    dft_bulk = bulk_data.get("dft", {})
                    if not isinstance(dft_bulk, dict):
                        dft_bulk = {}

                    dft_bulk_structure = dft_bulk.get("structure")

                    # Static bulk (no converged key expected)
                    static_bulk_energy_tot = indexes["bulk_static_exact"].get((composition, mpid))
                    if static_bulk_energy_tot is None:
                        static_bulk_energy_tot = indexes["bulk_static_by_mpid"].get(mpid)
                    
                    static_bulk_e_per_at = None
                    if static_bulk_energy_tot is not None and isinstance(dft_bulk_structure, dict):
                        static_bulk_e_per_at = to_e_per_at(static_bulk_energy_tot, dft_bulk_structure)

                    # DFT bulk per-atom energy (if present in dft bulk entry)
                    dft_bulk_e_per_at = None
                    if isinstance(dft_bulk, dict):
                        if "e_per_at" in dft_bulk and dft_bulk.get("e_per_at") is not None:
                            try:
                                dft_bulk_e_per_at = float(dft_bulk.get("e_per_at"))
                            except Exception:
                                dft_bulk_e_per_at = None
                        elif "e_tot" in dft_bulk and isinstance(dft_bulk_structure, dict):
                            dft_bulk_e_per_at = to_e_per_at(dft_bulk.get("e_tot"), dft_bulk_structure)

                    # Relaxed bulk (must converge)
                    relaxed_bulk_entry = indexes["bulk_relaxed_exact"].get((composition, mpid))
                    if relaxed_bulk_entry is None:
                        relaxed_bulk_entry = indexes["bulk_relaxed_by_mpid"].get(mpid)
                    
                    relaxed_bulk_structure = None
                    relaxed_bulk_e_per_at = None
                    has_relaxed_bulk = False
                    if isinstance(relaxed_bulk_entry, dict):
                        relaxed_bulk_structure = relaxed_bulk_entry.get("final_structure")
                        relaxed_bulk_energy_tot = relaxed_bulk_entry.get("final_energy")
                        if isinstance(relaxed_bulk_structure, dict):
                            relaxed_bulk_e_per_at = to_e_per_at(relaxed_bulk_energy_tot, relaxed_bulk_structure)
                        if relaxed_bulk_e_per_at is not None:
                            has_relaxed_bulk = True

                    if not has_relaxed_bulk:
                        stats["relaxed_mpids_missing_bulk"] += 1

                    model_bulk_payload: Dict[str, Any] = {}
                    if static_bulk_e_per_at is not None:
                        static_bulk_payload = {
                            "e_tot": float(static_bulk_energy_tot),
                            "e_per_at": float(static_bulk_e_per_at),
                        }
                        if model == "mace-omat" and dft_bulk_e_per_at is not None:
                            try:
                                static_bulk_payload["bulk_energy_residual"] = float(static_bulk_e_per_at - dft_bulk_e_per_at)
                            except Exception:
                                static_bulk_payload["bulk_energy_residual"] = None
                        model_bulk_payload["static"] = static_bulk_payload
                        stats["bulk_static_merged"] += 1

                    if has_relaxed_bulk:
                        relaxed_bulk_payload = {
                            "e_tot": float(relaxed_bulk_entry["final_energy"]),
                            "e_per_at": float(relaxed_bulk_e_per_at),
                            "structure": relaxed_bulk_structure,
                            "converged": True,
                        }
                        if model == "mace-omat" and dft_bulk_e_per_at is not None:
                            try:
                                relaxed_bulk_payload["bulk_energy_residual"] = float(relaxed_bulk_e_per_at - dft_bulk_e_per_at)
                            except Exception:
                                relaxed_bulk_payload["bulk_energy_residual"] = None
                        model_bulk_payload["relaxed"] = relaxed_bulk_payload
                        stats["bulk_relaxed_merged"] += 1

                    if model_bulk_payload:
                        bulk_data[model] = model_bulk_payload
                    else:
                        if model in bulk_data:
                            del bulk_data[model]

                # Process slab data for each miller -> term -> step, with all models
                slabs = mpid_data.get("slabs", {})
                if not isinstance(slabs, dict):
                    continue

                for miller_idx, miller_data in slabs.items():
                    if not isinstance(miller_data, dict):
                        continue

                    for term_idx, term_data in miller_data.items():
                        if not isinstance(term_data, dict):
                            continue

                        # Collect numeric step indices to delete after all models process
                        steps_to_delete = []
                        for key in list(term_data.keys()):
                            if key not in ("static", "relaxed"):
                                try:
                                    int(key)
                                    steps_to_delete.append(key)
                                except ValueError:
                                    pass

                        max_step, dft_gamma_max, dft_excess_max = max_step_and_gamma(term_data)

                        static_dict = term_data.setdefault("static", {})
                        relaxed_dict = term_data.setdefault("relaxed", {})
                        relaxed_init_dict = relaxed_dict.setdefault("from_initial", {})
                        relaxed_final_dict = relaxed_dict.setdefault("from_final", {})

                        # Now process this term for each model
                        for model in models:
                            stats = stats_by_model[model]
                            model_cfg = model_configs[model]
                            model_standard = model_cfg["standard"]
                            indexes = all_indexes[model]

                            # Get bulk data for this model (computed above)
                            dft_bulk = mpid_data.get("bulk", {}).get("dft", {})
                            dft_bulk_structure = dft_bulk.get("structure")

                            # Static bulk energy lookup (reuse from above)
                            static_bulk_energy_tot = indexes["bulk_static_exact"].get((composition, mpid))
                            if static_bulk_energy_tot is None:
                                static_bulk_energy_tot = indexes["bulk_static_by_mpid"].get(mpid)
                            static_bulk_e_per_at = None
                            if static_bulk_energy_tot is not None and isinstance(dft_bulk_structure, dict):
                                static_bulk_e_per_at = to_e_per_at(static_bulk_energy_tot, dft_bulk_structure)

                            # DFT bulk energy
                            dft_bulk_e_per_at = None
                            if "e_per_at" in dft_bulk and dft_bulk.get("e_per_at") is not None:
                                try:
                                    dft_bulk_e_per_at = float(dft_bulk.get("e_per_at"))
                                except Exception:
                                    dft_bulk_e_per_at = None
                            elif "e_tot" in dft_bulk and isinstance(dft_bulk_structure, dict):
                                dft_bulk_e_per_at = to_e_per_at(dft_bulk.get("e_tot"), dft_bulk_structure)

                            # Relaxed bulk
                            relaxed_bulk_entry = indexes["bulk_relaxed_exact"].get((composition, mpid))
                            if relaxed_bulk_entry is None:
                                relaxed_bulk_entry = indexes["bulk_relaxed_by_mpid"].get(mpid)
                            relaxed_bulk_structure = None
                            relaxed_bulk_e_per_at = None
                            has_relaxed_bulk = False
                            if isinstance(relaxed_bulk_entry, dict):
                                relaxed_bulk_structure = relaxed_bulk_entry.get("final_structure")
                                relaxed_bulk_energy_tot = relaxed_bulk_entry.get("final_energy")
                                if isinstance(relaxed_bulk_structure, dict):
                                    relaxed_bulk_e_per_at = to_e_per_at(relaxed_bulk_energy_tot, relaxed_bulk_structure)
                                if relaxed_bulk_e_per_at is not None:
                                    has_relaxed_bulk = True

                            # Process each step for this model
                            for step_idx, step_data in list(term_data.items()):
                                if not isinstance(step_data, dict):
                                    continue

                                if step_idx in ("static", "relaxed"):
                                    continue
                                
                                # Only process static data for each step; relaxation handled after loop

                                stats["steps_seen"] += 1
                                dft_data = step_data.get("dft", {})
                                if not isinstance(dft_data, dict):
                                    stats["steps_missing_dft"] += 1
                                    continue

                                step_key = str(step_idx)
                                static_step_data = static_dict.setdefault(step_key, {})
                                static_step_data["dft"] = dft_data

                                dft_step_structure = dft_data.get("structure")
                                dft_step_gamma = dft_data.get("surface_energy")
                                dft_step_excess = dft_data.get("excess_surface_oxygen_density")

                                # DFT slab per-atom energy (if present)
                                dft_step_e_per_at = None
                                if isinstance(dft_data, dict):
                                    if "e_per_at" in dft_data and dft_data.get("e_per_at") is not None:
                                        try:
                                            dft_step_e_per_at = float(dft_data.get("e_per_at"))
                                        except Exception:
                                            dft_step_e_per_at = None
                                    elif "e_tot" in dft_data and isinstance(dft_step_structure, dict):
                                        dft_step_e_per_at = to_e_per_at(dft_data.get("e_tot"), dft_step_structure)

                                static_slab_energy_tot = indexes["slab_static_exact"].get(
                                    (composition, mpid, str(miller_idx), str(term_idx), str(step_idx))
                                )
                                if static_slab_energy_tot is None:
                                    static_slab_energy_tot = indexes["slab_static_by_mpid"].get(
                                        (mpid, str(miller_idx), str(term_idx), str(step_idx))
                                    )
                                
                                if static_slab_energy_tot is not None and static_bulk_e_per_at is not None and isinstance(dft_step_structure, dict):
                                    static_slab_e_per_at = to_e_per_at(static_slab_energy_tot, dft_step_structure)
                                    if static_slab_e_per_at is not None:
                                        if is_positive_energy(static_slab_e_per_at):
                                            stats["static_steps_positive_fp_removed"] += 1
                                        else:
                                            gamma, cleavage, err = compute_fp_thermo(
                                                slab_structure=dft_step_structure,
                                                slab_e_per_at=static_slab_e_per_at,
                                                bulk_structure=dft_bulk_structure,
                                                bulk_e_per_at=static_bulk_e_per_at,
                                                standard=model_standard,
                                            )
                                            static_payload = {
                                                "e_tot": float(static_slab_energy_tot),
                                                "e_per_at": float(static_slab_e_per_at),
                                                "standard": model_standard,
                                                "surface_energy": gamma,
                                                "cleavage_energy": cleavage,
                                                "excess_surface_oxygen_density": dft_step_excess,
                                                "surface_energy_residual": (
                                                    (gamma - dft_step_gamma)
                                                    if gamma is not None and dft_step_gamma is not None
                                                    else None
                                                ),
                                            }
                                            if model == "mace-omat":
                                                try:
                                                    static_payload["slab_energy_residual"] = (
                                                        float(static_slab_e_per_at - dft_step_e_per_at)
                                                        if static_slab_e_per_at is not None and dft_step_e_per_at is not None
                                                        else None
                                                    )
                                                except Exception:
                                                    static_payload["slab_energy_residual"] = None
                                            if err:
                                                static_payload["_slabtools_error"] = err
                                            static_step_data[model] = static_payload
                                            stats["static_steps_merged"] += 1
                                    else:
                                        stats["static_steps_missing_fp"] += 1
                                else:
                                    stats["static_steps_missing_fp"] += 1

                            # After processing all steps, handle relaxation merge using max_step data
                            if has_relaxed_bulk and max_step is not None:
                                max_step_data = term_data.get(max_step, {})
                                max_step_dft = max_step_data.get("dft", {})
                                max_step_structure = max_step_dft.get("structure")
                                max_step_e_per_at = None
                                if "e_per_at" in max_step_dft and max_step_dft.get("e_per_at") is not None:
                                    try:
                                        max_step_e_per_at = float(max_step_dft.get("e_per_at"))
                                    except Exception:
                                        pass
                                elif "e_tot" in max_step_dft and isinstance(max_step_structure, dict):
                                    max_step_e_per_at = to_e_per_at(max_step_dft.get("e_tot"), max_step_structure)
                                
                                # Merge relaxation from initial
                                relaxed_init_entry = indexes["slab_relaxed_initial_exact"].get(
                                    (composition, mpid, str(miller_idx), str(term_idx))
                                )
                                if relaxed_init_entry is None:
                                    relaxed_init_entry = indexes["slab_relaxed_initial_by_mpid"].get(
                                        (mpid, str(miller_idx), str(term_idx))
                                    )
                                
                                if isinstance(relaxed_init_entry, dict):
                                    rel_init_structure = relaxed_init_entry.get("final_structure")
                                    rel_init_energy_tot = relaxed_init_entry.get("final_energy")
                                    if isinstance(rel_init_structure, dict):
                                        rel_init_e_per_at = to_e_per_at(rel_init_energy_tot, rel_init_structure)
                                        if rel_init_e_per_at is not None:
                                            if is_positive_energy(rel_init_e_per_at):
                                                stats["relaxed_init_steps_positive_fp_removed"] += 1
                                            else:
                                                gamma, cleavage, err = compute_fp_thermo(
                                                    slab_structure=rel_init_structure,
                                                    slab_e_per_at=rel_init_e_per_at,
                                                    bulk_structure=relaxed_bulk_structure,
                                                    bulk_e_per_at=relaxed_bulk_e_per_at,
                                                    standard=model_standard,
                                                )
                                                # residuals: (FP - DFT) in eV/atom (only for mace-omat)
                                                slab_energy_residual = None
                                                if model == "mace-omat":
                                                    if rel_init_e_per_at is not None and max_step_e_per_at is not None:
                                                        try:
                                                            slab_energy_residual = float(rel_init_e_per_at - max_step_e_per_at)
                                                        except Exception:
                                                            slab_energy_residual = None

                                                rel_init_payload = {
                                                    "e_tot": float(rel_init_energy_tot),
                                                    "e_per_at": float(rel_init_e_per_at),
                                                    "standard": model_standard,
                                                    "surface_energy": gamma,
                                                    "cleavage_energy": cleavage,
                                                    "excess_surface_oxygen_density": dft_excess_max,
                                                    "surface_energy_residual": (
                                                        (gamma - dft_gamma_max)
                                                        if gamma is not None and dft_gamma_max is not None
                                                        else None
                                                    ),
                                                    "slab_energy_residual": slab_energy_residual,
                                                    "converged": True,
                                                }
                                                if err:
                                                    rel_init_payload["_slabtools_error"] = err
                                                relaxed_init_dict.setdefault(model, {})[str(max_step)] = rel_init_payload
                                                stats["relaxed_init_steps_merged"] += 1
                                        else:
                                            stats["relaxed_steps_missing_fp"] += 1
                                    else:
                                        stats["relaxed_steps_missing_fp"] += 1
                                else:
                                    stats["relaxed_steps_missing_fp"] += 1

                                # Merge relaxation from final
                                relaxed_final_entry = indexes["slab_relaxed_final_exact"].get(
                                    (composition, mpid, str(miller_idx), str(term_idx))
                                )
                                if relaxed_final_entry is None:
                                    relaxed_final_entry = indexes["slab_relaxed_final_by_mpid"].get(
                                        (mpid, str(miller_idx), str(term_idx))
                                    )
                                
                                if isinstance(relaxed_final_entry, dict):
                                    rel_final_structure = relaxed_final_entry.get("final_structure")
                                    rel_final_energy_tot = relaxed_final_entry.get("final_energy")
                                    if isinstance(rel_final_structure, dict):
                                        rel_final_e_per_at = to_e_per_at(rel_final_energy_tot, rel_final_structure)
                                        if rel_final_e_per_at is not None:
                                            if is_positive_energy(rel_final_e_per_at):
                                                stats["relaxed_final_steps_positive_fp_removed"] += 1
                                            else:
                                                gamma, cleavage, err = compute_fp_thermo(
                                                    slab_structure=rel_final_structure,
                                                    slab_e_per_at=rel_final_e_per_at,
                                                    bulk_structure=relaxed_bulk_structure,
                                                    bulk_e_per_at=relaxed_bulk_e_per_at,
                                                    standard=model_standard,
                                                )
                                                # residuals: (FP - DFT) in eV/atom (only for mace-omat)
                                                slab_energy_residual = None
                                                if model == "mace-omat":
                                                    if rel_final_e_per_at is not None and max_step_e_per_at is not None:
                                                        try:
                                                            slab_energy_residual = float(rel_final_e_per_at - max_step_e_per_at)
                                                        except Exception:
                                                            slab_energy_residual = None

                                                rel_final_payload = {
                                                    "e_tot": float(rel_final_energy_tot),
                                                    "e_per_at": float(rel_final_e_per_at),
                                                    "standard": model_standard,
                                                    "surface_energy": gamma,
                                                    "cleavage_energy": cleavage,
                                                    "excess_surface_oxygen_density": dft_excess_max,
                                                    "surface_energy_residual": (
                                                        (gamma - dft_gamma_max)
                                                        if gamma is not None and dft_gamma_max is not None
                                                        else None
                                                    ),
                                                    "slab_energy_residual": slab_energy_residual,
                                                    "converged": True,
                                                }
                                                if err:
                                                    rel_final_payload["_slabtools_error"] = err
                                                relaxed_final_dict.setdefault(model, {})[str(max_step)] = rel_final_payload
                                                stats["relaxed_final_steps_merged"] += 1
                                        else:
                                            stats["relaxed_steps_missing_fp"] += 1
                                    else:
                                        stats["relaxed_steps_missing_fp"] += 1
                                else:
                                    stats["relaxed_steps_missing_fp"] += 1

                        # Delete step indices after ALL models have processed this term
                        for step_key in steps_to_delete:
                            if step_key in term_data:
                                del term_data[step_key]
        
        dump_json(out_path, data)
        return True, filename, stats_by_model, ""
    except Exception as exc:
        return False, filename, {}, str(exc)


def aggregate_stats(total: Dict[str, int], inc: Dict[str, int]) -> None:
    for key, value in inc.items():
        total[key] = total.get(key, 0) + int(value)


def build_indexes(fp_model_dir: str) -> Dict[str, Any]:
    static_bulk_path = os.path.join(
        fp_model_dir, "prediction", "bulk", "data", "consolidated_results.json"
    )
    static_slab_path = os.path.join(
        fp_model_dir, "prediction", "all-slabs", "data", "consolidated_results.json"
    )
    relaxed_bulk_path = os.path.join(
        fp_model_dir, "relaxation", "bulk", "data", "consolidated_results.json"
    )
    relaxed_init_slab_path = os.path.join(
        fp_model_dir,
        "relaxation",
        "initial-step-slabs",
        "data",
        "consolidated_results.json",
    )
    relaxed_final_slab_path = os.path.join(
        fp_model_dir,
        "relaxation",
        "final-step-slabs",
        "data",
        "consolidated_results.json",
    )

    required = [
        static_bulk_path,
        static_slab_path,
        relaxed_bulk_path,
        relaxed_init_slab_path,
        relaxed_final_slab_path,
    ]
    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "Missing consolidated results files:\n" + "\n".join(missing)
        )

    print("Loading static bulk results...")
    static_bulk = load_json(static_bulk_path)

    print("Loading static slab results...")
    static_slabs = load_json(static_slab_path)

    print("Loading relaxed bulk results...")
    relaxed_bulk = load_json(relaxed_bulk_path)

    print("Loading relaxed initial-step slab results...")
    relaxed_init_slabs = load_json(relaxed_init_slab_path)

    print("Loading relaxed final-step slab results...")
    relaxed_final_slabs = load_json(relaxed_final_slab_path)

    bulk_static_exact: Dict[Tuple[str, str], float] = {}
    bulk_static_by_mpid: Dict[str, float] = {}

    for key, entry in static_bulk.items():
        parsed = parse_bulk_key(key)
        if not parsed or not isinstance(entry, dict):
            continue
        comp, mpid = parsed
        energy = entry.get("energy")
        if energy is None:
            continue
        try:
            energy = float(energy)
        except Exception:
            continue
        bulk_static_exact[(comp, mpid)] = energy
        bulk_static_by_mpid[mpid] = energy

    bulk_relaxed_exact: Dict[Tuple[str, str], Dict[str, Any]] = {}
    bulk_relaxed_by_mpid: Dict[str, Dict[str, Any]] = {}

    for key, entry in relaxed_bulk.items():
        parsed = parse_bulk_key(key)
        if not parsed or not isinstance(entry, dict):
            continue
        if not entry.get("converged", False):
            continue
        comp, mpid = parsed
        final_energy = entry.get("final_energy")
        final_structure = entry.get("final_structure")
        if final_energy is None or not isinstance(final_structure, dict):
            continue
        try:
            final_energy = float(final_energy)
        except Exception:
            continue
        payload = {"final_energy": final_energy, "final_structure": final_structure}
        bulk_relaxed_exact[(comp, mpid)] = payload
        bulk_relaxed_by_mpid[mpid] = payload

    slab_static_exact: Dict[Tuple[str, str, str, str, str], float] = {}
    slab_static_by_mpid: Dict[Tuple[str, str, str, str], float] = {}

    for key, entry in static_slabs.items():
        parsed = parse_slab_key(key)
        if not parsed or not isinstance(entry, dict):
            continue
        comp, mpid, miller, term, step = parsed
        energy = entry.get("energy")
        if energy is None:
            continue
        try:
            energy = float(energy)
        except Exception:
            continue
        slab_static_exact[(comp, mpid, miller, term, step)] = energy
        slab_static_by_mpid[(mpid, miller, term, step)] = energy

    slab_relaxed_initial_exact: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    slab_relaxed_initial_by_mpid: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}

    for key, entry in relaxed_init_slabs.items():
        parsed = parse_slab_relaxation_key(key)
        if not parsed or not isinstance(entry, dict):
            continue
        if not entry.get("converged", False):
            continue
        comp, mpid, miller, term = parsed
        final_energy = entry.get("final_energy")
        final_structure = entry.get("final_structure")
        if final_energy is None or not isinstance(final_structure, dict):
            continue
        try:
            final_energy = float(final_energy)
        except Exception:
            continue
        payload = {"final_energy": final_energy, "final_structure": final_structure}
        slab_relaxed_initial_exact[(comp, mpid, miller, term)] = payload
        slab_relaxed_initial_by_mpid[(mpid, miller, term)] = payload

    slab_relaxed_final_exact: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    slab_relaxed_final_by_mpid: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}

    for key, entry in relaxed_final_slabs.items():
        parsed = parse_slab_relaxation_key(key)
        if not parsed or not isinstance(entry, dict):
            continue
        if not entry.get("converged", False):
            continue
        comp, mpid, miller, term = parsed
        final_energy = entry.get("final_energy")
        final_structure = entry.get("final_structure")
        if final_energy is None or not isinstance(final_structure, dict):
            continue
        try:
            final_energy = float(final_energy)
        except Exception:
            continue
        payload = {"final_energy": final_energy, "final_structure": final_structure}
        slab_relaxed_final_exact[(comp, mpid, miller, term)] = payload
        slab_relaxed_final_by_mpid[(mpid, miller, term)] = payload

    return {
        "relaxed_init_overrides": {},
        "bulk_static_exact": bulk_static_exact,
        "bulk_static_by_mpid": bulk_static_by_mpid,
        "bulk_relaxed_exact": bulk_relaxed_exact,
        "bulk_relaxed_by_mpid": bulk_relaxed_by_mpid,
        "slab_static_exact": slab_static_exact,
        "slab_static_by_mpid": slab_static_by_mpid,
        "slab_relaxed_initial_exact": slab_relaxed_initial_exact,
        "slab_relaxed_initial_by_mpid": slab_relaxed_initial_by_mpid,
        "slab_relaxed_final_exact": slab_relaxed_final_exact,
        "slab_relaxed_final_by_mpid": slab_relaxed_final_by_mpid,
    }


def apply_relaxed_init_overrides(
    indexes: Dict[str, Any], fp_model_dir: str, override_data_type: str, rerun_strucs_path: str
) -> Dict[str, int]:
    """
    Replace from-initial slab relaxations for the rerun set (slabs whose initial frame changed).
    Old entries for every rerun slab are dropped first, so a rerun that did not converge leaves
    the slab without a from-initial relaxation instead of silently reusing the stale one.
    """
    override_path = os.path.join(
        fp_model_dir, "relaxation", override_data_type, "data", "consolidated_results.json"
    )
    if not os.path.exists(override_path):
        raise FileNotFoundError(f"Missing relaxed-init override results: {override_path}")

    rerun_strucs = load_json(rerun_strucs_path)
    rerun_keys = [
        (comp, mpid, miller, term)
        for comp, comp_data in rerun_strucs.items()
        for mpid, mpid_data in comp_data.items()
        for miller, miller_data in mpid_data.items()
        for term in miller_data
    ]

    exact = indexes["slab_relaxed_initial_exact"]
    by_mpid = indexes["slab_relaxed_initial_by_mpid"]
    for comp, mpid, miller, term in rerun_keys:
        exact.pop((comp, mpid, miller, term), None)
        by_mpid.pop((mpid, miller, term), None)

    replaced = 0
    for key, entry in load_json(override_path).items():
        parsed = parse_slab_relaxation_key(key)
        if not parsed or not isinstance(entry, dict):
            continue
        if not entry.get("converged", False):
            continue
        comp, mpid, miller, term = parsed
        final_energy = entry.get("final_energy")
        final_structure = entry.get("final_structure")
        if final_energy is None or not isinstance(final_structure, dict):
            continue
        try:
            final_energy = float(final_energy)
        except Exception:
            continue
        payload = {"final_energy": final_energy, "final_structure": final_structure}
        exact[(comp, mpid, miller, term)] = payload
        by_mpid[(mpid, miller, term)] = payload
        replaced += 1

    stats = {"rerun_slabs": len(rerun_keys), "replaced_converged": replaced,
             "dropped_without_converged_rerun": len(rerun_keys) - replaced}
    indexes["relaxed_init_overrides"] = stats
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 5: Merge FP evaluations into filtered DFT compositions"
    )
    parser.add_argument(
        "--fp-models",
        type=str,
        nargs="+",
        default=["mace-omat", "mace-mpa", "mace-mp0"],
        help="Space-separated list of models (e.g., mace-mp0 mace-mpa mace-omat)"
    )
    parser.add_argument("--fp-evals-dir", type=str, default=FP_EVALS_DIR)
    parser.add_argument("--composition-dir", type=str, default=INPUT_COMPOSITION_DIR)
    parser.add_argument("--out-dir", type=str, default=OUTPUT_COMPOSITION_DIR)
    parser.add_argument("--metadata-dir", type=str, default=METADATA_DIR)
    parser.add_argument("--cores", type=int, default=None)
    parser.add_argument(
        "--relaxed-init-override",
        type=str,
        default=None,
        help="Relaxation data type (e.g. initial-step-slabs-rerun) whose results replace from-initial "
             "slab relaxations for the slabs in --relaxed-init-override-strucs"
    )
    parser.add_argument(
        "--relaxed-init-override-strucs",
        type=str,
        default=os.path.join(DATA_DIR, "4_strucs", "4_slab_strucs_initial_rerun.json"),
    )
    args = parser.parse_args()

    if not HAS_SLABTOOLS:
        raise RuntimeError(
            "pydmclab SlabTools import failed. Run in environment with pydmclab installed."
        )

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.metadata_dir, exist_ok=True)

    input_files = sorted(glob.glob(os.path.join(args.composition_dir, "*.json")))
    if not input_files:
        raise FileNotFoundError(f"No composition JSON files found in: {args.composition_dir}")

    print("=" * 70)
    print("PHASE 7: MERGE FP RESULTS")
    print(f"Models: {', '.join(args.fp_models)}")
    print(f"Composition files: {len(input_files)}")
    print("=" * 70)

    # Build indexes for all models upfront
    all_indexes = {}
    model_configs = {}
    for model_name in args.fp_models:
        fp_model_dir = os.path.join(args.fp_evals_dir, model_name)
        if not os.path.isdir(fp_model_dir):
            raise FileNotFoundError(f"FP model directory not found: {fp_model_dir}")
        model_cfg = MODEL_CONFIG.get(model_name, {"standard": "dmc"})
        model_configs[model_name] = model_cfg
        print(
            f"Loading indexes for {model_name}: "
            f"standard={model_cfg['standard']}"
        )
        all_indexes[model_name] = build_indexes(fp_model_dir)
        if args.relaxed_init_override:
            ov = apply_relaxed_init_overrides(
                all_indexes[model_name], fp_model_dir,
                args.relaxed_init_override, args.relaxed_init_override_strucs,
            )
            print(f"  Relaxed-init overrides ({args.relaxed_init_override}): {ov}")

    n_processes = args.cores if args.cores is not None else min(mp.cpu_count(), len(input_files))
    n_processes = max(1, n_processes)

    worker_context = {
        "models": args.fp_models,
        "all_indexes": all_indexes,
        "model_configs": model_configs,
        "output_dir": args.out_dir,
    }

    # Initialize aggregation per model
    aggregate_by_model = {}
    for model_name in args.fp_models:
        aggregate_by_model[model_name] = {
            "files": 0,
            "mpids": 0,
            "steps_seen": 0,
            "static_steps_merged": 0,
            "relaxed_init_steps_merged": 0,
            "relaxed_final_steps_merged": 0,
            "static_steps_positive_fp_removed": 0,
            "relaxed_init_steps_positive_fp_removed": 0,
            "relaxed_final_steps_positive_fp_removed": 0,
            "static_steps_missing_fp": 0,
            "relaxed_steps_missing_fp": 0,
            "steps_missing_dft": 0,
            "relaxed_mpids_missing_bulk": 0,
            "bulk_static_merged": 0,
            "bulk_relaxed_merged": 0,
        }
    global_errors = {"count": 0}

    print(f"Processing with {n_processes} cores...")
    with mp.Pool(
        processes=n_processes,
        initializer=init_worker,
        initargs=(worker_context,),
    ) as pool:
        for ok, fname, stats_by_model, err in tqdm(
            pool.imap_unordered(process_file_worker, input_files), total=len(input_files)
        ):
            if ok:
                # stats_by_model is now Dict[model_name] -> stats
                for model_name, model_stats in stats_by_model.items():
                    aggregate_stats(aggregate_by_model[model_name], model_stats)
            else:
                global_errors["count"] += 1
                tqdm.write(f"Error in {fname}: {err}")

    summary = {
        "fp_models": args.fp_models,
        "model_configs": model_configs,
        "input_composition_dir": args.composition_dir,
        "output_composition_dir": args.out_dir,
        "n_processes": n_processes,
        "stats_by_model": aggregate_by_model,
        "relaxed_init_overrides": {m: all_indexes[m]["relaxed_init_overrides"] for m in args.fp_models},
        "global_errors": global_errors["count"],
    }

    summary_path = os.path.join(args.metadata_dir, "7_merge_fp_summary_all_models.json")
    dump_json(summary_path, summary)

    print("\nMerge complete.")
    print(f"Summary written to: {summary_path}")


if __name__ == "__main__":
    main()
