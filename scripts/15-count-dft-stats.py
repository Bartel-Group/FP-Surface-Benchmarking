import argparse
import csv
import glob
import json
import multiprocessing as mp
import os
from collections import defaultdict
from typing import Dict, Iterable, List, Set, Tuple

from tqdm import tqdm

try:
    import ujson

    USE_UJSON = True
except ImportError:
    USE_UJSON = False

import functools

print = functools.partial(print, flush=True)


SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
DATA_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "data"))

DEFAULT_INPUT_DIRS = {
    "composition": os.path.join(DATA_DIR, "1_composition_jsons_from_trajectories"),
    "merged": os.path.join(DATA_DIR, "3_merged_dft_jsons"),
    "filtered": os.path.join(DATA_DIR, "4_filtered_dft_jsons"),
}
DEFAULT_OUT_DIR = os.path.join(DATA_DIR, "5_dft_stats")


def load_json(file_path: str) -> dict:
    with open(file_path, "r", encoding="utf-8") as handle:
        return ujson.load(handle) if USE_UJSON else json.load(handle)


def iter_dft_steps(data: dict) -> Iterable[Tuple[str, str, str, str]]:
    for composition, composition_data in data.items():
        if composition == "metadata" or not isinstance(composition_data, dict):
            continue
        for mpid, mpid_data in composition_data.items():
            if mpid == "metadata" or not isinstance(mpid_data, dict):
                continue
            slabs = mpid_data.get("slabs", {})
            if not isinstance(slabs, dict):
                continue
            for facet, facet_data in slabs.items():
                if not isinstance(facet_data, dict):
                    continue
                for termination, termination_data in facet_data.items():
                    if not isinstance(termination_data, dict):
                        continue
                    for _step_id, step_data in termination_data.items():
                        if isinstance(step_data, dict) and "dft" in step_data:
                            yield composition, mpid, facet, termination


def summarize_file(args: Tuple[str, str]) -> dict:
    file_path, source_label = args
    file_stem = os.path.splitext(os.path.basename(file_path))[0]
    summary = {
        "source": source_label,
        "file": os.path.basename(file_path),
        "file_stem": file_stem,
        "top_level_compositions": set(),
        "mpids": set(),
        "compositions": set(),
        "composition_facet": set(),
        "composition_facet_termination": set(),
        "static_steps": 0,
        "mpid_entries": 0,
        "facet_entries": 0,
        "termination_entries": 0,
        "files_seen": 1,
    }

    try:
        data = load_json(file_path)
    except Exception as exc:
        summary["error"] = str(exc)
        return summary

    for composition, composition_data in data.items():
        if composition != "metadata" and isinstance(composition_data, dict):
            summary["top_level_compositions"].add(composition)

    for composition, _mpid, facet, termination in iter_dft_steps(data):
        summary["compositions"].add(composition)
        summary["composition_facet"].add((composition, facet))
        summary["composition_facet_termination"].add((composition, facet, termination))
        summary["static_steps"] += 1

    for composition_data in data.values():
        if not isinstance(composition_data, dict):
            continue
        for mpid, mpid_data in composition_data.items():
            if mpid == "metadata" or not isinstance(mpid_data, dict):
                continue
            summary["mpid_entries"] += 1
            summary["mpids"].add(mpid)
            slabs = mpid_data.get("slabs", {})
            if not isinstance(slabs, dict):
                continue
            for facet, facet_data in slabs.items():
                if not isinstance(facet_data, dict):
                    continue
                summary["facet_entries"] += 1
                for termination, termination_data in facet_data.items():
                    if not isinstance(termination_data, dict):
                        continue
                    summary["termination_entries"] += 1

    summary["has_any_steps"] = summary["static_steps"] > 0
    summary["filename_matches_top_level"] = file_stem in summary["top_level_compositions"]
    summary["n_top_level_compositions"] = len(summary["top_level_compositions"])

    return summary


def merge_summaries(summaries: List[dict]) -> Dict[str, dict]:
    merged = defaultdict(
        lambda: {
            "files_seen": 0,
            "top_level_compositions": set(),
            "mpids": set(),
            "compositions": set(),
            "composition_facet": set(),
            "composition_facet_termination": set(),
            "static_steps": 0,
            "mpid_entries": 0,
            "facet_entries": 0,
            "termination_entries": 0,
            "files_with_steps": 0,
            "files_without_steps": 0,
            "files_filename_mismatch": 0,
            "errors": 0,
        }
    )

    for summary in summaries:
        source = summary["source"]
        bucket = merged[source]
        bucket["files_seen"] += summary.get("files_seen", 0)
        bucket["static_steps"] += summary.get("static_steps", 0)
        bucket["mpid_entries"] += summary.get("mpid_entries", 0)
        bucket["facet_entries"] += summary.get("facet_entries", 0)
        bucket["termination_entries"] += summary.get("termination_entries", 0)
        bucket["compositions"].update(summary.get("compositions", set()))
        bucket["mpids"].update(summary.get("mpids", set()))
        bucket["top_level_compositions"].update(summary.get("top_level_compositions", set()))
        bucket["composition_facet"].update(summary.get("composition_facet", set()))
        bucket["composition_facet_termination"].update(summary.get("composition_facet_termination", set()))
        if summary.get("has_any_steps", False):
            bucket["files_with_steps"] += 1
        else:
            bucket["files_without_steps"] += 1
        if not summary.get("filename_matches_top_level", False):
            bucket["files_filename_mismatch"] += 1
        if "error" in summary:
            bucket["errors"] += 1

    return merged


def set_size(value: Set) -> int:
    return len(value)


def write_summary_csv(out_path: str, merged: Dict[str, dict]) -> None:
    fieldnames = [
        "source",
        "files_seen",
        "n_top_level_compositions",
        "n_mpids",
        "n_compositions",
        "n_composition_facet",
        "n_composition_facet_termination",
        "static_steps",
        "mpid_entries",
        "facet_entries",
        "termination_entries",
        "files_with_steps",
        "files_without_steps",
        "files_filename_mismatch",
        "errors",
    ]

    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for source in sorted(merged):
            bucket = merged[source]
            writer.writerow(
                {
                    "source": source,
                    "files_seen": bucket["files_seen"],
                    "n_top_level_compositions": set_size(bucket["top_level_compositions"]),
                    "n_mpids": set_size(bucket["mpids"]),
                    "n_compositions": set_size(bucket["compositions"]),
                    "n_composition_facet": set_size(bucket["composition_facet"]),
                    "n_composition_facet_termination": set_size(bucket["composition_facet_termination"]),
                    "static_steps": bucket["static_steps"],
                    "mpid_entries": bucket["mpid_entries"],
                    "facet_entries": bucket["facet_entries"],
                    "termination_entries": bucket["termination_entries"],
                    "files_with_steps": bucket["files_with_steps"],
                    "files_without_steps": bucket["files_without_steps"],
                    "files_filename_mismatch": bucket["files_filename_mismatch"],
                    "errors": bucket["errors"],
                }
            )


def write_suspicious_files_csv(out_path: str, summaries: List[dict]) -> None:
    fieldnames = [
        "source",
        "file",
        "file_stem",
        "n_top_level_compositions",
        "filename_matches_top_level",
        "has_any_steps",
        "static_steps",
        "mpid_entries",
        "facet_entries",
        "termination_entries",
        "reason",
    ]

    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            reasons = []
            if summary.get("n_top_level_compositions", 0) == 0:
                reasons.append("no_top_level_composition")
            if summary.get("n_top_level_compositions", 0) > 1:
                reasons.append("multiple_top_level_compositions")
            if not summary.get("filename_matches_top_level", False):
                reasons.append("filename_mismatch")
            if not summary.get("has_any_steps", False):
                reasons.append("no_dft_steps")

            if reasons:
                writer.writerow(
                    {
                        "source": summary["source"],
                        "file": summary["file"],
                        "file_stem": summary["file_stem"],
                        "n_top_level_compositions": summary.get("n_top_level_compositions", 0),
                        "filename_matches_top_level": summary.get("filename_matches_top_level", False),
                        "has_any_steps": summary.get("has_any_steps", False),
                        "static_steps": summary.get("static_steps", 0),
                        "mpid_entries": summary.get("mpid_entries", 0),
                        "facet_entries": summary.get("facet_entries", 0),
                        "termination_entries": summary.get("termination_entries", 0),
                        "reason": ";".join(reasons),
                    }
                )


def write_pairwise_comparison(out_path: str, merged: Dict[str, dict]) -> None:
    pairs = [("composition", "merged"), ("composition", "filtered"), ("merged", "filtered")]
    rows = []

    for baseline_name, comparison_name in pairs:
        if baseline_name not in merged or comparison_name not in merged:
            continue

        baseline = merged[baseline_name]
        comparison = merged[comparison_name]

        lost_compositions = len(baseline["compositions"] - comparison["compositions"])
        lost_facets = len(baseline["composition_facet"] - comparison["composition_facet"])
        lost_terminations = len(baseline["composition_facet_termination"] - comparison["composition_facet_termination"])
        lost_steps = max(0, baseline["static_steps"] - comparison["static_steps"])

        rows.append(
            {
                "baseline": baseline_name,
                "comparison": comparison_name,
                "shared_compositions": len(baseline["compositions"] & comparison["compositions"]),
                "lost_compositions": lost_compositions,
                "lost_compositions_pct": (lost_compositions / len(baseline["compositions"]) * 100.0)
                if baseline["compositions"]
                else 0.0,
                "shared_composition_facet": len(baseline["composition_facet"] & comparison["composition_facet"]),
                "lost_composition_facet": lost_facets,
                "lost_composition_facet_pct": (lost_facets / len(baseline["composition_facet"]) * 100.0)
                if baseline["composition_facet"]
                else 0.0,
                "shared_composition_facet_termination": len(
                    baseline["composition_facet_termination"] & comparison["composition_facet_termination"]
                ),
                "lost_composition_facet_termination": lost_terminations,
                "lost_composition_facet_termination_pct": (lost_terminations / len(baseline["composition_facet_termination"]) * 100.0)
                if baseline["composition_facet_termination"]
                else 0.0,
                "baseline_static_steps": baseline["static_steps"],
                "comparison_static_steps": comparison["static_steps"],
                "lost_static_steps": lost_steps,
                "lost_static_steps_pct": (lost_steps / baseline["static_steps"] * 100.0) if baseline["static_steps"] else 0.0,
            }
        )

    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "baseline",
            "comparison",
            "shared_compositions",
            "lost_compositions",
            "lost_compositions_pct",
            "shared_composition_facet",
            "lost_composition_facet",
            "lost_composition_facet_pct",
            "shared_composition_facet_termination",
            "lost_composition_facet_termination",
            "lost_composition_facet_termination_pct",
            "baseline_static_steps",
            "comparison_static_steps",
            "lost_static_steps",
            "lost_static_steps_pct",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def collect_files(input_dirs: Dict[str, str]) -> List[Tuple[str, str]]:
    tasks: List[Tuple[str, str]] = []
    for source, input_dir in input_dirs.items():
        file_paths = sorted(glob.glob(os.path.join(input_dir, "*.json")))
        for file_path in file_paths:
            tasks.append((file_path, source))
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Count DFT structure statistics from JSON folders")
    parser.add_argument("--composition-dir", type=str, default=DEFAULT_INPUT_DIRS["composition"])
    parser.add_argument("--merged-dir", type=str, default=DEFAULT_INPUT_DIRS["merged"])
    parser.add_argument("--filtered-dir", type=str, default=DEFAULT_INPUT_DIRS["filtered"])
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--cores", type=int, default=None)
    args = parser.parse_args()

    input_dirs = {
        "composition": args.composition_dir,
        "merged": args.merged_dir,
        "filtered": args.filtered_dir,
    }

    os.makedirs(args.out_dir, exist_ok=True)

    tasks = collect_files(input_dirs)
    if not tasks:
        raise SystemExit("No JSON files found in the provided input directories.")

    n_processes = args.cores if args.cores is not None else min(mp.cpu_count(), len(tasks))

    print("=" * 72)
    print("COUNT DFT STATISTICS")
    for source, input_dir in input_dirs.items():
        print(f"{source:>11}: {input_dir}")
    print(f"Files: {len(tasks)} | Cores: {n_processes}")
    print("=" * 72)

    with mp.Pool(processes=n_processes) as pool:
        summaries = list(tqdm(pool.imap_unordered(summarize_file, tasks), total=len(tasks)))

    merged = merge_summaries(summaries)

    summary_csv = os.path.join(args.out_dir, "dft_stats_summary.csv")
    comparison_csv = os.path.join(args.out_dir, "dft_stats_comparison.csv")
    suspicious_csv = os.path.join(args.out_dir, "dft_stats_suspicious_files.csv")
    write_summary_csv(summary_csv, merged)
    write_pairwise_comparison(comparison_csv, merged)
    write_suspicious_files_csv(suspicious_csv, summaries)

    print(f"Wrote summary: {summary_csv}")
    print(f"Wrote comparison: {comparison_csv}")
    print(f"Wrote suspicious file report: {suspicious_csv}")


if __name__ == "__main__":
    main()