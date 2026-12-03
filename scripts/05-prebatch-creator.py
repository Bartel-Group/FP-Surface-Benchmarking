#!/usr/bin/env python3
"""
prebatch_creator.py

Utility to create reusable prebatched-data from a large structure JSON.

Usage examples:
  python scripts/prebatch_creator.py --structure-file ../data/4_strucs/4_slab_strucs_all.json --batch-sizes 32,64 --data-name all-slabs

This script will create prebatches under FP-evaluations/prebatched-data by default.
"""
import argparse
import shutil
import sys
import os
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
WORKFLOW_DIR = SCRIPT_DIR.parent / "forward-pass-workflow"
sys.path.insert(0, str(WORKFLOW_DIR))

from utils.structure_file_utils import StructureFileUtils
from utils.prebatch_manager import PrebatchManager


def infer_data_name(structure_file: str) -> str:
    name = Path(structure_file).stem
    if name.startswith("4_"):
        return name[2:]
    return name


def parse_batch_sizes(value: str):
    parts = []
    for token in value.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            parts.append(int(token))
        except ValueError:
            raise argparse.ArgumentTypeError(f"Invalid batch size: {token}")
    if not parts:
        raise argparse.ArgumentTypeError("At least one batch size is required")
    return parts


def main():
    parser = argparse.ArgumentParser(description="Create reusable prebatched-data for structure files")
    parser.add_argument("--structure-file", required=True, help="Path to structure JSON file")
    parser.add_argument("--batch-sizes", required=True, help="Comma-separated list of batch sizes, e.g. 32,64", type=parse_batch_sizes)
    parser.add_argument("--data-name", help="Optional data name to use in prebatch dir (defaults inferred)")
    parser.add_argument("--prebatch-root", help="Optional prebatch root directory (defaults FP-evaluations/prebatched-data)")
    parser.add_argument("--force", action="store_true", help="Force recreate prebatches even if they exist")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be done without creating files")

    args = parser.parse_args()

    structure_file = str(Path(args.structure_file).resolve())
    if not Path(structure_file).exists():
        print(f"Error: structure file not found: {structure_file}")
        sys.exit(2)

    data_name = args.data_name or infer_data_name(structure_file)

    # Initialize managers
    prebatch_mgr = PrebatchManager(prebatch_root=args.prebatch_root, verbose=True)
    sfu = StructureFileUtils()

    for batch_size in args.batch_sizes:
        prebatch_dir_name = prebatch_mgr.create_prebatch_dir_name(data_name, batch_size)
        print(f"\n=== Prebatch: {prebatch_dir_name} (batch_size={batch_size}) ===")

        existing = None
        try:
            existing = prebatch_mgr.find_matching_prebatch(structure_file, batch_size)
        except Exception as e:
            print(f"Warning: could not check existing prebatches: {e}")

        if existing and not args.force:
            print(f"Found existing matching prebatch: {existing} -> skipping")
            continue

        if args.dry_run:
            print("Dry run: would create prebatch (skipping actual work)")
            continue

        # Write directly into the final prebatch directory so the output is reusable immediately.
        target_prebatch_dir = prebatch_mgr.get_prebatch_path(prebatch_dir_name)
        if target_prebatch_dir.exists() and args.force:
            print(f"Removing existing prebatch dir: {target_prebatch_dir}")
            shutil.rmtree(target_prebatch_dir)
        target_prebatch_dir.mkdir(parents=True, exist_ok=True)

        print(f"Creating batches directly in: {target_prebatch_dir}")

        # Use the prebatch_dir_name as model_id so created batch files are model-agnostic.
        # This matches the directory naming used for reusable prebatches.
        structure_index, batches = sfu.create_index_and_batches(
            structure_file,
            batch_size,
            str(target_prebatch_dir),
            prebatch_dir_name,
            prebatch_dir=str(target_prebatch_dir),
        )

        total_structures = structure_index.get("metadata", {}).get("total_structures", 0)
        fmt = structure_index.get("format", "unknown")

        prebatch_mgr.write_batch_metadata(
            prebatch_dir=str(target_prebatch_dir),
            batch_dir_name=prebatch_dir_name,
            source_file=structure_file,
            batch_size=batch_size,
            format_type=fmt,
            total_batches=len(batches),
            total_structures=total_structures,
        )

        prebatch_mgr.register_prebatch(
            prebatch_dir_name=prebatch_dir_name,
            source_file=structure_file,
            batch_size=batch_size,
            format_type=fmt,
            num_batches=len(batches),
            total_structures=total_structures,
        )

        print(f"Registered prebatch: {prebatch_dir_name} ({len(batches)} batches, {total_structures} structures)")


if __name__ == "__main__":
    main()
