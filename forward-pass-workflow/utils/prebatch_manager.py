"""
Prebatch Manager - Handles creation, discovery, and management of prebatched structure data.

Prebatches are model-agnostic structure groupings that can be reused across multiple models.
This module enables efficient multi-model evaluation by creating batches once and reusing
them for all models, reducing redundant JSON parsing and memory overhead.
"""

import json
import hashlib
import time
from pathlib import Path
from typing import Dict, Optional, Tuple, List
from datetime import datetime


class PrebatchManager:
    """
    Manages prebatched structure data for efficient multi-model evaluation.
    
    Key responsibilities:
    - Compute and track SHA256 hashes of source structure files
    - Load and persist metadata about available prebatches
    - Find existing prebatches matching (source_file, batch_size) pairs
    - Validate prebatch integrity (all batch files present)
    - Register new prebatches when they are created
    """
    
    def __init__(self, prebatch_root: str = None, verbose: bool = False, strict_validation: bool = False):
        """
        Initialize the prebatch manager.
        
        Args:
            prebatch_root: Root directory for prebatched data. Defaults to 
                          FP-evaluations/prebatched-data/ relative to repo root.
            verbose: Enable verbose logging
        """
        self.verbose = verbose
        self.strict_validation = strict_validation
        
        if prebatch_root is None:
            # Derive path from this file's location
            # forward-pass-workflow/utils/prebatch_manager.py
            # -> FP-benchmarking-concise/FP-evaluations/prebatched-data/
            current_file = Path(__file__).resolve()
            workflow_utils = current_file.parent
            workflow_root = workflow_utils.parent
            fp_benchmarking_concise = workflow_root.parent
            prebatch_root = fp_benchmarking_concise / "FP-evaluations" / "prebatched-data"
        else:
            prebatch_root = Path(prebatch_root)
        
        self.prebatch_root = prebatch_root
        self.metadata_file = self.prebatch_root / "prebatch_metadata.json"
        
        # Ensure prebatch root exists
        self.prebatch_root.mkdir(parents=True, exist_ok=True)
        
        # Load or initialize metadata
        self._metadata = self._load_metadata()

    @staticmethod
    def _get_file_stat_signature(filepath: str) -> Tuple[int, int]:
        """
        Return lightweight file-change signature.

        Args:
            filepath: Path to source file

        Returns:
            Tuple of (size_bytes, mtime_ns)
        """
        path = Path(filepath)
        stat = path.stat()
        return stat.st_size, stat.st_mtime_ns
    
    def _load_metadata(self) -> Dict:
        """Load prebatch metadata from disk, or return empty template if not found."""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, "r") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError) as e:
                if self.verbose:
                    print(f"Warning: Could not load metadata from {self.metadata_file}: {e}")
                return self._get_empty_metadata()
        return self._get_empty_metadata()
    
    def _get_empty_metadata(self) -> Dict:
        """Return empty metadata template."""
        return {
            "version": "1.0",
            "last_updated": datetime.now().isoformat(),
            "prebatches": {}
        }
    
    def _save_metadata(self):
        """Persist metadata to disk."""
        self._metadata["last_updated"] = datetime.now().isoformat()
        try:
            with open(self.metadata_file, "w") as f:
                json.dump(self._metadata, f, indent=2)
            if self.verbose:
                print(f"Saved prebatch metadata to {self.metadata_file}")
        except IOError as e:
            print(f"Error saving metadata: {e}")
    
    @staticmethod
    def compute_file_hash(filepath: str, algorithm: str = "sha256") -> str:
        """
        Compute hash of a file.
        
        Args:
            filepath: Path to file to hash
            algorithm: Hash algorithm (default: sha256)
        
        Returns:
            Hash string in format "algorithm:hexdigest"
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")
        
        hash_obj = hashlib.new(algorithm)
        
        # Read file in chunks to handle large files efficiently
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                hash_obj.update(chunk)
        
        return f"{algorithm}:{hash_obj.hexdigest()}"
    
    def find_matching_prebatch(self, source_file: str, batch_size: int) -> Optional[str]:
        """
        Find a prebatch that matches the given source file and batch size.
        
        Args:
            source_file: Path to structure file
            batch_size: Desired batch size
        
        Returns:
            Prebatch directory name if found, None otherwise.
            The return value can be used to construct the full path:
            self.prebatch_root / prebatch_dir_name
        """
        source_file = str(Path(source_file).resolve())
        source_size, source_mtime_ns = self._get_file_stat_signature(source_file)
        source_hash = None
        
        for prebatch_key, metadata in self._metadata.get("prebatches", {}).items():
            # Normalize paths for comparison
            meta_source = str(Path(metadata.get("source_file", "")).resolve())
            
            if meta_source != source_file or metadata.get("batch_size") != batch_size:
                continue

            prebatch_dir = self.prebatch_root / prebatch_key
            if not prebatch_dir.exists():
                if self.verbose:
                    print(f"Skipping metadata entry with missing directory: {prebatch_dir}")
                continue

            meta_size = metadata.get("source_size_bytes")
            meta_mtime_ns = metadata.get("source_mtime_ns")

            # Fast path: if lightweight file signature matches, reuse immediately.
            if meta_size is not None and meta_mtime_ns is not None:
                if int(meta_size) == int(source_size) and int(meta_mtime_ns) == int(source_mtime_ns):
                    if self.verbose:
                        print(f"Found matching prebatch via file stats: {prebatch_key}")
                    return prebatch_key

                # Signature mismatch: hash-verify as a fallback before rejecting.
                if metadata.get("source_hash"):
                    if source_hash is None:
                        if self.verbose:
                            print("File stat signature changed; verifying with source hash...")
                        source_hash = self.compute_file_hash(source_file)

                    if metadata.get("source_hash") == source_hash:
                        if self.verbose:
                            print(f"Found matching prebatch via hash fallback: {prebatch_key}")
                        return prebatch_key
                continue

            # Backward compatibility path for older metadata entries.
            # Default behavior trusts source path + batch size + prebatch existence,
            # avoiding expensive hashing for very large source files.
            if not self.strict_validation:
                if self.verbose:
                    print(f"Found matching prebatch via legacy metadata: {prebatch_key}")
                return prebatch_key

            # Optional strict mode: verify legacy entries by hash.
            if metadata.get("source_hash"):
                if source_hash is None:
                    if self.verbose:
                        print("Strict validation enabled; computing source hash...")
                    source_hash = self.compute_file_hash(source_file)

                if metadata.get("source_hash") == source_hash:
                    if self.verbose:
                        print(f"Found matching prebatch via strict hash validation: {prebatch_key}")
                    return prebatch_key
        
        if self.verbose:
            print(f"No matching prebatch found for {source_file} with batch_size={batch_size}")
        return None
    
    def register_prebatch(self, 
                         prebatch_dir_name: str,
                         source_file: str,
                         batch_size: int,
                         format_type: str,
                         num_batches: int,
                         total_structures: int) -> None:
        """
        Register a newly created prebatch in the master metadata.
        
        Args:
            prebatch_dir_name: Name of prebatch directory (e.g., "all-slabs_batch-32")
            source_file: Path to source structure file
            batch_size: Number of structures per batch
            format_type: Structure format (bulk, slab, interface, etc.)
            num_batches: Total number of batches created
            total_structures: Total number of structures across all batches
        """
        source_file = str(Path(source_file).resolve())
        source_hash = self.compute_file_hash(source_file)
        source_size, source_mtime_ns = self._get_file_stat_signature(source_file)
        
        self._metadata["prebatches"][prebatch_dir_name] = {
            "source_file": source_file,
            "source_hash": source_hash,
            "source_size_bytes": source_size,
            "source_mtime_ns": source_mtime_ns,
            "batch_size": batch_size,
            "format": format_type,
            "num_batches": num_batches,
            "total_structures": total_structures,
            "created_date": datetime.now().isoformat(),
        }
        
        self._save_metadata()
        
        if self.verbose:
            print(f"Registered prebatch: {prebatch_dir_name}")
    
    def validate_prebatch_integrity(self, prebatch_dir_name: str) -> Tuple[bool, List[str]]:
        """
        Validate that all batch files exist for a prebatch.
        
        Args:
            prebatch_dir_name: Name of prebatch directory
        
        Returns:
            (is_valid, missing_files) - Tuple of bool and list of missing file names
        """
        if prebatch_dir_name not in self._metadata.get("prebatches", {}):
            return False, [f"Prebatch not found in metadata: {prebatch_dir_name}"]
        
        metadata = self._metadata["prebatches"][prebatch_dir_name]
        prebatch_dir = self.prebatch_root / prebatch_dir_name
        
        if not prebatch_dir.exists():
            return False, [f"Prebatch directory not found: {prebatch_dir}"]
        
        # Check that batch_metadata.json exists
        batch_meta_file = prebatch_dir / "batch_metadata.json"
        if not batch_meta_file.exists():
            return False, [f"batch_metadata.json not found in {prebatch_dir}"]
        
        # Check that batch directories and files exist.
        # Supports multiple naming conventions:
        #   - <prebatch_dir>/<batch_id>/<batch_id>.json (nested)
        #   - <prebatch_dir>/<batch_id>.json (flat)
        # The batch_id may include format infix (e.g., "-slab-") depending on creation origin.
        num_batches = metadata.get("num_batches", 0)
        
        # List actual subdirectories containing "batch_" to handle various naming schemes
        try:
            batch_dirs = sorted([
                d for d in prebatch_dir.iterdir()
                if d.is_dir() and "batch_" in d.name
            ])
        except (OSError, PermissionError) as e:
            return False, [f"Cannot list batch directories: {e}"]
        
        # Check if we found batch directories
        if not batch_dirs:
            # Fallback: check for flat batch files at root
            batch_files = sorted([
                f for f in prebatch_dir.iterdir()
                if f.is_file() and f.name.endswith(".json") and "batch_" in f.name
            ])
            if len(batch_files) >= num_batches:
                return True, []
            else:
                return False, [f"Expected {num_batches} batch files, found {len(batch_files)}"]
        
        # Verify nested batch structure: each batch_dir should contain a .json file with matching name
        missing_files = []
        for batch_dir in batch_dirs:
            batch_id = batch_dir.name
            batch_file = batch_dir / f"{batch_id}.json"
            
            if not batch_file.exists():
                missing_files.append(str(batch_file))
        
        is_valid = len(missing_files) == 0
        return is_valid, missing_files
    
    def get_prebatch_path(self, prebatch_dir_name: str) -> Path:
        """
        Get the full path to a prebatch directory.
        
        Args:
            prebatch_dir_name: Name of prebatch directory
        
        Returns:
            Full Path object to prebatch directory
        """
        return self.prebatch_root / prebatch_dir_name
    
    def list_prebatches(self) -> Dict[str, Dict]:
        """
        List all registered prebatches.
        
        Returns:
            Dictionary of prebatch_name -> metadata
        """
        return self._metadata.get("prebatches", {})
    
    def create_prebatch_dir_name(self, data_name: str, batch_size: int) -> str:
        """
        Create a standard prebatch directory name.
        
        Args:
            data_name: Name of data (e.g., "all-slabs", "bulk")
            batch_size: Batch size
        
        Returns:
            Directory name in format "{data_name}_batch-{batch_size}"
        """
        return f"{data_name}_batch-{batch_size}"
    
    def write_batch_metadata(self, 
                            prebatch_dir: str,
                            batch_dir_name: str,
                            source_file: str,
                            batch_size: int,
                            format_type: str,
                            total_batches: int,
                            total_structures: int) -> None:
        """
        Write batch_metadata.json file for a prebatch directory.
        
        Args:
            prebatch_dir: Path to prebatch directory
            batch_dir_name: Name of prebatch directory
            source_file: Path to source structure file
            batch_size: Batch size
            format_type: Structure format
            total_batches: Total number of batches
            total_structures: Total number of structures
        """
        prebatch_path = Path(prebatch_dir)
        prebatch_path.mkdir(parents=True, exist_ok=True)
        
        source_hash = self.compute_file_hash(source_file)
        source_size, source_mtime_ns = self._get_file_stat_signature(source_file)
        
        batch_metadata = {
            "batch_dir_name": batch_dir_name,
            "source_file": str(Path(source_file).resolve()),
            "source_hash": source_hash,
            "source_size_bytes": source_size,
            "source_mtime_ns": source_mtime_ns,
            "batch_size": batch_size,
            "format": format_type,
            "structure_format": format_type,
            "total_batches": total_batches,
            "total_structures": total_structures,
            "created_date": datetime.now().isoformat(),
            "created_by": "prebatch_manager.py v1.0"
        }
        
        metadata_file = prebatch_path / "batch_metadata.json"
        with open(metadata_file, "w") as f:
            json.dump(batch_metadata, f, indent=2)
        
        if self.verbose:
            print(f"Wrote batch metadata to {metadata_file}")
