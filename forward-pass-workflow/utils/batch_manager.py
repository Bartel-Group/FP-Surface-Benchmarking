#!/usr/bin/env python3
"""
Batch Manager for Forward Pass Workflow

This module provides batch completion checking and file management functionality.
"""
import os
import warnings
from typing import Dict, Any, List

try:
    import ujson
    USE_UJSON = True
except ImportError:
    import json
    USE_UJSON = False

from .cache_manager import CacheManager


class BatchManager:
    """
    Manager for batch operations and completion checking.
    
    Handles batch completion verification, file existence checking,
    and batch reference file caching.
    """
    
    def __init__(self, cache_manager: CacheManager = None, no_cache: bool = False):
        """
        Initialize the batch manager.
        
        Args:
            cache_manager: Optional CacheManager instance for caching operations
            no_cache: Disable caching if True
        """
        self.cache_manager = cache_manager or CacheManager()
        self.no_cache = no_cache
    
    def check_batch_completion(self, batch: Dict[str, Any], use_cache: bool = True) -> bool:
        """
        Check if a batch has completed successfully with optional caching.
        
        Verifies batch completion status and validates that the number of results
        matches the expected number of structures in the batch. Uses caching to avoid
        repeated file I/O operations during the same workflow run.
        
        Args:
            batch: Batch metadata dictionary containing batch_dir and results_file
            use_cache: Whether to use cached completion status (default True)
            
        Returns:
            True if batch has completed successfully with correct number of results,
            False otherwise
        """
        batch_id = batch["batch_id"]
        batch_dir = batch["batch_dir"]
        results_file = batch["results_file"]
        
        # Try to load cached completion status if requested
        if use_cache and not self.no_cache:
            # For simplicity, use a basic cache key approach
            # In a more complete implementation, this would integrate with job cache
            cache_key = f"batch_completion_{batch_id}"
            # This is a simplified cache check - the actual cache manager uses job cache structure
            # We'll create a mock job cache for this check
            mock_job_cache = {"completion_status": {}}
            cached_result = self.cache_manager.get_cached_completion_status(batch_id, results_file, mock_job_cache)
            if cached_result is not None:
                return cached_result
        
        # Perform actual completion check
        result = self.perform_batch_completion_check(batch)
        
        # Cache the result if requested
        if use_cache and not self.no_cache:
            # Cache the completion status using the cache manager's structure
            mock_job_cache = {"completion_status": {}}
            self.cache_manager.cache_completion_status(batch_id, results_file, result, mock_job_cache)
        
        return result
    
    def perform_batch_completion_check(self, batch: Dict[str, Any]) -> bool:
        """
        Perform the actual batch completion check without caching.
        
        This is the core completion checking logic separated from caching
        for better testability and maintainability.
        
        Args:
            batch: Batch metadata dictionary containing batch_dir and results_file
            
        Returns:
            True if batch has completed successfully, False otherwise
        """
        results_file = batch["results_file"]
        
        # Check if results file exists
        if not os.path.exists(results_file):
            return False
            
        try:
            # Load and validate results file
            with open(results_file, "r", encoding="utf-8") as f:
                if USE_UJSON:
                    results = ujson.load(f)
                else:
                    results = json.load(f)
            
            # Check if we have any results
            if not results or len(results) == 0:
                return False
            
            # Get expected number of structures - try simplified format first
            expected_count = None
            batch_dir = batch["batch_dir"]
            batch_id = batch["batch_id"]
            
            # Try simplified batch format first
            batch_file = os.path.join(batch_dir, f"{batch_id}.json")
            if os.path.exists(batch_file):
                try:
                    with open(batch_file, "r", encoding="utf-8") as f:
                        if USE_UJSON:
                            batch_data = ujson.load(f)
                        else:
                            batch_data = json.load(f)
                    
                    if "structures" in batch_data:
                        expected_count = len(batch_data["structures"])
                    elif "metadata" in batch_data and "batch_size" in batch_data["metadata"]:
                        expected_count = batch_data["metadata"]["batch_size"]
                except Exception:
                    pass
            
            # Fall back to legacy batch reference file
            if expected_count is None:
                batch_ref_file = os.path.join(batch_dir, f"{batch_id}_refs.json")
                batch_refs = self.load_batch_refs_cached(batch_ref_file)
                if batch_refs:
                    # Get expected count from metadata or structure references
                    if "metadata" in batch_refs and "batch_size" in batch_refs["metadata"]:
                        expected_count = batch_refs["metadata"]["batch_size"]
                    elif "structure_references" in batch_refs:
                        expected_count = len(batch_refs["structure_references"])
            
            # If we couldn't determine expected count, fall back to basic validation
            if expected_count is None:
                return True  # Just check that we have some results
            
            # Check if actual results match expected count
            actual_count = len(results)
            if actual_count != expected_count:
                return False
            
            # All checks passed
            return True
            
        except Exception as e:
            return False

    def clear_batch_cache(self):
        """
        Clear batch reference file cache to free memory.
        """
        self.cache_manager.clear_batch_refs_cache()
        print("All caches cleared via CacheManager")

    def load_batch_refs_cached(self, batch_ref_file: str) -> Dict[str, Any]:
        """
        Load batch reference file with caching to avoid repeated file I/O.
        
        Args:
            batch_ref_file: Path to batch reference file
            
        Returns:
            Batch reference dictionary or None if file doesn't exist/is invalid
        """
        if not os.path.exists(batch_ref_file):
            return None
            
        # If caching is disabled, load directly
        if self.no_cache:
            try:
                with open(batch_ref_file, "r", encoding="utf-8") as f:
                    if USE_UJSON:
                        return ujson.load(f)
                    else:
                        return json.load(f)
            except (json.JSONDecodeError, FileNotFoundError, IOError) as e:
                print(f"Error loading batch reference file {batch_ref_file}: {e}")
                return None
        
        # Check if we have this file cached using the cache manager
        cached_batch_refs = self.cache_manager.get_cached_batch_refs(batch_ref_file)
        if cached_batch_refs is not None:
            return cached_batch_refs
        
        # Load file and cache it using the cache manager
        try:
            with open(batch_ref_file, "r", encoding="utf-8") as f:
                if USE_UJSON:
                    batch_refs = ujson.load(f)
                else:
                    batch_refs = json.load(f)
            
            # Cache the loaded data using cache manager
            self.cache_manager.cache_batch_refs(batch_ref_file, batch_refs)
            
            return batch_refs
            
        except Exception as e:
            warnings.warn(f"Could not load batch reference file {batch_ref_file}: {e}")
            return None

    def batch_file_existence_check(self, file_paths: List[str]) -> Dict[str, bool]:
        """
        Efficiently check existence of multiple files in batch.
        
        This method can be more efficient than individual os.path.exists() calls
        when checking many files, especially on network file systems.
        
        Args:
            file_paths: List of file paths to check
            
        Returns:
            Dictionary mapping file paths to existence status
        """
        existence_map = {}
        
        # Group files by directory for efficient checking
        dir_groups = {}
        for file_path in file_paths:
            dir_path = os.path.dirname(file_path)
            filename = os.path.basename(file_path)
            
            if dir_path not in dir_groups:
                dir_groups[dir_path] = []
            dir_groups[dir_path].append((file_path, filename))
        
        # Check existence by directory
        for dir_path, files_in_dir in dir_groups.items():
            try:
                if os.path.exists(dir_path):
                    dir_contents = set(os.listdir(dir_path))
                    for file_path, filename in files_in_dir:
                        existence_map[file_path] = filename in dir_contents
                else:
                    for file_path, filename in files_in_dir:
                        existence_map[file_path] = False
            except (OSError, PermissionError):
                # Fall back to individual checks for this directory
                for file_path, filename in files_in_dir:
                    existence_map[file_path] = os.path.exists(file_path)
        
        return existence_map
