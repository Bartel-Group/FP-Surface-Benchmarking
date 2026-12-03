#!/usr/bin/env python3
"""
Cache Manager for Forward Pass Workflow

This module provides centralized caching functionality for the workflow system,
managing various types of caches including job cache, completion cache, queue cache,
and batch reference cache.
"""
import os
import time
import datetime
import warnings
from typing import Dict, Any, Optional

try:
    import ujson
    USE_UJSON = True
except ImportError:
    import json
    USE_UJSON = False


class CacheManager:
    """
    Centralized cache management for the Forward Pass Workflow.
    
    Manages multiple types of caches:
    - Job cache (persistent, tracks batch-to-job mappings)
    - Completion status cache (persistent, tracks batch completion)
    - Queue status cache (runtime, TTL-based)
    - Batch reference cache (runtime, file modification-based)
    """
    
    def __init__(self, no_cache: bool = False, queue_cache_ttl: int = 30):
        """
        Initialize the cache manager.
        
        Args:
            no_cache: Disable all runtime caching
            queue_cache_ttl: Time-to-live for queue status cache in seconds
        """
        self.no_cache = no_cache
        self.queue_cache_ttl = queue_cache_ttl
        
        # Runtime caches
        self._queue_status_cache = None
        self._queue_status_cache_time = None
        self._batch_refs_cache = {}
        
    def clear_all_runtime_caches(self):
        """Clear all runtime caches."""
        self._queue_status_cache = None
        self._queue_status_cache_time = None
        self._batch_refs_cache.clear()
        print("All runtime caches cleared")
    
    # ========== Queue Status Cache ==========
    
    def get_cached_queue_status(self) -> Optional[Dict[str, str]]:
        """
        Get cached queue status if still valid.
        
        Returns:
            Cached queue status dict or None if cache miss/expired
        """
        if self.no_cache:
            return None
            
        current_time = time.time()
        
        if (self._queue_status_cache is not None and 
            self._queue_status_cache_time is not None and
            (current_time - self._queue_status_cache_time) < self.queue_cache_ttl):
            return self._queue_status_cache
        
        return None
    
    def cache_queue_status(self, queue_status: Dict[str, str]):
        """
        Cache queue status with timestamp.
        
        Args:
            queue_status: Queue status dictionary to cache
        """
        if not self.no_cache:
            self._queue_status_cache = queue_status
            self._queue_status_cache_time = time.time()
    
    # ========== Batch Reference File Cache ==========
    
    def get_cached_batch_refs(self, batch_ref_file: str) -> Optional[Dict[str, Any]]:
        """
        Get cached batch reference file data if still valid.
        
        Args:
            batch_ref_file: Path to batch reference file
            
        Returns:
            Cached batch refs dict or None if cache miss/file changed
        """
        if self.no_cache or not os.path.exists(batch_ref_file):
            return None
            
        file_mtime = os.path.getmtime(batch_ref_file)
        cache_key = batch_ref_file
        
        if cache_key in self._batch_refs_cache:
            cached_entry = self._batch_refs_cache[cache_key]
            if cached_entry.get("mtime") == file_mtime:
                return cached_entry.get("data")
        
        return None
    
    def cache_batch_refs(self, batch_ref_file: str, batch_refs: Dict[str, Any]):
        """
        Cache batch reference file data with modification time.
        
        Args:
            batch_ref_file: Path to batch reference file
            batch_refs: Batch reference data to cache
        """
        if not self.no_cache and os.path.exists(batch_ref_file):
            file_mtime = os.path.getmtime(batch_ref_file)
            self._batch_refs_cache[batch_ref_file] = {
                "data": batch_refs,
                "mtime": file_mtime
            }
    
    def clear_batch_refs_cache(self):
        """Clear batch reference file cache."""
        self._batch_refs_cache.clear()
        print("Batch reference cache cleared")
    
    # ========== Persistent Job Cache ==========
    
    def load_job_cache(self, calcs_dir: str) -> Dict[str, Any]:
        """
        Load persistent job cache from file.
        
        Args:
            calcs_dir: Calculations directory containing job cache
            
        Returns:
            Job cache dictionary with default structure if file doesn't exist
        """
        cache_file = os.path.join(calcs_dir, "job_cache.json")
        if os.path.exists(cache_file):
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    if USE_UJSON:
                        return ujson.load(f)
                    else:
                        return json.load(f)
            except Exception as e:
                warnings.warn(f"Could not load job cache: {e}")
        
        return {
            "batch_to_job": {},  # batch_id -> job_id mapping
            "job_to_batch": {},  # job_id -> batch_id mapping  
            "submission_history": [],  # list of submission events
            "completion_status": {},  # batch_id -> completion info mapping
            "last_updated": None
        }
    
    def save_job_cache(self, calcs_dir: str, job_cache: Dict[str, Any]):
        """
        Save persistent job cache to file.
        
        Args:
            calcs_dir: Calculations directory to save cache
            job_cache: Job cache dictionary to save
        """
        cache_file = os.path.join(calcs_dir, "job_cache.json")
        try:
            current_time = datetime.datetime.now().isoformat()
            job_cache["last_updated"] = current_time
            
            # Update timestamps in completion cache entries
            completion_cache = job_cache.get("completion_status", {})
            for batch_id, entry in completion_cache.items():
                if "last_checked" not in entry or entry["last_checked"] is None:
                    entry["last_checked"] = current_time
            
            with open(cache_file, "w", encoding="utf-8") as f:
                if USE_UJSON:
                    f.write(ujson.dumps(job_cache, indent=2, ensure_ascii=False))
                else:
                    json.dump(job_cache, f, indent=2, ensure_ascii=False)
        except Exception as e:
            warnings.warn(f"Could not save job cache: {e}")
    
    def get_job_cache(self, batch_id: str, calcs_dir: str = None) -> Optional[str]:
        """
        Get cached job ID for a specific batch.
        
        Args:
            batch_id: Batch identifier to look up
            calcs_dir: Calculations directory (if not provided, uses current cache)
            
        Returns:
            Job ID if found in cache, None otherwise
        """
        if calcs_dir:
            # Load job cache from directory
            job_cache = self.load_job_cache(calcs_dir)
        else:
            # Use current job cache if available
            job_cache = getattr(self, '_current_job_cache', None)
            if not job_cache:
                return None
        
        batch_to_job = job_cache.get("batch_to_job", {})
        return batch_to_job.get(batch_id, None)
    
    def set_job_cache(self, batch_id: str, job_id: str, calcs_dir: str = None):
        """
        Set cached job ID for a specific batch.
        
        Args:
            batch_id: Batch identifier
            job_id: Job ID to cache
            calcs_dir: Calculations directory (if not provided, updates current cache)
        """
        if calcs_dir:
            # Load existing job cache from directory
            job_cache = self.load_job_cache(calcs_dir)
        else:
            # Use current job cache if available, or create new one
            job_cache = getattr(self, '_current_job_cache', self._get_empty_job_cache())
            
        # Update batch to job mapping
        batch_to_job = job_cache.get("batch_to_job", {})
        job_to_batch = job_cache.get("job_to_batch", {})
        
        batch_to_job[batch_id] = job_id
        job_to_batch[job_id] = batch_id
        
        job_cache["batch_to_job"] = batch_to_job
        job_cache["job_to_batch"] = job_to_batch
        
        if calcs_dir:
            # Save updated cache back to file
            self.save_job_cache(calcs_dir, job_cache)
        else:
            # Update current cache
            self._current_job_cache = job_cache
    
    def _get_empty_job_cache(self) -> Dict[str, Any]:
        """Get empty job cache structure."""
        return {
            "batch_to_job": {},
            "job_to_batch": {},
            "completion_status": {},
            "last_updated": None
        }
    
    # ========== Completion Status Cache ==========
    
    def get_cached_completion_status(self, batch_id: str, results_file: str, job_cache: Dict[str, Any]) -> Optional[bool]:
        """
        Get cached completion status if still valid.
        
        Args:
            batch_id: Batch identifier
            results_file: Path to results file
            job_cache: Current job cache dictionary
            
        Returns:
            Cached completion status or None if cache miss/file changed
        """
        completion_cache = job_cache.get("completion_status", {})
        
        if batch_id in completion_cache:
            cached_entry = completion_cache[batch_id]
            cached_mtime = cached_entry.get("results_file_mtime")
            cached_status = cached_entry.get("completed", False)
            
            # Check if results file still has the same modification time
            if os.path.exists(results_file):
                current_mtime = os.path.getmtime(results_file)
                if cached_mtime and abs(current_mtime - cached_mtime) < 1:  # Within 1 second tolerance
                    return cached_status
            elif not cached_status:
                # File doesn't exist and we cached it as incomplete - still valid
                return False
        
        return None
    
    def cache_completion_status(self, batch_id: str, results_file: str, completed: bool, 
                              job_cache: Dict[str, Any]) -> Dict[str, Any]:
        """
        Cache completion status with file metadata.
        
        Args:
            batch_id: Batch identifier
            results_file: Path to results file
            completed: Whether batch is completed
            job_cache: Job cache dictionary to update
            
        Returns:
            Updated job cache dictionary
        """
        completion_cache = job_cache.setdefault("completion_status", {})
        
        # Store completion status with file modification time
        cache_entry = {
            "completed": completed,
            "last_checked": None,  # Will be set by save_job_cache
        }
        
        if os.path.exists(results_file):
            cache_entry["results_file_mtime"] = os.path.getmtime(results_file)
            cache_entry["results_file_size"] = os.path.getsize(results_file)
        
        completion_cache[batch_id] = cache_entry
        return job_cache
    
    # ========== Cache Statistics ==========
    
    def get_cache_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about current cache usage.
        
        Returns:
            Dictionary with cache statistics
        """
        queue_cache_age = None
        if self._queue_status_cache_time is not None:
            queue_cache_age = time.time() - self._queue_status_cache_time
            
        return {
            "queue_cache": {
                "enabled": not self.no_cache,
                "ttl": self.queue_cache_ttl,
                "has_data": self._queue_status_cache is not None,
                "age_seconds": queue_cache_age,
                "is_valid": self.get_cached_queue_status() is not None
            },
            "batch_refs_cache": {
                "enabled": not self.no_cache,
                "entries": len(self._batch_refs_cache),
                "cached_files": list(self._batch_refs_cache.keys())
            },
            "runtime_caches_disabled": self.no_cache
        }

    def refresh_completion_cache(self, calcs_dir: str, completion_checker=None) -> Dict[str, Any]:
        """
        Force refresh of completion status cache for all batches.
        
        Args:
            calcs_dir: Calculations directory containing batch subdirectories
            completion_checker: Function that takes batch metadata and returns completion status
            
        Returns:
            Dictionary with refresh statistics
        """
        # Find all batch directories
        batch_dirs = [d for d in os.listdir(calcs_dir) 
                     if d.startswith("batch_") or "-batch_" in d]
        
        refresh_stats = {
            "total_batches": len(batch_dirs),
            "completed": 0,
            "incomplete": 0,
            "errors": 0,
            "cache_updated": 0
        }
        
        job_cache = self.load_job_cache(calcs_dir)
        completion_cache = job_cache.setdefault("completion_status", {})
        
        for batch_dir in batch_dirs:
            batch_path = os.path.join(calcs_dir, batch_dir)
            if not os.path.isdir(batch_path):
                continue
                
            batch_metadata = {
                "batch_id": batch_dir,
                "batch_dir": batch_path,
                "results_file": os.path.join(batch_path, f"{batch_dir}_results.json")
            }
            
            try:
                # Use provided completion checker or simple file existence check
                if completion_checker:
                    is_completed = completion_checker(batch_metadata)
                else:
                    is_completed = os.path.exists(batch_metadata["results_file"])
                
                if is_completed:
                    refresh_stats["completed"] += 1
                else:
                    refresh_stats["incomplete"] += 1
                
                # Update cache entry
                cache_entry = {
                    "completed": is_completed,
                    "last_checked": datetime.datetime.now().isoformat()
                }
                
                results_file = batch_metadata["results_file"]
                if os.path.exists(results_file):
                    cache_entry["file_mtime"] = os.path.getmtime(results_file)
                
                completion_cache[batch_dir] = cache_entry
                refresh_stats["cache_updated"] += 1
                
            except Exception as e:
                warnings.warn(f"Error checking completion for {batch_dir}: {e}")
                refresh_stats["errors"] += 1
        
        # Save updated cache
        self.save_job_cache(calcs_dir, job_cache)
        
        print(f"Completion cache refresh completed:")
        print(f"  Total batches: {refresh_stats['total_batches']}")
        print(f"  Completed: {refresh_stats['completed']}")
        print(f"  Incomplete: {refresh_stats['incomplete']}")
        print(f"  Cache entries updated: {refresh_stats['cache_updated']}")
        print(f"  Errors: {refresh_stats['errors']}")
        
        return refresh_stats

    def cleanup_job_cache(self, calcs_dir: str, queue_status: Dict[str, str], 
                         completion_checker=None, remove_completed: bool = True, 
                         remove_not_in_queue: bool = False) -> Dict[str, Any]:
        """
        Clean up job cache by removing stale or completed entries.
        
        Args:
            calcs_dir: Calculations directory containing job cache
            queue_status: Current queue status from SLURM manager
            completion_checker: Function to check batch completion
            remove_completed: Whether to remove entries for batches that have completed
            remove_not_in_queue: Whether to remove cached jobs not currently in queue
            
        Returns:
            Dictionary with cleanup statistics
        """
        job_cache = self.load_job_cache(calcs_dir)
        
        batch_to_job = job_cache.get("batch_to_job", {}).copy()
        job_to_batch = job_cache.get("job_to_batch", {}).copy()
        completion_status = job_cache.get("completion_status", {}).copy()
        
        cleanup_stats = {
            "removed_completed": 0,
            "removed_not_in_queue": 0,
            "removed_inconsistent": 0,
            "removed_completion_cache": 0,
            "total_before": len(batch_to_job),
            "total_after": 0,
            "completion_cache_before": len(completion_status),
            "completion_cache_after": 0
        }
        
        entries_to_remove = []
        completion_entries_to_remove = []
        
        # Check each cached entry
        for batch_id, job_id in batch_to_job.items():
            should_remove = False
            
            # Check if batch has completed
            if remove_completed and completion_checker:
                batch_path = os.path.join(calcs_dir, batch_id)
                if os.path.isdir(batch_path):
                    batch_metadata = {
                        "batch_id": batch_id,
                        "batch_dir": batch_path,
                        "results_file": os.path.join(batch_path, f"{batch_id}_results.json")
                    }
                    if completion_checker(batch_metadata):
                        should_remove = True
                        cleanup_stats["removed_completed"] += 1
            
            # Check if job is not in current queue
            if remove_not_in_queue and not should_remove:
                if batch_id not in queue_status:
                    should_remove = True
                    cleanup_stats["removed_not_in_queue"] += 1
            
            # Check for inconsistent bidirectional mapping
            if job_to_batch.get(job_id) != batch_id:
                should_remove = True
                cleanup_stats["removed_inconsistent"] += 1
            
            if should_remove:
                entries_to_remove.append((batch_id, job_id))
        
        # Check completion cache for stale entries
        for batch_id in completion_status.keys():
            batch_path = os.path.join(calcs_dir, batch_id)
            
            # Remove completion cache entry if batch directory no longer exists
            if not os.path.isdir(batch_path):
                completion_entries_to_remove.append(batch_id)
                cleanup_stats["removed_completion_cache"] += 1
            # Remove if corresponding job entry was removed
            elif batch_id in [bid for bid, _ in entries_to_remove]:
                completion_entries_to_remove.append(batch_id)
        
        # Remove identified entries
        for batch_id, job_id in entries_to_remove:
            batch_to_job.pop(batch_id, None)
            job_to_batch.pop(job_id, None)
        
        for batch_id in completion_entries_to_remove:
            completion_status.pop(batch_id, None)
        
        # Update job cache
        job_cache["batch_to_job"] = batch_to_job
        job_cache["job_to_batch"] = job_to_batch
        job_cache["completion_status"] = completion_status
        
        cleanup_stats["total_after"] = len(batch_to_job)
        cleanup_stats["completion_cache_after"] = len(completion_status)
        
        # Save updated cache
        self.save_job_cache(calcs_dir, job_cache)
        
        print(f"Job cache cleanup completed:")
        print(f"  Job entries before: {cleanup_stats['total_before']}")
        print(f"  Job entries after: {cleanup_stats['total_after']}")
        print(f"  Completion cache before: {cleanup_stats['completion_cache_before']}")
        print(f"  Completion cache after: {cleanup_stats['completion_cache_after']}")
        print(f"  Removed completed: {cleanup_stats['removed_completed']}")
        print(f"  Removed not in queue: {cleanup_stats['removed_not_in_queue']}")
        print(f"  Removed inconsistent: {cleanup_stats['removed_inconsistent']}")
        print(f"  Removed completion cache: {cleanup_stats['removed_completion_cache']}")
        
        return cleanup_stats

    def get_job_cache_status(self, calcs_dir: str, queue_status: Dict[str, str]) -> Dict[str, Any]:
        """
        Get current job cache status for debugging and monitoring.
        
        Args:
            calcs_dir: Calculations directory containing job cache
            queue_status: Current queue status from SLURM manager
            
        Returns:
            Dictionary with job cache status and statistics
        """
        job_cache = self.load_job_cache(calcs_dir)
        
        # Analyze cache vs queue consistency
        batch_to_job = job_cache.get("batch_to_job", {})
        job_to_batch = job_cache.get("job_to_batch", {})
        completion_status = job_cache.get("completion_status", {})
        
        cache_stats = {
            "total_cached_jobs": len(batch_to_job),
            "cached_jobs_in_queue": 0,
            "cached_jobs_not_in_queue": 0,
            "queue_jobs_not_cached": 0,
            "inconsistent_mappings": [],
            "submission_history_count": len(job_cache.get("submission_history", [])),
            "completion_cache_entries": len(completion_status),
            "completed_batches_cached": 0,
            "incomplete_batches_cached": 0,
            "last_updated": job_cache.get("last_updated", "Never")
        }
        
        # Check cached jobs against current queue
        for batch_id, job_id in batch_to_job.items():
            if batch_id in queue_status:
                cache_stats["cached_jobs_in_queue"] += 1
            else:
                cache_stats["cached_jobs_not_in_queue"] += 1
        
        # Check for queue jobs not in cache
        for job_name in queue_status.keys():
            if (job_name.startswith("batch_") or "-batch_" in job_name) and job_name not in batch_to_job:
                cache_stats["queue_jobs_not_cached"] += 1
        
        # Check for inconsistent bidirectional mapping
        for batch_id, job_id in batch_to_job.items():
            if job_to_batch.get(job_id) != batch_id:
                cache_stats["inconsistent_mappings"].append(f"{batch_id} -> {job_id}")
        
        # Analyze completion cache
        for batch_id, comp_info in completion_status.items():
            if comp_info.get("completed", False):
                cache_stats["completed_batches_cached"] += 1
            else:
                cache_stats["incomplete_batches_cached"] += 1
        
        return {
            "job_cache": job_cache,
            "cache_stats": cache_stats,
            "current_queue_status": queue_status
        }
