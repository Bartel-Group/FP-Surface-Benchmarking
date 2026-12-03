#!/usr/bin/env python3
"""
Prediction Workflow - Unified MLIP Prediction Pipeline

This script provides a streamlined, config-based approach to running
ML interatomic potentials on structure databases with memory efficiency
and HPC integration.
"""

import os
import sys
import argparse
import shutil
import psutil
import warnings
from typing import Dict, Any, List, Tuple, Optional
from pathlib import Path

# Suppress specific warnings
warnings.filterwarnings("ignore", message="Environment variable TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD detected")
warnings.filterwarnings("ignore", message="cuequivariance or cuequivariance_torch is not available")

from tqdm import tqdm

# Import workflow modules
from config.mlip_config_loader import MLIPConfigLoader
from utils.slurm_manager import SlurmManager
from utils.structure_file_utils import StructureFileUtils
from utils.script_generator import ScriptGenerator
from utils.batch_manager import BatchManager
from utils.prebatch_manager import PrebatchManager
from utils.directory_manager import DirectoryManager
from utils.cache_manager import CacheManager

try:
    import ujson
    USE_UJSON = True
except ImportError:
    import json
    USE_UJSON = False


class PredictionWorkflow:
    """
    Unified workflow for ML potential predictions on structure databases.

    This class handles the complete workflow from structure indexing to
    result collection with memory-efficient processing and HPC integration.
    """

    def __init__(self, config_loader: MLIPConfigLoader = MLIPConfigLoader(), cache_manager: CacheManager = None, no_cache: bool = False):
        """
        Initialize the workflow with configuration loader.

        Args:
            config_loader: MLIPConfigLoader instance
            cache_manager: Optional CacheManager instance for caching operations
            no_cache: Disable caching if True
        """
        self.config_loader = config_loader
        self.no_cache = no_cache
        
        # Initialize cache manager with no_cache setting
        if cache_manager is None:
            self.cache_manager = CacheManager(no_cache=no_cache)
        else:
            self.cache_manager = cache_manager
        
        # Initialize utility classes for separation of concerns
        self.slurm_manager = SlurmManager()
        self.structure_utils = StructureFileUtils()
        self.script_generator = ScriptGenerator()
        self.batch_manager = BatchManager(cache_manager=self.cache_manager, no_cache=no_cache)
        self.directory_manager = DirectoryManager()
        
        self.calcs_dir = None
        self.data_dir = None
        self.structure_file = None
        self.architecture = None
        
        if USE_UJSON:
            print("Using ujson for JSON operations")
        else:
            print("Using built-in json for JSON operations")

    def setup_project_directories(self, workflow_source_dir: str = None, parent_reference_dir: str = None) -> dict:
        """
        Set up project directories with flexible source and reference directory structure.

        This method delegates to the DirectoryManager utility class for
        directory structure management and project setup.

        Args:
            workflow_source_dir: Directory containing workflow source code (defaults to cwd)
            parent_reference_dir: Project reference directory containing launch scripts
                                (defaults to workflow_source_dir if not specified)

        Returns:
            Dictionary with 'workflow_source_dir', 'parent_reference_dir', 'data_dir', 'calcs_dir', 'scratch_path'
        """
        return self.directory_manager.setup_project_directories(workflow_source_dir, parent_reference_dir)

    def _get_memory_usage(self) -> float:
        """Get current memory usage in MB."""
        try:
            if psutil is None:
                return 0.0
            process = psutil.Process(os.getpid())
            return process.memory_info().rss / 1024 / 1024
        except (ImportError, AttributeError):
            return 0.0

    def _generate_model_identifier(self, architecture: str, configs: Dict[str, Any]) -> str:
        """
        Generate a model-specific identifier based on architecture and configuration.
        
        This method delegates to the MLIPConfigLoader for proper separation of concerns.
        
        Args:
            architecture: ML architecture name (e.g., 'chgnet', 'mace', 'fairchem')
            configs: Configuration dictionary containing model-specific settings
            
        Returns:
            Model identifier string (e.g., 'chgnet-030', 'mace-omat', 'fairchem-oc22')
        """
        return self.config_loader.generate_model_identifier(architecture, configs)

    def detect_structure_format(self, structure_file: str, verbose: bool = False) -> str:
        """
        Detect structure format (bulk vs slab) from a structure file.
        
        This method delegates to the StructureFileUtils class for
        efficient structure format detection. For detailed analysis
        information, use the StructureFileUtils class directly with
        return_details=True.
        
        Args:
            structure_file: Path to structure file (JSON format expected)
            verbose: Whether to print detection details

        Returns:
            Format type: 'bulk' or 'slab'
        """
        return self.structure_utils.detect_structure_format(structure_file, verbose)

    def create_structure_index(
        self, structure_file: str
    ) -> Dict[str, Any]:
        """
        Create lightweight index of structures for memory-efficient processing.

        This method delegates to the StructureFileUtils class for
        structure indexing and format detection.

        Args:
            structure_file: Path to structure JSON file containing pymatgen structures
                          in either bulk format [composition][mpid] or 
                          slab format [composition][mpid][miller][termination][step]

        Returns:
            Structure index dictionary containing:
            - source_file: Path to original structure file
            - format: Detected format ('bulk' or 'slab')
            - structure_paths: Dict mapping structure keys to navigation paths
            - metadata: Summary statistics (total_structures, compositions)
        """
        return self.structure_utils.create_structure_index(structure_file)

    def _get_or_create_batches(
        self, structure_file: str, batch_size: int, output_dir: str,
        architecture: str, configs: Dict[str, Any],
        use_prebatched: bool = False, force_prebatch_recreate: bool = False,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """
        Get or create batches with automatic prebatch detection and reuse.

        This method integrates prebatching: if a matching prebatch exists
        (same source file + batch size), it will be reused. Otherwise, batches
        are created and registered as a new prebatch.

        Args:
            structure_file: Path to structure JSON file
            batch_size: Number of structures per batch
            output_dir: Output directory for batch subdirectories (typically calcs_dir)
            architecture: ML architecture name
            configs: Configuration dictionary

        Returns:
            Tuple of (structure_index, batches) where:
            - structure_index: Lightweight index dict with structure paths
            - batches: List of batch metadata dicts with full paths
        """
        try:
            prebatch_mgr = PrebatchManager(verbose=False)

            if use_prebatched and not force_prebatch_recreate:
                matching_prebatch = prebatch_mgr.find_matching_prebatch(structure_file, batch_size)
            else:
                matching_prebatch = None

            if matching_prebatch:
                print(f"\n✓ Found matching prebatch: {matching_prebatch}")

                prebatch_dir = prebatch_mgr.get_prebatch_path(matching_prebatch)

                is_valid, missing_files = prebatch_mgr.validate_prebatch_integrity(matching_prebatch)

                if not is_valid:
                    print(f"⚠ Prebatch validation failed: {missing_files}")
                    print("  Falling back to creating new batches...")
                else:
                    print(f"✓ Prebatch validated successfully ({matching_prebatch})")
                    print(f"  Using {prebatch_dir}")

                    batch_meta_file = prebatch_dir / "batch_metadata.json"
                    with open(batch_meta_file, "r") as f:
                        if USE_UJSON:
                            batch_meta = ujson.load(f)
                        else:
                            batch_meta = json.load(f)

                    print(f"\n  Linking prebatched files to {output_dir}...")
                    os.makedirs(output_dir, exist_ok=True)

                    prebatch_batch_dirs = sorted([
                        d for d in os.listdir(prebatch_dir)
                        if (prebatch_dir / d).is_dir() and "batch_" in d
                    ])

                    batches = []
                    for batch_id in prebatch_batch_dirs:
                        src_dir = prebatch_dir / batch_id
                        nested_batch_file = src_dir / f"{batch_id}.json"
                        flat_batch_file = prebatch_dir / f"{batch_id}.json"

                        if nested_batch_file.exists():
                            src = nested_batch_file
                        elif flat_batch_file.exists():
                            src = flat_batch_file
                        else:
                            print(f"  Warning: expected batch file missing for {batch_id}")
                            continue

                        batch_dir = Path(output_dir) / batch_id
                        batch_dir.mkdir(parents=True, exist_ok=True)
                        dst = batch_dir / f"{batch_id}.json"

                        try:
                            if dst.exists() or dst.is_symlink():
                                dst.unlink()
                            os.symlink(src, dst)
                        except (OSError, NotImplementedError):
                            shutil.copy2(src, dst)

                        batches.append({
                            "batch_id": batch_id,
                            "batch_dir": str(batch_dir),
                            "batch_file": str(dst),
                            "structure_count": batch_meta.get("batch_size", 0),
                            "results_file": str(batch_dir / f"{batch_id}_results.json"),
                        })

                    structure_index = {
                        "source_file": str(batch_meta.get("source_file", structure_file)),
                        "format": batch_meta.get("format", "slab"),
                        "structure_paths": {},
                        "metadata": {
                            "total_structures": batch_meta.get("total_structures", 0),
                            "compositions": 0,
                            "prebatched": True,
                            "prebatch_dir": str(prebatch_dir),
                        },
                    }

                    print(f"  ✓ Linked {len(batches)} batches from prebatch")
                    print(f"  ✓ Ready to run - saved ~2-3 min vs creating new batches!\n")

                    return structure_index, batches

        except Exception as e:
            print(f"⚠ Prebatch check failed ({e}), creating new batches instead...")

        if use_prebatched and force_prebatch_recreate:
            print("\nForcing prebatch recreation for this source and batch size...")

        print("\nCreating new batches and registering as prebatch...")

        prebatch_dir = None
        try:
            structure_file_name = Path(structure_file).stem
            if structure_file_name.startswith("4_"):
                data_type = structure_file_name[2:]
            else:
                data_type = structure_file_name

            prebatch_dir_name = f"{data_type}_batch-{batch_size}"

            prebatch_root = Path(__file__).parent.parent / "FP-evaluations" / "prebatched-data"
            prebatch_dir = prebatch_root / prebatch_dir_name

            print(f"  Will register as prebatch: {prebatch_dir_name}")
        except Exception as e:
            print(f"  Warning: Could not determine prebatch name: {e}")
            prebatch_dir = None

        if prebatch_dir and force_prebatch_recreate and prebatch_dir.exists():
            print(f"  Removing existing prebatch directory: {prebatch_dir}")
            shutil.rmtree(prebatch_dir)

        # When prebatching is enabled, create batches in the prebatch directory first
        # Then link them to the calcs directory for immediate use
        if prebatch_dir:
            print(f"\n  Creating batches in prebatch directory: {prebatch_dir}")
            os.makedirs(prebatch_dir, exist_ok=True)
            
            # Create batches in prebatch_dir using prebatch_dir_name as model_id for model-agnostic naming
            # This ensures the batches can be reused across any model (matches 5-prebatch_creator.py behavior)
            structure_index, batches = self.structure_utils.create_index_and_batches(
                structure_file, batch_size, str(prebatch_dir), prebatch_dir_name,
                prebatch_dir=str(prebatch_dir)
            )
            
            # Now link/copy batches from prebatch_dir to output_dir (calcs directory)
            print(f"\n  Linking prebatches to workflow calcs directory: {output_dir}")
            os.makedirs(output_dir, exist_ok=True)
            
            linked_batches = []
            for batch in batches:
                src_batch_dir = Path(batch["batch_dir"])
                batch_id = batch["batch_id"]
                dst_batch_dir = Path(output_dir) / batch_id
                
                # Create destination batch directory
                dst_batch_dir.mkdir(parents=True, exist_ok=True)
                
                # Link/copy the batch JSON file
                src_batch_file = src_batch_dir / f"{batch_id}.json"
                dst_batch_file = dst_batch_dir / f"{batch_id}.json"
                
                try:
                    if dst_batch_file.exists() or dst_batch_file.is_symlink():
                        dst_batch_file.unlink()
                    os.symlink(src_batch_file, dst_batch_file)
                except (OSError, NotImplementedError):
                    shutil.copy2(src_batch_file, dst_batch_file)
                
                # Update batch metadata to point to the new location
                linked_batches.append({
                    "batch_id": batch_id,
                    "batch_dir": str(dst_batch_dir),
                    "batch_file": str(dst_batch_file),
                    "structure_count": batch["structure_count"],
                    "results_file": str(dst_batch_dir / f"{batch_id}_results.json"),
                })
            
            print(f"  ✓ Linked {len(linked_batches)} batches from prebatch directory")
            return structure_index, linked_batches
        else:
            # No prebatching; create batches directly in output_dir
            return self.create_index_and_batches(
                structure_file, batch_size, output_dir, architecture, configs,
                prebatch_dir=None
            )

    def create_index_and_batches(
        self, structure_file: str, batch_size: int, output_dir: str,
        architecture: str, configs: Dict[str, Any], prebatch_dir: Optional[str] = None
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """
        Create structure index AND batches in a single pass for memory efficiency.
        
        This combined method loads the large JSON file only ONCE, reducing peak
        memory usage by ~50% compared to calling create_structure_index and
        create_batches separately.
        
        Args:
            structure_file: Path to structure JSON file
            batch_size: Number of structures per batch
            output_dir: Output directory for batch subdirectories
            architecture: ML architecture name
            configs: Configuration dictionary
            prebatch_dir: Optional path to register batches as reusable prebatch
            
        Returns:
            Tuple of (structure_index, batches) where:
            - structure_index: Lightweight index dict with structure paths
            - batches: List of batch metadata dicts
        """
        # Generate model identifier using MLIPConfigLoader
        model_id = self._generate_model_identifier(architecture, configs)
        
        return self.structure_utils.create_index_and_batches(
            structure_file, batch_size, output_dir, model_id, prebatch_dir=prebatch_dir
        )

    def _build_existing_batches_structure_index(
        self, structure_file: str, calcs_dir: str, existing_batch_dirs: List[str]
    ) -> Dict[str, Any]:
        """
        Build a lightweight structure index from an existing batch file.

        This avoids re-reading the full structure JSON just to recover summary
        metadata when the batch directories already exist on disk.
        """
        if not existing_batch_dirs:
            return self.create_structure_index(structure_file)

        first_batch_dir = sorted(existing_batch_dirs)[0]
        batch_file = os.path.join(calcs_dir, first_batch_dir, f"{first_batch_dir}.json")

        if not os.path.exists(batch_file):
            return self.create_structure_index(structure_file)

        with open(batch_file, "r", encoding="utf-8") as f:
            if USE_UJSON:
                batch_data = ujson.load(f)
            else:
                batch_data = json.load(f)

        batch_metadata = batch_data.get("metadata", {})
        return {
            "source_file": batch_metadata.get("source_file", structure_file),
            "format": batch_data.get("format", self.structure_utils.detect_structure_format(structure_file)),
            "structure_paths": {},
            "metadata": {
                "total_structures": batch_metadata.get("total_structures", len(batch_data.get("structures", {}))),
                "compositions": 0,
            },
        }

    def create_batches(
        self, structure_index: Dict[str, Any], batch_size: int, output_dir: str,
        architecture: str, configs: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Create batches for efficient parallel processing with direct structure access.

        This method delegates to the StructureFileUtils class and uses
        MLIPConfigLoader for model identifier generation.

        Args:
            structure_index: Structure index dictionary from create_structure_index()
            batch_size: Number of structures per batch for parallel processing
            output_dir: Output directory where batch subdirectories will be created
            architecture: ML architecture name
            configs: Configuration dictionary

        Returns:
            List of batch metadata dictionaries
        """
        # Generate model identifier using MLIPConfigLoader
        model_id = self._generate_model_identifier(architecture, configs)
        
        return self.structure_utils.create_batches(
            structure_index, batch_size, output_dir, model_id
        )

    def create_prediction_script(
        self, batch_metadata: Dict[str, Any], configs: Dict[str, Any]
    ) -> str:
        """
        Create prediction script for a batch using the ScriptGenerator utility.

        This method delegates to the ScriptGenerator class to create
        prediction scripts from templates with proper placeholder replacement.

        Args:
            batch_metadata: Batch metadata dictionary containing batch_id and batch_dir
            configs: Complete configuration dictionary with all workflow settings

        Returns:
            Path to created prediction script
        """
        # Extract required parameters from batch metadata and configs
        batch_id = batch_metadata['batch_id']
        batch_dir = batch_metadata['batch_dir']
        
        # Build script path - use standard name referenced in SLURM template
        script_path = os.path.join(batch_dir, "prediction_script.py")
        
        # Get architecture from configs
        architecture = configs.get('model', 'chgnet')
        
        # Build structure batch file path
        structure_batch_file = os.path.join(batch_dir, f"{batch_id}_refs.json")
        
        # Build output file path
        output_file = os.path.join(batch_dir, f"predictions_{batch_id}.json")
        
        # Call the script generator with the correct parameters
        self.script_generator.create_prediction_script(
            script_path=script_path,
            architecture=architecture,
            configs=configs,
            structure_batch_file=structure_batch_file,
            output_file=output_file
        )
        
        return script_path

    def create_slurm_script(
        self, batch_metadata: Dict[str, Any], configs: Dict[str, Any]
    ) -> str:
        """
        Create SLURM submission script for a batch using the ScriptGenerator utility.

        This method delegates to the ScriptGenerator class to create
        SLURM scripts from templates with proper resource allocation
        and placeholder replacement.

        Args:
            batch_metadata: Batch metadata dictionary containing batch_id and batch_dir
            configs: Complete configuration dictionary with SLURM settings

        Returns:
            Path to created SLURM script
        """
        # Extract required parameters from batch metadata and configs
        batch_id = batch_metadata['batch_id']
        batch_dir = batch_metadata['batch_dir']
        
        # Build SLURM script path - use standard name
        script_path = os.path.join(batch_dir, "slurm_job.sh")
        
        # Add model and workflow type to job name to avoid cross-model conflicts
        model_id = self._generate_model_identifier(self.architecture, configs)
        job_name = f"{model_id}-{batch_id}-prediction"
        
        # Build prediction script path (this should match the one created by create_prediction_script)
        prediction_script_path = os.path.join(batch_dir, "prediction_script.py")
        
        # Get SLURM configs from the main configs
        slurm_configs = configs.get('slurm_configs', {})
        
        # Set working directory to batch directory
        working_dir = batch_dir
        
        # Call the script generator with the correct parameters
        self.script_generator.create_slurm_script(
            script_path=script_path,
            job_name=job_name,
            python_script_path=prediction_script_path,
            slurm_configs=slurm_configs,
            working_dir=working_dir
        )
        
        return script_path

    def refresh_completion_cache(self, calcs_dir: str) -> Dict[str, Any]:
        """
        Force refresh of completion status cache for all batches.
        
        This method delegates to the CacheManager for centralized cache management.
        
        Args:
            calcs_dir: Calculations directory containing batch subdirectories
            
        Returns:
            Dictionary with refresh statistics
        """
        # Create a completion checker specific to this workflow
        def completion_checker(batch_metadata):
            return self.batch_manager.perform_batch_completion_check(batch_metadata)
        
        # Delegate to CacheManager for cache management
        return self.cache_manager.refresh_completion_cache(calcs_dir, completion_checker)

    def cleanup_job_cache(self, calcs_dir: str, remove_completed: bool = True, remove_not_in_queue: bool = False) -> Dict[str, Any]:
        """
        Clean up job cache by removing stale or completed entries.
        
        This method delegates to the CacheManager for centralized cache management.
        
        Args:
            calcs_dir: Calculations directory containing job cache
            remove_completed: Whether to remove entries for batches that have completed
            remove_not_in_queue: Whether to remove cached jobs not currently in queue
            
        Returns:
            Dictionary with cleanup statistics
        """
        # Get current queue status
        queue_status = self.check_slurm_queue()
        
        # Create a completion checker specific to this workflow
        def completion_checker(batch_metadata):
            return self.batch_manager.perform_batch_completion_check(batch_metadata)
        
        # Delegate to CacheManager for cache cleanup
        return self.cache_manager.cleanup_job_cache(
            calcs_dir=calcs_dir,
            queue_status=queue_status,
            completion_checker=completion_checker,
            remove_completed=remove_completed,
            remove_not_in_queue=remove_not_in_queue
        )

    def get_job_cache_status(self, calcs_dir: str) -> Dict[str, Any]:
        """
        Get current job cache status for debugging and monitoring.
        
        This method delegates to the CacheManager for centralized cache management.
        
        Args:
            calcs_dir: Calculations directory containing job cache
            
        Returns:
            Dictionary with job cache status and statistics
        """
        # Get current queue status
        queue_status = self.check_slurm_queue()
        
        # Delegate to CacheManager for cache status
        return self.cache_manager.get_job_cache_status(calcs_dir, queue_status)
     
    def check_slurm_queue(self, job_name_pattern: str = None, use_cache: bool = True) -> Dict[str, str]:
        """
        Check SLURM queue for jobs matching a pattern with optional caching.
        
        This method delegates to the SlurmManager class for efficient
        queue status checking with optional pattern filtering. Uses caching
        to avoid repeated SLURM queries within a short time window.
        
        Args:
            job_name_pattern: Optional pattern to match job names. If None,
                            returns all jobs for the current user including
                            batch-related jobs for backward compatibility.
            use_cache: Whether to use cached queue status (default True)
            
        Returns:
            Dictionary mapping job names to their status (PENDING, RUNNING, 
            COMPLETED, FAILED, etc.)
        """
        import time
        
        current_time = time.time()
        
        # Check if we can use cached queue status
        if use_cache:
            cached_result = self.cache_manager.get_cached_queue_status()
            if cached_result is not None:
                return cached_result
        
        # Fetch fresh queue status
        queue_status = self.slurm_manager.check_queue(job_name_pattern)
        
        # Update cache
        if use_cache:
            self.cache_manager.cache_queue_status(queue_status)
            
        return queue_status

    def check_status(self, batches: List[Dict[str, Any]], use_cache: bool = True) -> Dict[str, Any]:
        """
        Check completion status for a list of batches.
        
        Args:
            batches: List of batch metadata dictionaries
            use_cache: Whether to use cached completion status (default True)
            
        Returns:
            Dictionary with 'completed', 'incomplete', and 'total' keys
        """
        completed = []
        incomplete = []
        
        for batch in batches:
            if self.batch_manager.check_batch_completion(batch, use_cache=use_cache):
                completed.append(batch["batch_id"])
            else:
                incomplete.append(batch["batch_id"])
        
        return {
            "completed": completed,
            "incomplete": incomplete,
            "total": len(batches)
        }

    def _check_batch_completion(self, batch: Dict[str, Any], use_cache: bool = True) -> bool:
        """
        Check if a batch has completed successfully with optional caching.
        
        This method delegates to the BatchManager utility class for
        batch completion checking and caching.
        
        Args:
            batch: Batch metadata dictionary containing batch_dir and results_file
            use_cache: Whether to use cached completion status (default True)
            
        Returns:
            True if batch has completed successfully with correct number of results,
            False otherwise
        """
        return self.batch_manager.check_batch_completion(batch, use_cache)
    
    def clear_runtime_caches(self):
        """
        Clear all runtime caches to free memory and ensure fresh data.
        
        This method clears all caches including persistent and runtime caches.
        """
        # Clear all caches via the centralized CacheManager
        self.cache_manager.clear_cache()
        
        print("All caches cleared via CacheManager")

    def _batch_file_existence_check(self, file_paths: List[str]) -> Dict[str, bool]:
        """
        Efficiently check existence of multiple files in batch.
        
        This method delegates to the BatchManager utility class for
        efficient file existence checking.
        
        Args:
            file_paths: List of file paths to check
            
        Returns:
            Dictionary mapping file paths to existence status
        """
        return self.batch_manager.batch_file_existence_check(file_paths)

    def _load_batch_refs_cached(self, batch_ref_file: str) -> Dict[str, Any]:
        """
        Load batch reference file with caching to avoid repeated file I/O.
        
        This method delegates to the BatchManager utility class for
        cached file loading.
        
        Args:
            batch_ref_file: Path to batch reference file
            
        Returns:
            Batch reference dictionary or None if file doesn't exist/is invalid
        """
        return self.batch_manager.load_batch_refs_cached(batch_ref_file)

    def _perform_batch_completion_check(self, batch: Dict[str, Any]) -> bool:
        """
        Perform the actual batch completion check without caching.
        
        This method delegates to the BatchManager utility class for
        core completion checking logic.
        
        Args:
            batch: Batch metadata dictionary containing batch_dir and results_file
            
        Returns:
            True if batch has completed successfully, False otherwise
        """
        return self.batch_manager.perform_batch_completion_check(batch)

    def _load_job_cache(self, calcs_dir: str) -> Dict[str, Any]:
        """
        Load cached job information from metadata file.
        
        This method delegates to the CacheManager for centralized cache management.
        
        Args:
            calcs_dir: Calculations directory containing metadata
            
        Returns:
            Dictionary with job cache information
        """
        return self.cache_manager.load_job_cache(calcs_dir)
    
    def _save_job_cache(self, calcs_dir: str, job_cache: Dict[str, Any]):
        """
        Save job cache information to metadata file.
        
        This method delegates to the CacheManager for centralized cache management.
        
        Args:
            calcs_dir: Calculations directory to save cache
            job_cache: Job cache dictionary to save
        """
        self.cache_manager.save_job_cache(calcs_dir, job_cache)

    def submit_jobs(
        self, batches: List[Dict[str, Any]], submit: bool = True
    ) -> List[str]:
        """
        Submit SLURM jobs for all batches with intelligent duplicate detection and job caching.

        This method delegates to the SlurmManager for generalized batch job submission
        while providing workflow-specific completion checking logic.

        Args:
            batches: List of batch metadata dictionaries, each containing
                    batch_id, batch_dir, and results_file information
            submit: Whether to actually submit jobs (False for preview mode)

        Returns:
            List of job IDs from successful submissions (or preview IDs if submit=False)
        """
        # Create a completion checker specific to this workflow
        def completion_checker(batch):
            return self.batch_manager.check_batch_completion(batch, use_cache=True)
        
        # Delegate to SlurmManager for generalized batch job submission
        return self.slurm_manager.submit_batch_jobs(
            batches=batches,
            batch_completion_checker=completion_checker,
            cache_manager=self.cache_manager,
            submit=submit
        )

    def check_workflow_status(self, batches: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Check the status of all batches in the workflow comprehensively.
        
        This method provides a complete overview of workflow progress by
        checking batch completion, SLURM queue status, job cache information,
        and categorizing batches into appropriate status groups.
        
        Args:
            batches: List of batch metadata dictionaries containing batch_id,
                    batch_dir, and results_file information
            
        Returns:
            Dictionary with comprehensive workflow status summary containing:
            - total_batches: Total number of batches
            - completed: List of completed batch IDs
            - running: List of currently running batch IDs
            - pending: List of pending batch IDs
            - failed: List of failed batch IDs
            - not_submitted: List of unsubmitted batch IDs
            - unknown: List of batches with unknown status
            - job_cache_info: Information about cached job submissions
        """
        
        # Get current queue status
        queue_status = self.check_slurm_queue()
        
        # Get job cache information if available
        calcs_dir = os.path.dirname(batches[0]["batch_dir"]) if batches else None
        job_cache_status = None
        if calcs_dir:
            try:
                job_cache_status = self.get_job_cache_status(calcs_dir)
            except Exception as e:
                warnings.warn(f"Could not get job cache status: {e}")
        
        status_summary = {
            "total_batches": len(batches),
            "completed": [],
            "running": [],
            "pending": [],
            "failed": [],
            "not_submitted": [],
            "unknown": [],
            "job_cache_info": job_cache_status
        }
        
        for batch in batches:
            batch_id = batch["batch_id"]
            
            # Check if completed
            if self._check_batch_completion(batch):
                status_summary["completed"].append(batch_id)
            # Check if in queue
            elif batch_id in queue_status:
                status = queue_status[batch_id]
                if status == "RUNNING":
                    status_summary["running"].append(batch_id)
                elif status == "PENDING":
                    status_summary["pending"].append(batch_id)
                else:
                    status_summary["unknown"].append((batch_id, status))
            else:
                # Check if SLURM script exists (job was prepared but not submitted)
                slurm_script = os.path.join(batch["batch_dir"], "slurm_job.sh")
                if os.path.exists(slurm_script):
                    # Could be failed or not submitted
                    # Check for SLURM output files to determine if it ran
                    out_file = os.path.join(batch["batch_dir"], f"{batch_id}.out")
                    err_file = os.path.join(batch["batch_dir"], f"{batch_id}.err")
                    
                    if os.path.exists(out_file) or os.path.exists(err_file):
                        # Job ran but didn't complete successfully
                        status_summary["failed"].append(batch_id)
                    else:
                        # Job was prepared but never submitted
                        status_summary["not_submitted"].append(batch_id)
                else:
                    status_summary["not_submitted"].append(batch_id)
        
        # Print summary
        print(f"\nWorkflow Status Summary:")
        print(f"  Total batches: {status_summary['total_batches']}")
        print(f"  Completed: {len(status_summary['completed'])}")
        print(f"  Running: {len(status_summary['running'])}")
        print(f"  Pending: {len(status_summary['pending'])}")
        print(f"  Failed: {len(status_summary['failed'])}")
        print(f"  Not submitted: {len(status_summary['not_submitted'])}")
        print(f"  Unknown status: {len(status_summary['unknown'])}")
        
        # Print job cache summary if available
        if job_cache_status and job_cache_status.get("cache_stats"):
            cache_stats = job_cache_status["cache_stats"]
            print(f"\nJob Cache Summary:")
            print(f"  Total cached jobs: {cache_stats['total_cached_jobs']}")
            print(f"  Cached jobs in queue: {cache_stats['cached_jobs_in_queue']}")
            print(f"  Cached jobs not in queue: {cache_stats['cached_jobs_not_in_queue']}")
            print(f"  Queue jobs not cached: {cache_stats['queue_jobs_not_cached']}")
            print(f"  Completion cache entries: {cache_stats['completion_cache_entries']}")
            print(f"  Last updated: {cache_stats['last_updated']}")
            
            if cache_stats['inconsistent_mappings']:
                print(f"  Inconsistent mappings: {len(cache_stats['inconsistent_mappings'])}")
        
        if status_summary["failed"]:
            print(f"\nFailed batches: {', '.join(status_summary['failed'][:5])}")
            if len(status_summary["failed"]) > 5:
                print(f"  ... and {len(status_summary['failed']) - 5} more")
                
        if status_summary["unknown"]:
            print(f"\nUnknown status batches:")
            for batch_id, status in status_summary["unknown"][:5]:
                print(f"  {batch_id}: {status}")
            if len(status_summary["unknown"]) > 5:
                print(f"  ... and {len(status_summary['unknown']) - 5} more")
        
        # Calculate completion percentage
        completion_pct = (len(status_summary["completed"]) / status_summary["total_batches"]) * 100
        print(f"\nCompletion: {completion_pct:.1f}%")
        
        return status_summary

    def compare_configs(self, old_configs: Dict[str, Any], new_configs: Dict[str, Any]) -> Dict[str, bool]:
        """
        Compare old and new configurations to detect changes requiring regeneration.
        
        This method categorizes configuration changes by type to determine
        what workflow components need to be regenerated or updated.
        
        Args:
            old_configs: Previously saved configuration dictionary
            new_configs: Current configuration dictionary
            
        Returns:
            Dictionary indicating what types of changes occurred:
            - slurm_configs_changed: SLURM resource allocation changes
            - torch_configs_changed: PyTorch/CUDA environment changes
            - launch_configs_changed: Batch size or workflow launch changes
            - memory_configs_changed: Memory management setting changes
            - model_configs_changed: ML model configuration changes
        """
        changes = {
            "slurm_configs_changed": False,
            "torch_configs_changed": False,
            "launch_configs_changed": False,
            "memory_configs_changed": False,
            "model_configs_changed": False,
        }
        
        non_model_keys = ["slurm_configs", "torch_configs", "launch_configs", "memory_configs"]
        for key in non_model_keys:
            if old_configs.get(key, {}) != new_configs.get(key, {}):
                changes[f"{key}_changed"] = True
                print(f"{key.replace('_', ' ').title()} changed")
                break
        
        # Check model config changes (relaxer_configs, predict_structure_configs)
        model_config_keys = ["relaxer_configs", "predict_structure_configs", "relaxation_configs"]
        for key in model_config_keys:
            if old_configs.get(key, {}) != new_configs.get(key, {}):
                changes["model_configs_changed"] = True
                print(f"{key.replace('_', ' ').title()} changed")
                break
        
        return changes

    def needs_rebatching(self, calcs_dir: str, new_configs: Dict[str, Any], structure_index: Dict[str, Any]) -> bool:
        """
        Check if rebatching is needed due to configuration or structure changes.
        
        This method determines whether existing batches are still valid or if
        new batches need to be created due to changes in batch size or the
        underlying structure dataset.
        
        Args:
            calcs_dir: Calculations directory containing workflow metadata
            new_configs: New configuration dictionary with launch settings
            structure_index: Current structure index with metadata
            
        Returns:
            True if rebatching is needed (batch size changed or structure count changed),
            False if existing batches can be reused
        """
        metadata_file = os.path.join(calcs_dir, "prediction_workflow_metadata.json")
        if not os.path.exists(metadata_file):
            return True
        
        try:
            with open(metadata_file, "r", encoding="utf-8") as f:
                if USE_UJSON:
                    old_metadata = ujson.load(f)
                else:
                    old_metadata = json.load(f)
            
            old_batch_size = old_metadata.get("batch_size", 500)
            new_batch_size = new_configs.get("launch_configs", {}).get("batch_size", 500)
            
            # Also check if the total number of structures changed
            old_total_structures = old_metadata.get("total_structures", 0)
            new_total_structures = structure_index["metadata"]["total_structures"]
            
            return (old_batch_size != new_batch_size or 
                   old_total_structures != new_total_structures)
                   
        except (FileNotFoundError, json.JSONDecodeError, KeyError, PermissionError) as e:
            print(f"Warning: Could not read old metadata: {e}")
            return True

    def cleanup_old_batches(self, calcs_dir: str, preserve_completed: bool = True):
        """
        Clean up old batch directories with selective preservation.
        
        This method removes outdated batch directories while optionally
        preserving those that have completed successfully to avoid losing
        valuable computation results.
        
        Args:
            calcs_dir: Calculations directory containing batch subdirectories
            preserve_completed: Whether to preserve batch directories that
                              have successfully completed and contain results
        """
        
        batch_dirs = [d for d in os.listdir(calcs_dir) 
                     if d.startswith("batch_") or "-batch_" in d]
        
        removed_count = 0
        preserved_count = 0
        
        for batch_dir in batch_dirs:
            batch_path = os.path.join(calcs_dir, batch_dir)
            if os.path.isdir(batch_path):
                
                if preserve_completed:
                    # Check if this batch completed
                    results_file = os.path.join(batch_path, f"{batch_dir}_results.json")
                    batch_metadata = {
                        "batch_id": batch_dir,
                        "batch_dir": batch_path,
                        "results_file": results_file
                    }
                    
                    if self._check_batch_completion(batch_metadata):
                        print(f"Preserving completed batch: {batch_dir}")
                        preserved_count += 1
                        continue
                
                # Remove the batch directory
                try:
                    shutil.rmtree(batch_path)
                    print(f"Removed batch directory: {batch_dir}")
                    removed_count += 1
                except Exception as e:
                    warnings.warn(f"Could not remove {batch_dir}: {e}")
        
        print(f"Cleanup complete: removed {removed_count}, preserved {preserved_count}")

    def regenerate_scripts(self, batches: List[Dict[str, Any]], configs: Dict[str, Any], 
                          regenerate_prediction: bool = True, regenerate_slurm: bool = True):
        """
        Regenerate scripts for existing batches with updated configurations.
        
        This method selectively regenerates prediction and/or SLURM scripts
        for existing batch directories when configuration changes require
        script updates without requiring complete rebatching.
        
        Args:
            batches: List of batch metadata dictionaries for existing batches
            configs: New configuration dictionary with updated settings
            regenerate_prediction: Whether to regenerate prediction scripts
                                 (needed for model/torch/launch config changes)
            regenerate_slurm: Whether to regenerate SLURM scripts
                            (needed for SLURM config changes)
        """
        
        for batch in tqdm(batches, desc="Regenerating scripts"):
            if regenerate_prediction:
                self.create_prediction_script(batch, configs)
            if regenerate_slurm:
                self.create_slurm_script(batch, configs)
        
        print(f"Regenerated scripts for {len(batches)} batches:")
        if regenerate_prediction:
            print("  - Prediction scripts (due to model/launch/torch config changes)")
        if regenerate_slurm:
            print("  - SLURM scripts (due to SLURM config changes)")

    def collect_results(
        self, batches: List[Dict[str, Any]], include_failed: bool = True, output_file: str = None
    ) -> Dict[str, Any]:
        """
        Collect and consolidate results from all completed batches.

        This method aggregates prediction results from individual batch
        result files into a single consolidated output file, with detailed
        statistics and error reporting for missing or corrupted results.

        Args:
            batches: List of batch metadata dictionaries containing results_file paths
            output_file: Path where consolidated results will be saved (JSON format)

        Returns:
            Consolidated results dictionary containing all successful predictions
        """

        consolidated_results = {}
        stats = {
            "total_batches": len(batches),
            "successful_batches": 0,
            "failed_batches": 0,
            "total_structures": 0,
            "missing_files": [],
        }

        for batch in tqdm(batches, desc="Collecting results"):
            results_file = batch["results_file"]

            if not os.path.exists(results_file):
                stats["missing_files"].append(batch["batch_id"])
                stats["failed_batches"] += 1
                continue

            try:
                with open(results_file, "r", encoding="utf-8") as f:
                    if USE_UJSON:
                        batch_results = ujson.load(f)
                    else:
                        batch_results = json.load(f)

                consolidated_results.update(batch_results)
                stats["successful_batches"] += 1
                stats["total_structures"] += len(batch_results)

            except Exception as e:
                warnings.warn(f"Error reading results from {batch['batch_id']}: {e}")
                stats["failed_batches"] += 1

        # Save consolidated results if output_file is provided
        if output_file:
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            with open(output_file, "w", encoding="utf-8") as f:
                if USE_UJSON:
                    f.write(ujson.dumps(consolidated_results, indent=2, ensure_ascii=False))
                else:
                    json.dump(consolidated_results, f, indent=2, ensure_ascii=False)

        # Save collection report to the same directory as results if output_file is provided
        if output_file:
            report_file = output_file.replace(".json", "_collection_report.json")
            with open(report_file, "w", encoding="utf-8") as f:
                if USE_UJSON:
                    f.write(ujson.dumps(stats, indent=2, ensure_ascii=False))
                else:
                    json.dump(stats, f, indent=2, ensure_ascii=False)

            # Create a summary report with key statistics for easy reference
            summary_file = output_file.replace(
                "consolidated_results.json", "results_summary.json"
            )
            summary = {
                "collection_timestamp": str(Path().cwd()),
                "results_file": output_file,
                "total_structures": stats["total_structures"],
                "successful_batches": stats["successful_batches"],
                "failed_batches": stats["failed_batches"],
                "success_rate": (
                    stats["successful_batches"] / stats["total_batches"]
                    if stats["total_batches"] > 0
                    else 0
                ),
                "average_structures_per_batch": (
                    stats["total_structures"] / stats["successful_batches"]
                    if stats["successful_batches"] > 0
                    else 0
                ),
                "missing_batches": stats["missing_files"],
            }

            with open(summary_file, "w", encoding="utf-8") as f:
                if USE_UJSON:
                    f.write(ujson.dumps(summary, indent=2, ensure_ascii=False))
                else:
                    json.dump(summary, f, indent=2, ensure_ascii=False)

            print(
                f"Collection complete: {stats['total_structures']} structures from {stats['successful_batches']} batches"
            )
        else:
            print(
                f"Collection complete: {stats['total_structures']} structures from {stats['successful_batches']} batches"
            )

        return consolidated_results

    def run_workflow(
        self,
        structure_file: str,
        architecture: str,
        submit_jobs: bool = False,
        collect_only: bool = False,
        check_status: bool = False,
        resubmit_failed: bool = False,
        force_regenerate: bool = False,
        workflow_source_dir: str = None,
        parent_reference_dir: str = None,
        use_full_structure_refs: bool = True,
        use_prebatched: bool = False,
        prebatch_only: bool = False,
        force_prebatch_recreate: bool = False,
    ) -> Dict[str, Any]:
        """
        Run the complete prediction workflow for ML potential predictions.

        This is the main orchestration method that handles the entire workflow
        from structure indexing to job submission and result collection. It
        supports various operational modes and intelligent configuration change
        detection for efficient workflow management.

        Args:
            structure_file: Path to structure JSON file containing structures to predict
            architecture: ML architecture to use ('chgnet', 'mace', 'fairchem')
            submit_jobs: Whether to submit SLURM jobs after creating batch files
            collect_only: Only collect results from existing batches (skip setup)
            check_status: Only check the status of existing batches (skip setup)
            resubmit_failed: Only resubmit failed batches (requires existing workflow)
            force_regenerate: Force regeneration of all scripts and batches,
                            even if configurations haven't changed
            workflow_source_dir: Directory containing workflow source code
            parent_reference_dir: Project reference directory containing launch scripts
                                (used as base for data_dir and calcs_dir)

        Returns:
            Dictionary containing workflow results:
            - structure_index: Lightweight index of all structures
            - batches: List of batch metadata dictionaries
            - configs: Complete configuration dictionary used
            - job_ids: List of submitted job IDs (if submit_jobs=True)
        """
        self.structure_file = structure_file
        self.architecture = architecture

        print("\n" + "=" * 60)
        print("BEGIN PREDICTION WORKFLOW")
        print("=" * 60)

        # Always set up project directories using the directory detection logic
        directories = self.setup_project_directories(
            workflow_source_dir=workflow_source_dir,
            parent_reference_dir=parent_reference_dir
        )
        calcs_dir = directories["calcs_dir"]
        self.data_dir = directories["data_dir"]
        
        print(f"\nProject locations:")
        print(f"  Structure file: {structure_file}")
        print(f"  Workflow source: {directories['workflow_source_dir']}")
        print(f"  Parent reference: {directories['parent_reference_dir']}")
        print(f"  Data: {directories['data_dir']}")
        print(f"  Calculations: {directories['calcs_dir']}")

        # Create calculations directory
        os.makedirs(calcs_dir, exist_ok=True)

        # Get all configurations
        configs = self.config_loader.get_all_configs(architecture)

        # Check for configuration changes and handle regeneration if needed
        metadata_file = os.path.join(calcs_dir, "prediction_workflow_metadata.json")
        config_changed = False
        needs_rebatch = False
        
        if os.path.exists(metadata_file) and not force_regenerate:
            try:
                with open(metadata_file, "r", encoding="utf-8") as f:
                    if USE_UJSON:
                        old_metadata = ujson.load(f)
                    else:
                        old_metadata = json.load(f)
                
                old_configs = old_metadata.get("configs", {})
                changes = self.compare_configs(old_configs, configs)
                
                if any(changes.values()):
                    config_changed = True
                    print(f"\nConfiguration changes detected:")
                    for change_type, changed in changes.items():
                        if changed:
                            print(f"  - {change_type}")
                    
                    # Check if we need to rebatch
                    if changes["launch_configs_changed"]:
                        needs_rebatch = True
                        print("  -> Rebatching required due to launch config change")

                    # Ask user for confirmation unless running non-interactively
                    if not (submit_jobs or collect_only or check_status or resubmit_failed or force_regenerate):
                        response = input("\nConfiguration changed. Regenerate workflow? [y/N]: ")
                        if response.lower() not in ['y', 'yes']:
                            print("Workflow regeneration cancelled.")
                            return {}
                    elif submit_jobs:
                        print("  -> Proceeding with regeneration")
                        
            except (FileNotFoundError, json.JSONDecodeError, KeyError, PermissionError) as e:
                warnings.warn(f"Could not read old metadata, proceeding with fresh setup: {e}")
                config_changed = True

        elif force_regenerate:
            print("\nForced regeneration requested")
            config_changed = True
            needs_rebatch = True

        if collect_only:
            # Only collect results from existing batches
            # Look for directories with new naming convention: {model_id}-{structure_type}-batch_{number:03d}
            # Also support old naming convention: batch_{number:03d}
            batch_dirs = [d for d in os.listdir(calcs_dir) 
                         if d.startswith("batch_") or "-batch_" in d]
            batches = []
            for batch_dir in sorted(batch_dirs):
                batch_path = os.path.join(calcs_dir, batch_dir)
                if os.path.isdir(batch_path):
                    batches.append(
                        {
                            "batch_id": batch_dir,
                            "batch_dir": batch_path,
                            "results_file": os.path.join(
                                batch_path, f"{batch_dir}_results.json"
                            ),
                        }
                    )

            if not batches:
                print("\nNo existing batches found for collection! Check batch naming conventions.")
                return {}

            print(f"\nFound {len(batches)} existing batches for collection")
            consolidated_results = self.collect_results(
                batches, 
                include_failed=True,
                output_file=os.path.join(self.data_dir, "consolidated_results.json")
            )

            return {"results": consolidated_results, "batches": batches}

        if check_status:
            # Only check status of existing batches
            # Look for directories with new naming convention: {model_id}-{structure_type}-batch_{number:03d}
            # Also support old naming convention: batch_{number:03d}
            batch_dirs = [d for d in os.listdir(calcs_dir) 
                         if d.startswith("batch_") or "-batch_" in d]
            batches = []
            for batch_dir in sorted(batch_dirs):
                batch_path = os.path.join(calcs_dir, batch_dir)
                if os.path.isdir(batch_path):
                    batches.append(
                        {
                            "batch_id": batch_dir,
                            "batch_dir": batch_path,
                            "results_file": os.path.join(
                                batch_path, f"{batch_dir}_results.json"
                            ),
                        }
                    )

            if not batches:
                print("\nNo existing batches found to check status! Check batch naming conventions.")
                return {}

            print(f"\nFound {len(batches)} existing batches")
            status_summary = self.check_workflow_status(batches)

            return {"status": status_summary, "batches": batches}

        if resubmit_failed:
            # Get all configurations first
            configs = self.config_loader.get_all_configs(architecture)
            
            # Find existing batches and check their status
            batch_dirs = [d for d in os.listdir(calcs_dir) 
                         if d.startswith("batch_") or "-batch_" in d]
            batches = []
            for batch_dir in sorted(batch_dirs):
                batch_path = os.path.join(calcs_dir, batch_dir)
                if os.path.isdir(batch_path):
                    batches.append(
                        {
                            "batch_id": batch_dir,
                            "batch_dir": batch_path,
                            "results_file": os.path.join(
                                batch_path, f"{batch_dir}_results.json"
                            ),
                        }
                    )

            if not batches:
                print("\nNo existing batches found to resubmit!")
                return {}

            # Get status and filter for failed batches
            status_summary = self.check_workflow_status(batches)
            failed_batches = [batch for batch in batches if batch["batch_id"] in status_summary["failed"]]
            
            if not failed_batches:
                print("\nNo failed batches found to resubmit!")
                return {"status": status_summary, "batches": batches}
            
            print(f"\nResubmitting {len(failed_batches)} failed batches...")
            job_ids = self.submit_jobs(failed_batches, submit=True)
            
            # Update workflow metadata with new job IDs from resubmission
            metadata_file = os.path.join(self.data_dir, "prediction_workflow_metadata.json")
            if os.path.exists(metadata_file):
                try:
                    with open(metadata_file, "r", encoding="utf-8") as f:
                        if USE_UJSON:
                            metadata = ujson.load(f)
                        else:
                            metadata = json.load(f)
                    
                    # Update job_ids list with new submissions
                    existing_job_ids = metadata.get("job_ids", [])
                    # Remove any preview job IDs and combine with new ones
                    existing_job_ids = [jid for jid in existing_job_ids if not jid.startswith("PREVIEW_")]
                    all_job_ids = list(set(existing_job_ids + job_ids))  # Remove duplicates
                    metadata["job_ids"] = all_job_ids
                    
                    # Update timestamp
                    import datetime
                    metadata["last_resubmit"] = datetime.datetime.now().isoformat()
                    metadata["resubmit_count"] = metadata.get("resubmit_count", 0) + 1
                    
                    # Save updated metadata
                    with open(metadata_file, "w", encoding="utf-8") as f:
                        if USE_UJSON:
                            f.write(ujson.dumps(metadata, indent=2, ensure_ascii=False))
                        else:
                            json.dump(metadata, f, indent=2, ensure_ascii=False)
                    
                    # Also update scratch copy
                    scratch_metadata_file = os.path.join(calcs_dir, "prediction_workflow_metadata.json")
                    with open(scratch_metadata_file, "w", encoding="utf-8") as f:
                        if USE_UJSON:
                            f.write(ujson.dumps(metadata, indent=2, ensure_ascii=False))
                        else:
                            json.dump(metadata, f, indent=2, ensure_ascii=False)
                            
                except Exception as e:
                    warnings.warn(f"Could not update workflow metadata after resubmission: {e}")
            
            return {
                "status": status_summary, 
                "batches": batches, 
                "resubmitted_batches": failed_batches,
                "job_ids": job_ids
            }

        # Get configuration parameters
        launch_configs = configs.get("launch_configs", {})
        memory_configs = configs.get("memory_configs", {})
        max_memory_gb = memory_configs.get("max_memory_gb", 8.0)
        batch_size = launch_configs.get("batch_size", 500)
        
        # Handle configuration changes and regeneration
        structure_index = None
        batches = None
        batches_created = False
        
        if config_changed:
            if needs_rebatch:
                print("\nCleaning up old batches due to launch config change...")
                
                # Check for running jobs and warn user
                queue_status = self.check_slurm_queue()
                running_jobs = [name for name, status in queue_status.items() 
                              if status in ["RUNNING", "PENDING"] and ("batch_" in name or "-batch_" in name)]
                
                if running_jobs:
                    print(f"\nWarning: Found {len(running_jobs)} running/pending jobs that may be affected:")
                    for job in running_jobs[:5]:
                        print(f"  - {job}")
                    if len(running_jobs) > 5:
                        print(f"  ... and {len(running_jobs) - 5} more")
                    
                    if not (submit_jobs or collect_only or check_status or resubmit_failed or force_regenerate):
                        response = input("\nCancel these jobs and proceed? [y/N]: ")
                        if response.lower() not in ['y', 'yes']:
                            print("Workflow regeneration cancelled. Cancel jobs manually if needed.")
                            return {}
                    elif submit_jobs:
                        print("  -> Proceeding (jobs may need manual cancellation)")
                    
                    print("Note: You may want to cancel running jobs with: scancel <job_id>")
                
                self.cleanup_old_batches(calcs_dir, preserve_completed=True)
                
                # Use combined index+batch creation for memory efficiency
                # This loads the 68GB JSON only ONCE instead of twice (50% memory reduction)
                print("\nChecking for reusable prebatched data...")
                structure_index, batches = self._get_or_create_batches(
                    structure_file, batch_size, calcs_dir, architecture, configs,
                    use_prebatched=use_prebatched,
                    force_prebatch_recreate=force_prebatch_recreate,
                )
                batches_created = True
                
            else:
                # Config changed but rebatching not needed - just regenerate scripts
                print("\nRegenerating scripts with updated configuration...")
                
                # Find existing batches
                batch_dirs = [d for d in os.listdir(calcs_dir) 
                             if d.startswith("batch_") or "-batch_" in d]
                batches = []
                for batch_dir in sorted(batch_dirs):
                    batch_path = os.path.join(calcs_dir, batch_dir)
                    if os.path.isdir(batch_path):
                        batches.append(
                            {
                                "batch_id": batch_dir,
                                "batch_dir": batch_path,
                                "batch_ref_file": os.path.join(batch_path, f"{batch_dir}_refs.json"),
                                "results_file": os.path.join(batch_path, f"{batch_dir}_results.json"),
                            }
                        )
                
                if not batches:
                    # No existing batches - create new ones using combined method
                    print("\nChecking for reusable prebatched data...")
                    structure_index, batches = self._get_or_create_batches(
                        structure_file, batch_size, calcs_dir, architecture, configs,
                        use_prebatched=use_prebatched,
                        force_prebatch_recreate=force_prebatch_recreate,
                    )
                    batches_created = True
                else:
                    # Regenerate scripts for existing batches
                    if os.path.exists(metadata_file):
                        try:
                            with open(metadata_file, "r", encoding="utf-8") as f:
                                if USE_UJSON:
                                    old_metadata = ujson.load(f)
                                else:
                                    old_metadata = json.load(f)
                            old_configs = old_metadata.get("configs", {})
                        except (FileNotFoundError, json.JSONDecodeError, KeyError, PermissionError):
                            old_configs = {}
                    else:
                        old_configs = {}
                    
                    changes = self.compare_configs(old_configs, configs)
                    regenerate_prediction = changes["model_configs_changed"] or changes["torch_configs_changed"]
                    regenerate_slurm = changes["slurm_configs_changed"]
                    
                    self.regenerate_scripts(batches, configs, regenerate_prediction, regenerate_slurm)
        
        # If batches haven't been created yet (first run or no config changes)
        if not batches_created:
            # Check if we have existing batches
            existing_batch_dirs = [d for d in os.listdir(calcs_dir) 
                                 if d.startswith("batch_") or "-batch_" in d]
            
            if existing_batch_dirs and not config_changed and not force_regenerate:
                print(f"\nFound {len(existing_batch_dirs)} existing batch directories")
                # Use existing batches
                batches = []
                for batch_dir in sorted(existing_batch_dirs):
                    batch_path = os.path.join(calcs_dir, batch_dir)
                    if os.path.isdir(batch_path):
                        batches.append(
                            {
                                "batch_id": batch_dir,
                                "batch_dir": batch_path,
                                "batch_ref_file": os.path.join(batch_path, f"{batch_dir}_refs.json"),
                                "results_file": os.path.join(batch_path, f"{batch_dir}_results.json"),
                            }
                        )
                
                # Recover lightweight metadata from an existing batch file instead of
                # re-reading the full structure JSON.
                print("\nRecovering lightweight index metadata from an existing batch...")
                structure_index = self._build_existing_batches_structure_index(
                    structure_file, calcs_dir, existing_batch_dirs
                )
            else:
                # No existing batches - create new ones using combined method
                print("\nChecking for reusable prebatched data...")
                structure_index, batches = self._get_or_create_batches(
                    structure_file, batch_size, calcs_dir, architecture, configs,
                    use_prebatched=use_prebatched,
                    force_prebatch_recreate=force_prebatch_recreate,
                )
                batches_created = True

        if prebatch_only:
            print("\nPrebatch-only mode enabled; stopping after batch creation.")
            return {
                "structure_index": structure_index,
                "batches": batches,
                "configs": configs,
                "job_ids": [],
            }

        # Create scripts for each batch (if not already regenerated)
        scripts_need_creation = not config_changed or needs_rebatch
        
        if scripts_need_creation:
            for batch in tqdm(batches, desc="Creating scripts"):
                # Always create scripts in dry run or normal run
                self.create_prediction_script(batch, configs)
                self.create_slurm_script(batch, configs)
        else:
            # Check if scripts exist for all batches
            missing_scripts = []
            for batch in batches:
                prediction_script = os.path.join(batch["batch_dir"], "prediction_script.py")
                slurm_script = os.path.join(batch["batch_dir"], "slurm_job.sh")
                
                if not os.path.exists(prediction_script) or not os.path.exists(slurm_script):
                    missing_scripts.append(batch["batch_id"])
            
            if missing_scripts:
                for batch in tqdm(batches, desc="Creating missing scripts"):
                    prediction_script = os.path.join(batch["batch_dir"], "prediction_script.py")
                    slurm_script = os.path.join(batch["batch_dir"], "slurm_job.sh")
                    
                    if not os.path.exists(prediction_script):
                        self.create_prediction_script(batch, configs)
                    if not os.path.exists(slurm_script):
                        self.create_slurm_script(batch, configs)
            else:
                print("\nAll batch scripts already exist and configs haven't changed")

        # Submit jobs if requested
        job_ids = []
        if submit_jobs:
            print("\nSubmitting jobs...")
            job_ids = self.submit_jobs(batches, submit=True)
        else:
            print("\nWorkflow prepared. Use --submit-jobs to submit jobs")

        workflow_results = {
            "structure_index": structure_index,
            "batches": batches,
            "configs": configs,
            "job_ids": job_ids,
        }

        # Save workflow metadata to persistent data directory
        metadata_file = os.path.join(self.data_dir, "prediction_workflow_metadata.json")
        os.makedirs(self.data_dir, exist_ok=True)
        with open(metadata_file, "w", encoding="utf-8") as f:
            # Convert to serializable format
            serializable_results = {
                "structure_file": structure_file,
                "architecture": architecture,
                "calcs_dir": calcs_dir,
                "data_dir": self.data_dir,
                "total_structures": structure_index["metadata"]["total_structures"],
                "total_batches": len(batches),
                "batch_size": batch_size,
                "job_ids": job_ids,
                "configs": configs,
                "timestamp": str(Path().cwd()),  # Current working directory context
            }
            if USE_UJSON:
                f.write(ujson.dumps(serializable_results, indent=2, ensure_ascii=False))
            else:
                json.dump(serializable_results, f, indent=2, ensure_ascii=False)

        # Also save a copy to scratch for immediate reference during job execution
        scratch_metadata_file = os.path.join(calcs_dir, "prediction_workflow_metadata.json")
        with open(scratch_metadata_file, "w", encoding="utf-8") as f:
            if USE_UJSON:
                f.write(ujson.dumps(serializable_results, indent=2, ensure_ascii=False))
            else:
                json.dump(serializable_results, f, indent=2, ensure_ascii=False)

        print("\n" + "=" * 60)
        print("END PREDICTION WORKFLOW")
        print("=" * 60)

        return workflow_results


def main():
    """
    Main function with comprehensive command line interface for the Prediction Workflow.

    This function provides a complete CLI for managing ML potential prediction
    workflows including setup, job submission, status checking, and result collection.
    It supports multiple operational modes and configuration management.
    """
    parser = argparse.ArgumentParser(
        description="Prediction Workflow for ML Potential Predictions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Create files without submitting jobs (default)
  python prediction_workflow.py structures.json chgnet
  
  # Create files and submit jobs
  python prediction_workflow.py structures.json chgnet --submit-jobs
  
  # Use custom configuration file
  python prediction_workflow.py structures.json chgnet --config-file config.json --submit-jobs
  
  # Override specific configuration values
  python prediction_workflow.py structures.json chgnet --submit-jobs \\
    --config-override "launch.batch_size=1000" "slurm.walltime_in_hours=6"
  
  # Use JSON dictionary for multiple overrides
  python prediction_workflow.py structures.json chgnet --submit-jobs \\
    --config-override '{"launch.batch_size": 500, "slurm.partition": "gpu"}'
  
  # Specify custom project reference directory
  python prediction_workflow.py structures.json chgnet --submit-jobs \\
    --parent-reference-dir /users/8/noord014/projects/my-project/chgnet-030/bulk/scripts
  
  # Use shared workflow source with project-specific reference
  python prediction_workflow.py structures.json chgnet --submit-jobs \\
    --workflow-source-dir /home/cbartel/shared/projects/ocp/oc22/scripts/forward-pass-workflow \\
    --parent-reference-dir /users/8/noord014/projects/my-project/chgnet-030/bulk/scripts
  
  # Check status of running workflow
  python prediction_workflow.py structures.json chgnet --check-status
  
  # Collect results when jobs complete
  python prediction_workflow.py structures.json chgnet --collect-only
  
  # Force regeneration after config changes
  python prediction_workflow.py structures.json chgnet --force-regenerate --submit-jobs
  
  # Resubmit only failed batches
  python prediction_workflow.py structures.json chgnet --resubmit-failed
  
  # Show job cache status and statistics
  python prediction_workflow.py --show-job-cache
  
  # Clean up completed jobs from cache
  python prediction_workflow.py --cleanup-job-cache
  
  # Force refresh completion status cache
  python prediction_workflow.py --refresh-completion-cache
        """,
    )

    # Required arguments (unless creating example config)
    parser.add_argument("structure_file", nargs="?", help="Path to structure JSON file")
    parser.add_argument(
        "architecture",
        nargs="?",
        choices=["chgnet", "mace", "fairchem", "matgl"],
        help="ML architecture to use",
    )

    # Optional arguments
    parser.add_argument(
        "--submit-jobs", 
        action="store_true", 
        help="Submit SLURM jobs directly to create files and submit in one step."
    )
    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="Only collect results from existing batches",
    )
    parser.add_argument(
        "--check-status",
        action="store_true",
        help="Check the status of all batches in the workflow",
    )
    parser.add_argument(
        "--resubmit-failed",
        action="store_true",
        help="Resubmit only failed batches (those that ran but didn't complete)",
    )
    parser.add_argument(
        "--force-regenerate",
        action="store_true",
        help="Force regeneration of all batch scripts and directories, even if configs haven't changed",
    )
    parser.add_argument(
        "--workflow-source-dir",
        help="Directory containing workflow source code (defaults to current directory)",
    )
    parser.add_argument(
        "--parent-reference-dir",
        help="Project reference directory containing launch scripts (defaults to workflow-source-dir)",
    )
    parser.add_argument(
        "--use-lightweight-structure-refs",
        action="store_true",
        help="Use lightweight structure references instead of full structure objects",
    )
    parser.add_argument(
        "--use-prebatched",
        action="store_true",
        help="Prefer reusable prebatched structure data when available",
    )
    parser.add_argument(
        "--prebatch-only",
        action="store_true",
        help="Create or refresh prebatches without submitting jobs",
    )
    parser.add_argument(
        "--force-prebatch-recreate",
        action="store_true",
        help="Force recreation of matching prebatches even if reusable data exists",
    )
    parser.add_argument(
        "--cleanup-job-cache",
        action="store_true",
        help="Clean up job cache by removing completed batches and stale entries",
    )
    parser.add_argument(
        "--show-job-cache",
        action="store_true",
        help="Show current job cache status and statistics",
    )
    parser.add_argument(
        "--refresh-completion-cache",
        action="store_true",
        help="Force refresh completion status cache for all batches",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable runtime caching for queue status and batch references",
    )
    parser.add_argument(
        "--create-example-config", help="Create example configuration file and exit"
    )
    parser.add_argument(
        "--config-file",
        help="Path to configuration file (JSON format)"
    )
    parser.add_argument(
        "--config-override",
        nargs="+",
        action="append",
        help="Override configuration values. Format: SECTION.KEY=VALUE or JSON dict. "
             "Examples: --config-override 'launch.batch_size=1000' 'slurm.walltime_in_hours=6' "
             "or --config-override '{\"launch.batch_size\": 500, \"slurm.partition\": \"gpu\"}'"
    )
    
    args = parser.parse_args()

    # Create example config if requested
    if args.create_example_config:
        loader = MLIPConfigLoader()
        loader.create_example_config(args.create_example_config)
        return

    # Validate required arguments
    if not args.structure_file or not args.architecture:
        # Allow job cache operations without structure file and architecture
        if not (args.cleanup_job_cache or args.show_job_cache or args.refresh_completion_cache):
            parser.error(
                "structure_file and architecture are required unless --create-example-config, "
                "--cleanup-job-cache, --show-job-cache, or --refresh-completion-cache is used"
            )

    # Initialize config loader
    loader = MLIPConfigLoader()
    
    # Load configuration file if provided
    if args.config_file:
        try:
            loader.load_config_file(args.config_file)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"Error: {e}")
            sys.exit(1)
        except Exception as e:
            print(f"Error: {e}")
            sys.exit(1)
    
    # Apply configuration overrides
    loader.apply_overrides(args)

    # Initialize workflow
    workflow = PredictionWorkflow(loader, no_cache=args.no_cache)

    # Handle job cache operations that don't need full workflow
    if args.cleanup_job_cache or args.show_job_cache or args.refresh_completion_cache:
        # Set up project directories to find calcs_dir
        directories = workflow.setup_project_directories(
            workflow_source_dir=args.workflow_source_dir,
            parent_reference_dir=args.parent_reference_dir
        )
        calcs_dir = directories["calcs_dir"]
        
        if not os.path.exists(calcs_dir):
            print(f"Error: Calculations directory not found: {calcs_dir}")
            print("Run a workflow first to create job cache.")
            sys.exit(1)
        
        if args.show_job_cache:
            print("Job Cache Status:")
            print("=" * 50)
            cache_status = workflow.get_job_cache_status(calcs_dir)
            
            cache_stats = cache_status.get("cache_stats", {})
            print(f"Job Submission Cache:")
            print(f"  Total cached jobs: {cache_stats.get('total_cached_jobs', 0)}")
            print(f"  Cached jobs in queue: {cache_stats.get('cached_jobs_in_queue', 0)}")
            print(f"  Cached jobs not in queue: {cache_stats.get('cached_jobs_not_in_queue', 0)}")
            print(f"  Queue jobs not cached: {cache_stats.get('queue_jobs_not_cached', 0)}")
            print(f"  Submission history count: {cache_stats.get('submission_history_count', 0)}")
            
            print(f"\nCompletion Status Cache:")
            print(f"  Total completion cache entries: {cache_stats.get('completion_cache_entries', 0)}")
            print(f"  Completed batches cached: {cache_stats.get('completed_batches_cached', 0)}")
            print(f"  Incomplete batches cached: {cache_stats.get('incomplete_batches_cached', 0)}")
            
            print(f"\nLast updated: {cache_stats.get('last_updated', 'Never')}")
            
            if cache_stats.get('inconsistent_mappings'):
                print(f"Inconsistent mappings: {cache_stats['inconsistent_mappings']}")
            
            return
        
        if args.cleanup_job_cache:
            print("Cleaning up job cache...")
            cleanup_stats = workflow.cleanup_job_cache(calcs_dir, remove_completed=True, remove_not_in_queue=False)
            return
        
        if args.refresh_completion_cache:
            print("Refreshing completion status cache...")
            refresh_stats = workflow.refresh_completion_cache(calcs_dir)
            return

    # Validate architecture for main workflow operations
    if args.architecture and not loader._validate_architecture(args.architecture):
        print(f"Error: Unsupported architecture '{args.architecture}'")
        print(f"Supported architectures: {loader.SUPPORTED_ARCHITECTURES}")
        return

    # Run workflow
    try:
        results = workflow.run_workflow(
            structure_file=args.structure_file,
            architecture=args.architecture,
            submit_jobs=args.submit_jobs,
            collect_only=args.collect_only,
            check_status=args.check_status,
            resubmit_failed=args.resubmit_failed,
            force_regenerate=args.force_regenerate,
            workflow_source_dir=args.workflow_source_dir,
            parent_reference_dir=args.parent_reference_dir,
            use_full_structure_refs=not args.use_lightweight_structure_refs,
            use_prebatched=args.use_prebatched,
            prebatch_only=args.prebatch_only,
            force_prebatch_recreate=args.force_prebatch_recreate,
        )

        if results:
            print("\nWorkflow completed successfully!\n")
        else:
            print("\nWorkflow completed with warnings.\n")

    except Exception as e:
        import traceback
        import sys
        print(f"\nWorkflow failed: {e}")
        print("\nFull traceback:")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
