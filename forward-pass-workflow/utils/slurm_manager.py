#!/usr/bin/env python3
"""
SLURM Manager for Forward Pass Workflow

This module provides SLURM job management functionality including
queue monitoring, job submission, and status checking.
"""
import subprocess
import warnings
import os
from typing import Dict, Optional, List, Tuple
from pathlib import Path


class SlurmManager:
    """
    Manager for SLURM job operations.
    
    Handles job submission, queue monitoring, and status checking
    for SLURM-based HPC environments.
    """
    
    def __init__(self):
        """Initialize the SLURM manager."""
        pass
    
    def extract_job_name_from_script(self, script_path: str) -> Optional[str]:
        """
        Extract job name from SLURM script.
        
        Args:
            script_path: Path to the SLURM script
            
        Returns:
            Job name if found, None otherwise
        """
        try:
            with open(script_path, 'r') as f:
                for line in f:
                    if line.startswith('#SBATCH') and ('-J' in line or '--job-name' in line):
                        # Parse job name from SBATCH directive
                        if '-J' in line:
                            parts = line.split('-J')
                            if len(parts) > 1:
                                return parts[1].strip()
                        elif '--job-name' in line:
                            parts = line.split('--job-name')
                            if len(parts) > 1:
                                job_name = parts[1].strip()
                                # Remove any additional flags that might follow
                                return job_name.split()[0]
        except Exception as e:
            warnings.warn(f"Could not extract job name from {script_path}: {e}")
        return None
    
    def check_queue(self, job_name_pattern: Optional[str] = None) -> Dict[str, str]:
        """
        Check SLURM queue for job status.
        
        Args:
            job_name_pattern: Optional pattern to filter jobs by name
            
        Returns:
            Dictionary mapping job names to their status
        """
        try:
            # Get current user
            import getpass
            username = getpass.getuser()
            
            # Run squeue command to get job information
            if job_name_pattern:
                cmd = ["squeue", "-u", username, "--name", job_name_pattern, "--format=%j %T"]
            else:
                cmd = ["squeue", "-u", username, "--format=%j %T"]
            
            result = subprocess.run(
                cmd, 
                capture_output=True, 
                text=True, 
                check=True,
                shell=False
            )
            
            return self._parse_squeue_output(result.stdout)
            
        except subprocess.CalledProcessError as e:
            warnings.warn(f"Could not check SLURM queue: {e}")
            return {}
        except Exception as e:
            warnings.warn(f"Error checking SLURM queue: {e}")
            return {}
            
    def check_queue_with_ids(self, job_name_pattern: Optional[str] = None) -> Tuple[Dict[str, str], Dict[str, str]]:
        """
        Check SLURM queue for job status including job IDs.
        
        Args:
            job_name_pattern: Optional pattern to filter jobs by name
            
        Returns:
            Tuple of (job_name_to_status, job_id_to_status) dictionaries
        """
        try:
            # Get current user
            import getpass
            username = getpass.getuser()
            
            # Run squeue command to get job information including job IDs
            if job_name_pattern:
                cmd = ["squeue", "-u", username, "--name", job_name_pattern, "--format=%i %j %T"]
            else:
                cmd = ["squeue", "-u", username, "--format=%i %j %T"]
            
            result = subprocess.run(
                cmd, 
                capture_output=True, 
                text=True, 
                check=True,
                shell=False
            )
            
            return self._parse_squeue_output_with_ids(result.stdout)
            
        except subprocess.CalledProcessError as e:
            warnings.warn(f"Could not check SLURM queue: {e}")
            return {}, {}
        except Exception as e:
            warnings.warn(f"Error checking SLURM queue: {e}")
            return {}, {}
    
    def check_job_status(self, job_id: str) -> Optional[str]:
        """
        Check the status of a specific job.
        
        Args:
            job_id: SLURM job ID
            
        Returns:
            Job status string or None if not found
        """
        try:
            cmd = ["squeue", "-j", job_id, "--format=%T", "--noheader"]
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True
            )
            
            status = result.stdout.strip()
            return status if status else None
            
        except subprocess.CalledProcessError:
            # Job might have completed and is no longer in queue
            return None
        except Exception as e:
            warnings.warn(f"Error checking job {job_id} status: {e}")
            return None
    
    def _parse_squeue_output(self, output: str) -> Dict[str, str]:
        """
        Parse squeue command output.
        
        Args:
            output: Raw squeue output
            
        Returns:
            Dictionary mapping job names to status
        """
        job_status = {}
        lines = output.strip().split('\n')
        
        # Skip header line
        if len(lines) > 1:
            for line in lines[1:]:
                parts = line.strip().split()
                if len(parts) >= 2:
                    job_name = parts[0]
                    status = parts[1]
                    job_status[job_name] = status
        
        return job_status
        
    def _parse_squeue_output_with_ids(self, output: str) -> Tuple[Dict[str, str], Dict[str, str]]:
        """
        Parse squeue command output with job IDs.
        
        Args:
            output: Raw squeue output with format "%i %j %T"
            
        Returns:
            Tuple of (job_name_to_status, job_id_to_status) dictionaries
        """
        job_name_status = {}
        job_id_status = {}
        lines = output.strip().split('\n')
        
        # Skip header line
        if len(lines) > 1:
            for line in lines[1:]:
                parts = line.strip().split()
                if len(parts) >= 3:
                    job_id = parts[0]
                    job_name = parts[1]
                    status = parts[2]
                    job_name_status[job_name] = status
                    job_id_status[job_id] = status
        
        return job_name_status, job_id_status

    def submit_job(self, script_path: str, job_name: str = None, working_dir: str = None) -> Optional[str]:
        """
        Submit a SLURM job and return the job ID.
        
        Args:
            script_path: Path to the SLURM script to submit
            job_name: Optional job name (if not provided, uses script default)
            working_dir: Optional working directory for job submission
            
        Returns:
            Job ID string if successful, None if failed
        """
        try:
            cmd = ["sbatch"]
            if job_name:
                cmd.extend(["--job-name", job_name])
            cmd.append(script_path)
            
            result = subprocess.run(
                cmd,
                cwd=working_dir,
                capture_output=True,
                text=True,
                check=True
            )
            
            # Parse job ID from output (typically "Submitted batch job 12345")
            output = result.stdout.strip()
            if "Submitted batch job" in output:
                job_id = output.split()[-1]
                return job_id
            else:
                warnings.warn(f"Unexpected sbatch output: {output}")
                return None
                
        except subprocess.CalledProcessError as e:
            warnings.warn(f"Error submitting job {script_path}: {e.stderr}")
            return None
        except Exception as e:
            warnings.warn(f"Error submitting job {script_path}: {e}")
            return None

    def submit_batch_jobs(self, batches: List[Dict], batch_completion_checker=None, 
                         cache_manager=None, submit: bool = True) -> List[str]:
        """
        Submit SLURM jobs for multiple batches with intelligent duplicate detection.
        
        This is a generalized batch job submission method that can be used
        by any workflow (PredictionWorkflow, RelaxationWorkflow, etc.).
        
        Args:
            batches: List of batch metadata dictionaries containing:
                    - batch_id: Unique batch identifier
                    - batch_dir: Directory containing the batch files
                    - Additional workflow-specific metadata
            batch_completion_checker: Function to check if batch is completed
                                    Should take (batch_dict) and return bool
            cache_manager: CacheManager instance for job tracking
            submit: Whether to actually submit jobs (False for preview mode)
            
        Returns:
            List of job IDs from successful submissions (or preview IDs if submit=False)
        """
        job_ids = []
        
        # Check current queue status once for all batches - get both name and ID mappings
        queue_name_status, queue_id_status = self.check_queue_with_ids()
        
        # Get calcs_dir from first batch if available
        calcs_dir = None
        if batches and cache_manager:
            first_batch_dir = batches[0].get("batch_dir", "")
            if first_batch_dir:
                calcs_dir = os.path.dirname(first_batch_dir)
        
        # Statistics for reporting
        stats = {
            "total_batches": len(batches),
            "already_completed": 0,
            "already_in_queue": 0,
            "cached_submitted": 0,
            "submitted": 0,
            "skipped": 0,
            "errors": 0
        }

        for batch in batches:
            batch_id = batch["batch_id"]
            batch_dir = batch["batch_dir"]
            slurm_script = os.path.join(batch_dir, "slurm_job.sh")

            if not os.path.exists(slurm_script):
                warnings.warn(f"SLURM script not found for {batch_id}")
                stats["skipped"] += 1
                continue

            # Check if batch has already completed (if checker provided)
            if batch_completion_checker and batch_completion_checker(batch):
                print(f"Skipping {batch_id}: Already completed")
                stats["already_completed"] += 1
                continue
            
            # Check cached job information if cache manager provided
            cached_job_id = None
            if cache_manager and calcs_dir:
                cached_job_id = cache_manager.get_job_cache(batch_id, calcs_dir)
                
            if cached_job_id:
                # Verify if the cached job is still in queue using job ID
                if cached_job_id in queue_id_status:
                    status = queue_id_status[cached_job_id]
                    print(f"Skipping {batch_id}: Cached job {cached_job_id} still in queue with status {status}")
                    stats["cached_submitted"] += 1
                    continue
                else:
                    print(f"Cached job {cached_job_id} for {batch_id} not in current queue, will resubmit if needed")
            
            # Extract actual job name from SLURM script to check queue
            actual_job_name = self.extract_job_name_from_script(slurm_script)
            if actual_job_name and actual_job_name in queue_name_status:
                status = queue_name_status[actual_job_name]
                print(f"Skipping {batch_id}: Already in queue as {actual_job_name} with status {status}")
                stats["already_in_queue"] += 1
                continue

            # Submit the job
            if not submit:
                print(f"[PREVIEW] Would submit: sbatch {slurm_script}")
                job_ids.append(f"PREVIEW_{batch_id}")
                stats["submitted"] += 1
            else:
                # Don't override job name - it's already set correctly in the SLURM script
                job_id = self.submit_job(slurm_script, working_dir=batch_dir)
                if job_id:
                    job_ids.append(job_id)
                    print(f"Submitted {batch_id}: Job ID {job_id}")
                    stats["submitted"] += 1
                    
                    # Update cache if provided
                    if cache_manager and calcs_dir:
                        cache_manager.set_job_cache(batch_id, job_id, calcs_dir)
                else:
                    print(f"Error submitting {batch_id}")
                    stats["errors"] += 1

        # Print summary
        print(f"\nJob submission summary:")
        print(f"  Total batches: {stats['total_batches']}")
        print(f"  Already completed: {stats['already_completed']}")
        print(f"  Already in queue: {stats['already_in_queue']}")
        print(f"  Previously submitted (cached): {stats['cached_submitted']}")
        print(f"  Newly submitted: {stats['submitted']}")
        print(f"  Skipped (missing script): {stats['skipped']}")
        print(f"  Errors: {stats['errors']}")

        return job_ids
