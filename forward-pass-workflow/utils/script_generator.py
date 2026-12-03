#!/usr/bin/env python3
"""
Script Generator for Forward Pass Workflow

This module provides utilities for generating prediction and SLURM scripts
for ML interatomic potential calculations.
"""
import os
from typing import Dict, Any, List


class ScriptGenerator:
    """
    Generator for prediction and SLURM scripts.
    
    Creates standardized scripts for running ML interatomic potential
    predictions and managing SLURM job submissions.
    """
    
    def __init__(self):
        """Initialize the script generator."""
        pass
    
    def create_prediction_script(
        self,
        script_path: str,
        architecture: str,
        configs: Dict[str, Any],
        structure_batch_file: str,
        output_file: str
    ) -> None:
        """
        Create a prediction script using the template file.
        
        Args:
            script_path: Path where the script will be saved (should end in .py)
            architecture: ML architecture name
            configs: Configuration dictionary
            structure_batch_file: Path to structure batch file
            output_file: Path to output results file
        """
        # Get the batch ID from the script path directory
        batch_id = os.path.basename(os.path.dirname(script_path))
        
        # Get template directory
        template_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "templates")
        template_file = os.path.join(template_dir, "prediction_script_template.py")
        
        if not os.path.exists(template_file):
            raise FileNotFoundError(f"Prediction script template not found at {template_file}")
        
        # Read the template
        with open(template_file, "r", encoding="utf-8") as f:
            template_content = f.read()
        
        # Replace template placeholders
        script_content = template_content.replace("{{batch_id}}", batch_id)
        
        # Create the Python script
        os.makedirs(os.path.dirname(script_path), exist_ok=True)
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(script_content)
        os.chmod(script_path, 0o755)
    
    def create_relaxation_script(
        self,
        script_path: str,
        architecture: str,
        configs: Dict[str, Any],
        structure_batch_file: str,
        output_file: str
    ) -> None:
        """
        Create a relaxation script using the template file.
        
        Args:
            script_path: Path where the script will be saved (should end in .py)
            architecture: ML architecture name
            configs: Configuration dictionary
            structure_batch_file: Path to structure batch file
            output_file: Path to output results file
        """
        # Get the batch ID from the script path directory
        batch_id = os.path.basename(os.path.dirname(script_path))
        
        # Get template directory
        template_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "templates")
        template_file = os.path.join(template_dir, "relaxation_script_template.py")
        
        if not os.path.exists(template_file):
            raise FileNotFoundError(f"Relaxation script template not found at {template_file}")
        
        # Read the template
        with open(template_file, "r", encoding="utf-8") as f:
            template_content = f.read()
        
        # Replace template placeholders
        script_content = template_content.replace("{{batch_id}}", batch_id)
        
        # Create the Python script
        os.makedirs(os.path.dirname(script_path), exist_ok=True)
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(script_content)
        os.chmod(script_path, 0o755)
    
    def create_slurm_script(
        self,
        script_path: str,
        job_name: str,
        python_script_path: str,
        slurm_configs: Dict[str, Any],
        working_dir: str
    ) -> None:
        """
        Create a SLURM submission script using the template file.
        
        Args:
            script_path: Path where the SLURM script will be saved
            job_name: Name for the SLURM job
            python_script_path: Path to the Python script to run (prediction_script.py or relaxation_script.py)
            slurm_configs: SLURM configuration dictionary
            working_dir: Working directory for the job
        """
        # Use the batch_id directly from the job_name (batch_id is already the full identifier)
        batch_id = job_name
        
        # Get template directory
        template_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "templates")
        template_file = os.path.join(template_dir, "slurm_script_template.sh")
        
        if not os.path.exists(template_file):
            raise FileNotFoundError(f"SLURM script template not found at {template_file}")
        
        # Read the template
        with open(template_file, "r", encoding="utf-8") as f:
            template_content = f.read()
        
        # Prepare replacements from slurm_configs
        # Use defaults that match mlip_config_loader.py SLURMConfig
        nodes = slurm_configs.get("total_nodes", 1)
        cpus_per_task = slurm_configs.get("cpus_per_task", 16)
        mem_per_cpu = slurm_configs.get("mem_per_cpu", 3900)
        walltime = slurm_configs.get("walltime_in_hours", 12)
        partition = slurm_configs.get("partition", "msismall,msidmc")
        account = slurm_configs.get("account", "cbartel")
        
        # Handle gres line for GPU allocation
        gres = slurm_configs.get("gres", None)
        if gres:
            gres_line = f"#SBATCH --gres={gres}"
        else:
            gres_line = ""  # No GPU resources requested
        
        # Extract script name from the python_script_path
        script_name = os.path.basename(python_script_path)
        
        # Replace placeholders in template
        script_content = template_content.replace("{{batch_id}}", batch_id)
        script_content = script_content.replace("{{nodes}}", str(nodes))
        script_content = script_content.replace("{{cpus_per_task}}", str(cpus_per_task))
        script_content = script_content.replace("{{mem_per_cpu}}", str(mem_per_cpu))
        script_content = script_content.replace("{{walltime}}", str(walltime))
        script_content = script_content.replace("{{partition}}", partition)
        script_content = script_content.replace("{{account}}", account)
        script_content = script_content.replace("{{gres_line}}", gres_line)
        script_content = script_content.replace("{{batch_dir}}", working_dir)
        script_content = script_content.replace("{{script_name}}", script_name)
        
        # Write SLURM script to file
        os.makedirs(os.path.dirname(script_path), exist_ok=True)
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(script_content)
        os.chmod(script_path, 0o755)