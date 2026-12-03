"""
Forward Pass Workflow Package

This package provides a unified workflow for ML interatomic potential predictions
on structure databases with memory efficiency and HPC integration.

Main Classes:
    PredictionWorkflow: Main workflow class for running predictions
    MLIPConfigLoader: Configuration loader for different ML architectures

Example usage:
    from forward_pass_workflow import PredictionWorkflow, MLIPConfigLoader
    
    # Initialize config loader and workflow
    config_loader = MLIPConfigLoader()
    workflow = PredictionWorkflow(config_loader)
    
    # Run workflow
    results = workflow.run_workflow(
        structure_file="path/to/structures.json",
        architecture="chgnet",
        submit_jobs=True
    )
"""

try:
    from .prediction_workflow import PredictionWorkflow
    from .config.mlip_config_loader import MLIPConfigLoader
except ImportError:
    from prediction_workflow import PredictionWorkflow
    from config.mlip_config_loader import MLIPConfigLoader

__version__ = "1.0.0"

__all__ = [
    "PredictionWorkflow",
    "MLIPConfigLoader",
]
