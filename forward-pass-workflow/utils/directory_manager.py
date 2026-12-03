#!/usr/bin/env python3
"""
Directory Manager for Forward Pass Workflow

This module provides directory structure management and project setup functionality.
"""
import os
import warnings
from typing import Dict


class DirectoryManager:
    """
    Manager for project directory structure and setup.
    
    Handles creation and organization of project directories with flexible
    source and reference directory structures for HPC environments.
    """
    
    def __init__(self):
        """Initialize the directory manager."""
        pass
    
    def setup_project_directories(self, workflow_source_dir: str = None, parent_reference_dir: str = None) -> dict:
        """
        Set up project directories with flexible source and reference directory structure.

        This supports a flexible directory structure where:
        - Workflow source code can be in a shared location (workflow_source_dir)
        - Project reference directory contains launch scripts (parent_reference_dir)
        - Data goes in a parallel 'data' directory to the reference dir
        - Calculations go in a parallel 'calcs' directory on scratch storage

        Args:
            workflow_source_dir: Directory containing workflow source code (defaults to cwd)
            parent_reference_dir: Project reference directory containing launch scripts
                                (defaults to workflow_source_dir if not specified)

        Returns:
            Dictionary with 'workflow_source_dir', 'parent_reference_dir', 'data_dir', 'calcs_dir', 'scratch_path'
        """
        if workflow_source_dir is None:
            workflow_source_dir = os.getcwd()
        else:
            # Resolve and normalize the path, including symlinks
            workflow_source_dir = os.path.abspath(os.path.realpath(workflow_source_dir))
            
        if parent_reference_dir is None:
            # If workflow_source_dir ends with "scripts", use its parent as the reference
            if workflow_source_dir.endswith("scripts"):
                parent_reference_dir = os.path.dirname(workflow_source_dir)
            else:
                parent_reference_dir = workflow_source_dir
        else:
            # Resolve and normalize the path, including symlinks
            parent_reference_dir = os.path.abspath(os.path.realpath(parent_reference_dir))
        
        # Validate that parent_reference_dir is not empty
        if not parent_reference_dir or parent_reference_dir.strip() == "":
            raise ValueError("parent_reference_dir cannot be empty")
        
        # Create parent_reference_dir if it doesn't exist
        if not os.path.exists(parent_reference_dir):
            os.makedirs(parent_reference_dir, exist_ok=True)
            print(f"Created parent reference directory: {parent_reference_dir}")

        # Get environment variables
        home_path = os.environ.get("HOME")
        if not home_path:
            raise ValueError("HOME environment variable not set")

        # Extract username from home path
        try:
            # Get the last component of the home path as the username
            user_name = os.path.basename(home_path)
            if not user_name:
                raise ValueError("Cannot extract username from HOME path")
        except Exception:
            raise ValueError(f"Cannot extract username from HOME path: {home_path}")

        # Get scratch path
        scratch_global = os.environ.get("SCRATCH_GLOBAL")
        if scratch_global:
            # If SCRATCH_GLOBAL ends with the username, use as-is
            # Otherwise, append the username to create the user's scratch directory
            if scratch_global.endswith(user_name):
                scratch_path = scratch_global
            else:
                scratch_path = os.path.join(scratch_global, user_name)
        else:
            # Fallback if SCRATCH_GLOBAL is not set
            scratch_path = f"/scratch.global/{user_name}"
            warnings.warn(f"Warning: SCRATCH_GLOBAL not set, using default: {scratch_path}")

        # Set up directory paths based on parent_reference_dir
        # If parent_reference_dir ends with "scripts", use its parent for data/calcs directories
        if parent_reference_dir.endswith("scripts"):
            base_dir = os.path.dirname(parent_reference_dir)
        else:
            base_dir = parent_reference_dir
        
        data_dir = os.path.join(base_dir, "data")
        calcs_dir = os.path.join(base_dir, "calcs")
        
        # If parent_reference_dir is in home space, move calcs to scratch
        if parent_reference_dir.startswith(home_path):
            # Replace home path with scratch path for calcs directory
            calcs_dir = calcs_dir.replace(home_path, scratch_path)

        # Create directories if they don't exist
        for directory in [data_dir, calcs_dir]:
            if not os.path.exists(directory):
                os.makedirs(directory, exist_ok=True) 

        # Print setup information
        print(f"Directory setup complete:")
        print(f"  Workflow source: {workflow_source_dir}")
        print(f"  Reference dir: {parent_reference_dir}")
        print(f"  Data dir: {data_dir}")
        print(f"  Calcs dir: {calcs_dir}")

        directories = {
            "workflow_source_dir": workflow_source_dir,
            "parent_reference_dir": parent_reference_dir,
            "data_dir": data_dir,
            "calcs_dir": calcs_dir,
            "scratch_path": scratch_path,
            "home_path": home_path,
            "user_name": user_name,
        }

        return directories
