#!/usr/bin/env python3
"""
MLIP Config Loader for Prediction and Relaxation Workflows

This module provides a unified interface for loading and managing MLIP configurations across different architectures.
See pydmclab/mlp for architecture details.
"""
from __future__ import annotations

import os
from typing import Dict, Any, List, Optional, Literal, Union, TYPE_CHECKING
from dataclasses import dataclass, asdict

from ase import units

from .mlip_config_base import BaseMLIPConfig

try:
    import ujson
    USE_UJSON = True
except ImportError:
    import json
    USE_UJSON = False

if TYPE_CHECKING:
    from pydmclab.mlp.chgnet import Versions, Devices, PredTask
    import torch
    


@dataclass
class SLURMConfig:
    """SLURM configuration settings."""

    total_nodes: int = 1
    ntasks_per_node: int = 1
    cpus_per_task: int = 16
    walltime_in_hours: int = 12
    mem_per_cpu: int = 3900
    partition: str = "msismall,msidmc"
    account: str = "cbartel"
    gres: Optional[str] = None


@dataclass
class TorchConfig:
    """PyTorch configuration settings."""

    num_intraop_threads: Optional[int] = None
    num_interop_threads: Optional[int] = None


@dataclass
class LaunchConfig:
    """Launch configuration settings."""

    batch_size: int = 300
    save_interval: int = 25
    start_index: int = 0


@dataclass
class MemoryConfig:
    """Memory management configuration for garbage collection."""

    max_memory_gb: float = 8.0
    chunk_size: int = 1000
    gc_frequency: int = 10


@dataclass
class CHGNetConfig(BaseMLIPConfig):
    """
    CHGNet specific configuration.
    
    This dataclass contains parameters segmented into three main categories:
    1. relaxer_configs - Parameters used to initialize the CHGNet model
    2. predict_structure_configs - Parameters used for structure prediction
    3. relaxation_configs - Parameters used for structure relaxation
    """

    # Relaxer initialization configs
    model: Optional[Versions] = "0.3.0" 
    optimizer: str = "FIRE" 
    use_device: Optional[Devices] = "cpu"  
    check_cuda_mem: bool = False  
    stress_weight: Optional[float] = 1 / 160.21766208  
    on_isolated_atoms: Literal["ignore", "warn", "error"] = "warn"
    return_uncorrected_energies: bool = True
    
    # Predict structure configs
    task: PredTask = "efsm"  
    return_site_energies: bool = False  
    return_atom_feas: bool = False  
    return_crystal_feas: bool = False  
    batch_size: int = 16  

    def get_architecture_name(self) -> str:
        """Get the architecture name."""
        return "CHGNet"
    
    def get_sectioned_configs(self) -> Dict[str, Dict[str, Any]]:
        """Get configuration sections for this model."""
        # Get the base relaxation configs from parent class
        configs = super().get_sectioned_configs()
        
        # Add CHGNet-specific configs
        relaxer_configs = {
            "model": self.model,
            "optimizer": self.optimizer,
            "use_device": self.use_device,
            "check_cuda_mem": self.check_cuda_mem,
            "stress_weight": self.stress_weight,
            "on_isolated_atoms": self.on_isolated_atoms,
            "return_uncorrected_energies": self.return_uncorrected_energies
        }
        
        predict_structure_configs = {
            "task": self.task,
            "return_site_energies": self.return_site_energies,
            "return_atom_feas": self.return_atom_feas,
            "return_crystal_feas": self.return_crystal_feas,
            "batch_size": self.batch_size
        }
        
        configs.update({
            "relaxer_configs": relaxer_configs,
            "predict_structure_configs": predict_structure_configs
        })
        
        return configs


@dataclass
class MACEConfig(BaseMLIPConfig):
    """
    MACE specific configuration.
    
    This dataclass contains parameters segmented into three main categories:
    1. relaxer_configs - Parameters used to initialize the MACE model
    2. predict_structure_configs - (Not used for MACE)
    3. relaxation_configs - Parameters used for structure relaxation
    """

    # Relaxer initialization configs
    models: str = "mediumomat0"  
    device: Literal["cpu", "cuda"] = "cpu"  
    default_dtype: Literal["float32", "float64", "auto"] = "auto"  
    model_type: Literal["MACE", "DipoleMACE", "EnergyDipoleMace"] = "MACE"  
    energy_units_to_eV: float = 1.0  
    length_units_to_A: float = 1.0  
    charges_key: str = "Qs"  
    compile_mode: (
        Literal[
            "default",
            "reduce-overhead",
            "max-autotune",
            "max-autotune-no-cudagraphs",
        ]
        | None
    ) = None  
    fullgraph: bool = True  
    enable_cueq: bool = False  
    include_dispersion: bool = False  
    damping_function: Literal["zero", "bj", "zerom", "bjm"] = "bj"  
    dispersion_xc: str = "pbe"  
    dispersion_cutoff: float = 40.0 * units.Bohr  
    remake_cache: bool = False  
    optimizer: str = "FIRE"
    
    def get_architecture_name(self) -> str:
        """Get the architecture name."""
        return "MACE"
    
    def get_sectioned_configs(self) -> Dict[str, Dict[str, Any]]:
        """Get configuration sections for this model."""
        # Get the base relaxation configs from parent class
        configs = super().get_sectioned_configs()
        
        # Add MACE-specific configs
        relaxer_configs = {
            "models": self.models,
            "device": self.device,
            "default_dtype": self.default_dtype,
            "model_type": self.model_type,
            "energy_units_to_eV": self.energy_units_to_eV,
            "length_units_to_A": self.length_units_to_A,
            "charges_key": self.charges_key,
            "compile_mode": self.compile_mode,
            "fullgraph": self.fullgraph,
            "enable_cueq": self.enable_cueq,
            "include_dispersion": self.include_dispersion,
            "damping_function": self.damping_function,
            "dispersion_xc": self.dispersion_xc,
            "dispersion_cutoff": self.dispersion_cutoff,
            "remake_cache": self.remake_cache,
            "optimizer": self.optimizer
        }
        
        # MACE doesn't have specific predict structure configs
        predict_structure_configs = {}
        
        configs.update({
            "relaxer_configs": relaxer_configs,
            "predict_structure_configs": predict_structure_configs
        })
        
        return configs


@dataclass
class FairChemConfig(BaseMLIPConfig):
    """
    FairChem specific configuration.
    
    This dataclass contains parameters segmented into three main categories:
    1. relaxer_configs - Parameters used to initialize the FairChem model
    2. predict_structure_configs - Parameters for structure prediction (batch_size, units)
    3. relaxation_configs - Parameters used for structure relaxation
    """

    # Relaxation initialization configs
    name_or_path: str = "uma-s-1p1"  
    task_name: Literal["omol", "omat", "oc20", "odac", "omc"] | None = "omat"  
    inference_settings: str = "default"  
    overrides: dict | None = None  
    device: Literal["cuda", "cpu"] | None = None  
    seed: int = 42  
    optimizer: str = "FIRE"
    
    def get_architecture_name(self) -> str:
        """Get the architecture name."""
        return "FairChem"
    
    def get_sectioned_configs(self) -> Dict[str, Dict[str, Any]]:
        """Get configuration sections for this model."""
        # Get the base relaxation configs from parent class
        configs = super().get_sectioned_configs()
        
        # Add FairChem-specific configs
        relaxer_configs = {
            "name_or_path": self.name_or_path,
            "task_name": self.task_name,
            "inference_settings": self.inference_settings,
            "overrides": self.overrides,
            "device": self.device,
            "seed": self.seed,
            "optimizer": self.optimizer
        }
        
        # FairChem doesn't have specific predict structure configs in its properties
        predict_structure_configs = {}
        
        configs.update({
            "relaxer_configs": relaxer_configs,
            "predict_structure_configs": predict_structure_configs
        })
        
        return configs

@dataclass
class MatGLConfig(BaseMLIPConfig):
    """
    MatGL specific configuration.
    
    This dataclass contains parameters segmented into three main categories:
    1. relaxer_configs - Parameters used to initialize the MatGL model
    2. predict_structure_configs - Parameters for structure prediction (batch_size, units)
    3. relaxation_configs - Parameters used for structure relaxation
    """

    # Relaxation initialization configs
    potential: str = "CHGNet-MatPES-PBE-2025.2.10-2.7M-PES"
    state_attr: torch.Tensor | None = None
    optimizer: str = "FIRE"
    stress_weight: float = 1 / 160.21766208
    
    def get_architecture_name(self) -> str:
        """Get the architecture name."""
        return "MatGL"
    
    def get_sectioned_configs(self) -> Dict[str, Dict[str, Any]]:
        """Get configuration sections for this model."""
        # Get the base relaxation configs from parent class
        configs = super().get_sectioned_configs()
        
        # Add MatGL-specific configs
        relaxer_configs = {
            "potential": self.potential,
            "state_attr": self.state_attr,
            "stress_weight": self.stress_weight,
            "optimizer": self.optimizer
        }
        
        # MatGL doesn't have specific predict structure configs in its properties
        predict_structure_configs = {}
        
        configs.update({
            "relaxer_configs": relaxer_configs,
            "predict_structure_configs": predict_structure_configs
        })
        
        return configs

class MLIPConfigLoader:
    """
    Unified configuration loader for ML interatomic potentials.

    This class provides a centralized way to manage configurations for
    different MLIP architectures and handles the translation between
    config objects and the format expected by pydmclab.
    
    To add a new architecture:
    1. Create a new dataclass inheriting from BaseMLIPConfig.
    2. Implement the get_architecture_name() method.
    3. Define the get_sectioned_configs() method to return the appropriate configuration sections.
    4. Add the new class to the MODEL_CONFIG_CLASSES dictionary below.
    5. Update the generate_model_identifier() method to handle the new architecture as needed.
    """

    # Model config class mapping
    MODEL_CONFIG_CLASSES = {
        "chgnet": CHGNetConfig,
        "mace": MACEConfig,
        "fairchem": FairChemConfig,
        "matgl": MatGLConfig,
    }
    
    # Supported architectures - dynamically generated from MODEL_CONFIG_CLASSES
    SUPPORTED_ARCHITECTURES = list(MODEL_CONFIG_CLASSES.keys())

    def __init__(self, config_file: Optional[Union[str, Dict]] = None):
        """
        Initialize the configuration loader.

        Args:
            config_file: Path to JSON configuration file or dictionary of configuration data
        """
        
        self.configs = self._setup_default_configs()
        self.config_file = config_file
        
        if config_file is not None:
            self._load_config_file(config_file)

    def _setup_default_configs(self) -> Dict[str, Any]:
        """
        Setup default configurations for all supported architectures.
        
        Returns:
            Dictionary mapping section names to their configuration objects
        """
        # Start with non-model configs
        configs = {
            "slurm": SLURMConfig(),
            "torch": TorchConfig(),
            "launch": LaunchConfig(),
            "memory": MemoryConfig(),
        }
        
        # Add model-specific configs
        for arch_name, config_class in self.MODEL_CONFIG_CLASSES.items():
            configs[arch_name] = config_class()
            
        return configs

    def _load_config_file(self, config_input: Union[str, Dict]) -> None:
        """
        Load configuration from file or dictionary and update the current configuration.
        
        Args:
            config_input: Path to configuration file (str) or configuration dictionary (dict)
            
        Raises:
            FileNotFoundError: If config file doesn't exist
            json.JSONDecodeError: If config file has invalid JSON
            ValueError: If config input has invalid format or sections
            PermissionError: If there are permission issues accessing the config file
            OSError: If there are other OS-related errors accessing the config file
        """
        try:
            if isinstance(config_input, str):
                # Assume it's a path to a JSON file
                with open(config_input, 'r') as f:
                    if USE_UJSON:
                        config_data = ujson.load(f)
                    else:
                        config_data = json.load(f)
                
                source_description = f"file {config_input}"
                
            elif isinstance(config_input, dict):
                # Use provided dictionary directly
                config_data = config_input
                source_description = "provided dictionary"
                
            else:
                raise ValueError("config_input must be a path to a JSON file or a dictionary of configuration data")
            
            # Apply configurations section by section
            sections_loaded = []
            for section, section_config in config_data.items():
                # Skip description and comment fields
                if section.startswith('_'):
                    continue
                    
                if isinstance(section_config, dict):
                    try:
                        self._update_config(section, **section_config)
                        sections_loaded.append(section)
                    except ValueError as e:
                        print(f"Warning: Failed to load {section} configuration: {e}")
                else:
                    print(f"Warning: Skipping non-dict section '{section}' in config {source_description}")
            
            if sections_loaded:
                print(f"Loaded configuration from {source_description}:")
                for section in sections_loaded:
                    print(f"  - {section}")
            else:
                print(f"Warning: No valid configuration sections found in {source_description}")
            
        except FileNotFoundError:
            raise FileNotFoundError(f"Config file not found: {config_input}")
        except (ujson.JSONDecodeError if USE_UJSON else json.JSONDecodeError) as e:
            raise (ujson.JSONDecodeError if USE_UJSON else json.JSONDecodeError)(f"Invalid JSON in config file {config_input}: {e}", e.doc, e.pos)
        except (PermissionError, OSError) as e:
            raise OSError(f"Error accessing config file {config_input}: {e}")

    def apply_overrides(self, overrides) -> List[str]:
        """
        Apply configuration overrides from various sources.
        
        Args:
            overrides: Can be:
                - List of override strings in "SECTION.KEY=VALUE" format
                - List of lists (flattened automatically)
                - Single override string
                - argparse Namespace with config_override attribute
                
        Returns:
            List of applied override descriptions
        """
        overrides_applied = []
        
        # Handle argparse Namespace
        if hasattr(overrides, 'config_override'):
            override_list = overrides.config_override or []
        # Handle single string
        elif isinstance(overrides, str):
            override_list = [overrides]
        # Handle list (including nested lists)
        elif isinstance(overrides, list):
            override_list = overrides
        else:
            print("Invalid overrides format, overrides should be a list of strings or a single string of the form SECTION.KEY=VALUE")
            return overrides_applied
        
        # Flatten nested lists (from argparse nargs="+" action="append")
        all_overrides = []
        for item in override_list:
            if isinstance(item, list):
                all_overrides.extend(item)
            else:
                all_overrides.append(item)
        
        for override in all_overrides:
            try:
                # Handle SECTION.KEY=VALUE format
                if "=" not in override:
                    print(f"Warning: Invalid override format '{override}', expected SECTION.KEY=VALUE")
                    continue
                
                section_key, value = override.split("=", 1)
                if "." not in section_key:
                    print(f"Warning: Invalid override format '{override}', expected SECTION.KEY=VALUE")
                    continue
                
                section, key = section_key.split(".", 1)
                
                # The _update_config method will handle type conversion
                self._update_config(section, **{key: value})
                overrides_applied.append(f"{section}.{key} = {value}")
                
            except (ValueError, AttributeError, TypeError) as e:
                print(f"Warning: Failed to apply override '{override}': {e}")
        
        # Print applied overrides if any
        if overrides_applied:
            print(f"\nApplied configuration overrides:")
            for override in overrides_applied:
                print(f"  - {override}")
            print()
        
        return overrides_applied

    def _update_config(self, section: str, **kwargs) -> None:
        """
        Internal method to update configuration values for a specific section.
        
        This method is used internally by apply_overrides() and _load_config_file().
        External users should use apply_overrides() or generate an example config file with create_example_config() to modify directly.

        Args:
            section: Configuration section name
            **kwargs: Configuration values to update
        """
        if section not in self.configs:
            raise ValueError(f"Unknown configuration section: {section}")

        config_obj = self.configs[section]
        updates_applied = []
        warnings_issued = []

        for key, value in kwargs.items():
            if hasattr(config_obj, key):
                # Convert string representations of booleans and other types
                converted_value = self._convert_value_type(value)
                setattr(config_obj, key, converted_value)
                updates_applied.append(key)
            else:
                # For architecture-specific sections, keys are nested configs
                # that aren't direct attributes of the main config object
                if self._validate_architecture(section):
                    # These are expected nested sections in architecture configs
                    expected_nested = {'relaxation_configs', 'relaxer_configs', 'predict_structure_configs'}
                    if key in expected_nested:
                        # Skip warning for expected nested architecture configs
                        continue
                
                warnings_issued.append(key)
                print(f"Warning: {section} config does not have attribute '{key}'")
        
        # Only print success message if we actually applied some updates
        if updates_applied:
            print(f"Updated {section} config: {', '.join(updates_applied)}")

        # Handle batch_size and save_interval compatibility
        if section == "launch" and "batch_size" in kwargs:
            batch_size = self._convert_value_type(kwargs["batch_size"])
            save_interval = config_obj.save_interval
            if save_interval > batch_size:
                # Automatically adjust save_interval to be compatible
                new_save_interval = min(save_interval, batch_size)
                setattr(config_obj, "save_interval", new_save_interval)
                print(
                    f"Auto-adjusted save_interval from {save_interval} to {new_save_interval} (batch_size={batch_size})"
                )

    def _convert_value_type(self, value):
        """
        Convert string representations to appropriate Python types.
        
        This handles cases where configuration values are provided as strings (i.e. the SECTION.KEY=VALUE format)
        but need to be converted to booleans, numbers, etc.
        
        Args:
            value: The value to convert
            
        Returns:
            The converted value with appropriate type
        """
        # If it's already not a string, return as-is
        if not isinstance(value, str):
            return value
        
        # Handle boolean strings (case-insensitive)
        if value.lower() in ('true', 'false'):
            return value.lower() == 'true'
        
        # Handle None/null strings
        if value.lower() in ('none', 'null'):
            return None
        
        # Try to parse as JSON string (handles number strings, list strings, dict strings, etc.)
        try:
            if USE_UJSON:
                return ujson.loads(value)
            else:
                return json.loads(value)
        except (ujson.JSONDecodeError if USE_UJSON else json.JSONDecodeError, ValueError):
            # If JSON parsing fails, return as string
            return value

    def _validate_architecture(self, architecture: str) -> bool:
        """
        Validate that an architecture is supported.

        Args:
            architecture: Architecture name to validate

        Returns:
            True if architecture is supported
        """
        return architecture.lower() in self.SUPPORTED_ARCHITECTURES

    def get_architecture_configs(self, architecture: str) -> Dict[str, Any]:
        """
        Get configuration for a specific architecture.

        Args:
            architecture: Architecture name (chgnet, mace, fairchem)

        Returns:
            Dict: Configuration dictionary for the architecture
        """
        if not self._validate_architecture(architecture):
            raise ValueError(f"Unsupported architecture: {architecture}")

        # Get the config object for this architecture
        config = self.configs[architecture]
        
        # Use the dataclass methods to get architecture name and sectioned configs
        # This makes the loader independent of specific model implementations
        architecture_name = config.get_architecture_name()
        sectioned_configs = config.get_sectioned_configs()
        
        # Return a dictionary with architecture name and all config sections
        return {
            "architecture": architecture_name,
            **sectioned_configs
        }
    
    def get_slurm_configs(self) -> Dict[str, Any]:
        """Get SLURM configuration."""
        return asdict(self.configs["slurm"])

    def get_torch_configs(self) -> Dict[str, Any]:
        """Get PyTorch configuration."""
        return asdict(self.configs["torch"])

    def get_launch_configs(self) -> Dict[str, Any]:
        """Get launch configuration."""
        return asdict(self.configs["launch"])

    def get_memory_configs(self) -> Dict[str, Any]:
        """Get memory management configuration."""
        return asdict(self.configs["memory"])

    def get_all_configs(self, architecture: str) -> Dict[str, Any]:
        """
        Get all configurations needed for a specific architecture.

        Args:
            architecture: Architecture name

        Returns:
            Complete configuration dictionary with all settings organized in a nested structure
        """

        # Get architecture-specific configs
        arch_configs = self.get_architecture_configs(architecture)

        # Get all other configs in a nested structure
        configs = {
            **arch_configs,
            "slurm_configs": self.get_slurm_configs(),
            "torch_configs": self.get_torch_configs(),
            "launch_configs": self.get_launch_configs(),
            "memory_configs": self.get_memory_configs(),
        }
        
        return configs

    def create_example_config(self, output_file: str) -> None:
        """
        Create an example configuration file.

        Args:
            output_file: Path to output JSON file
        """
        # Create descriptions for all supported architectures
        arch_descriptions = {}
        arch_configs = {}
        
        for arch_name, config_class in self.MODEL_CONFIG_CLASSES.items():
            arch_descriptions[arch_name] = f"{config_class.__name__} model configuration"
            arch_configs[arch_name] = config_class().get_sectioned_configs()
        
        example_config = {
            "_comment": "Example Workflow Configuration",
            "_description": {
                "slurm": "SLURM job submission settings",
                "torch": "PyTorch optimization settings",
                "launch": "Workflow execution settings",
                "memory": "Memory management settings for garbage collection and chunking",
                **arch_descriptions
            },
            "slurm": asdict(SLURMConfig()),
            "torch": asdict(TorchConfig()),
            "launch": asdict(LaunchConfig()),
            "memory": asdict(MemoryConfig()),
            **arch_configs
        }

        output_dir = os.path.dirname(output_file)
        if output_dir:  # Only create directory if it's not current directory
            os.makedirs(output_dir, exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            if USE_UJSON:
                f.write(ujson.dumps(example_config, indent=2, ensure_ascii=False))
            else:
                json.dump(example_config, f, indent=2, ensure_ascii=False)

        print(f"Example configuration saved to: {output_file}")

    def generate_model_identifier(self, architecture: str, configs: Dict[str, Any] = None) -> str:
        """
        Generate a model-specific identifier based on architecture and current configuration.
        
        Creates unique model identifiers for naming batch directories and files.
        
        Args:
            architecture: ML architecture name (e.g., 'chgnet', 'mace', 'fairchem')
            configs: Optional configuration dictionary (for future extensibility)
            
        Returns:
            Model identifier string (e.g., 'chgnet-030', 'mace-omat', 'fairchem-oc22')
        """
        arch_lower = architecture.lower()
        
        # Get the config object for this architecture
        config_obj = self.configs.get(arch_lower)
        if config_obj is None:
            return f"{arch_lower}-unknown-model"
        
        # Get sectioned configs to access relaxer_configs
        sectioned_configs = config_obj.get_sectioned_configs()
        relaxer_configs = sectioned_configs.get("relaxer_configs", {})
        
        # Model identifier generation lookup table with lambda functions
        identifier_generators = {
            "chgnet": lambda cfg: f"chgnet-{cfg.get('model', 'unknown-model').replace('.', '')}",
            "mace": lambda cfg: f"mace-{self._extract_mace_suffix(cfg.get('models', 'unknown-model'))}",
            "fairchem": lambda cfg: f"fairchem-{cfg.get('name_or_path', 'unknown-model')}-{cfg.get('task_name', 'unknown-task')}",
            "matgl": lambda cfg: f"matgl-{self._extract_matgl_suffix(cfg.get('potential', 'unknown-model'))}",
        }
        
        # Generate identifier using lookup table
        generator = identifier_generators.get(arch_lower)
        if generator:
            return generator(relaxer_configs)
        else:
            # Fallback for unknown architectures
            return f"{arch_lower}-unknown-model"

    def _extract_mace_suffix(self, model_name: str) -> str:
        """Helper function to extract MACE model suffix."""
        if "omat" in model_name:
            return "omat"
        elif "mpa" in model_name:
            return "mpa"
        elif "mp0" in model_name or "medium" in model_name:
            return "mp0"
        else:
            # Clean up model name for other cases
            return model_name.lower().replace("mace", "").replace("-", "").replace("_", "") or "unknown-model"

    def _extract_matgl_suffix(self, potential_name: str) -> str:
        """Helper function to extract MatGL potential suffix."""
        sections = potential_name.split("-")
        sections.extend([""] * (4 - len(sections)))
        return "-".join(sections[:4])