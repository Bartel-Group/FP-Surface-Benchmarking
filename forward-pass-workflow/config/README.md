# Configuration Management System Documentation

This directory contains the configuration management system for the Prediction and Relaxation Workflows, providing a unified interface for managing Machine Learning Interatomic Potential (MLIP) configurations across different architectures.

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [File Structure](#file-structure)
4. [Base Classes](#base-classes)
5. [Configuration Classes](#configuration-classes)
6. [Main Loader Class](#main-loader-class)
7. [Method Interconnections](#method-interconnections)
8. [Usage Examples](#usage-examples)
9. [Adding New Architectures](#adding-new-architectures)

## Overview

The configuration system is designed to:
- Provide unified configuration management across different MLIP architectures (CHGNet, MACE, FairChem)
- Handle configuration loading from files and runtime overrides
- Manage model-specific parameters for structure prediction and relaxation
- Support dynamic configuration validation and type conversion
- Enable seamless integration with workflow execution systems

## Architecture

The system follows a hierarchical design pattern:

```
BaseMLIPConfig (Abstract Base)
├── CHGNetConfig
├── MACEConfig
└── FairChemConfig

MLIPConfigLoader (Main Interface)
├── Configuration Management
├── Type Conversion
├── Validation
└── Model Identification
```

## File Structure

### `__init__.py`
Module initialization file that exposes the main `MLIPConfigLoader` class and imports all base classes.

**Exports:**
- `MLIPConfigLoader`: Primary interface class
- All classes from `mlip_config_base`

### `mlip_config_base.py`
Contains the abstract base class that defines the common interface for all MLIP configurations.

### `mlip_config_loader.py`
Main implementation file containing all configuration classes and the central loader.

## Base Classes

### `BaseMLIPConfig`

Abstract base class for all MLIP model configurations.

**Purpose:** Defines common relaxation parameters and abstract methods that all MLIP configurations must implement.

**Attributes:**
- `fmax` (float, optional): Force convergence criterion (default: 0.1)
- `steps` (int, optional): Maximum relaxation steps (default: 500)
- `relax_cell` (bool, optional): Whether to relax unit cell (default: True)
- `ase_filter` (str, optional): ASE filter type (default: "FrechetCellFilter")
- `params_asefilter` (dict, optional): Parameters for ASE filter (default: None)
- `traj_path` (str, optional): Trajectory output path (default: None)
- `include_obs_in_results` (bool): Include observer objects in results. These take up significant memory for large systems and/or very many relaxations. (default: False)
- `interval` (int, optional): Output interval (default: 1)
- `verbose` (bool): Verbose output (default: True)
- `convert_to_native_types` (bool): Convert results to native Python types for JSON serializability. (default: True)

**Abstract Methods:**
- `get_architecture_name()` → str: Returns standardized architecture name
- `get_sectioned_configs()` → Dict[str, Dict[str, Any]]: Returns configuration sections

**Concrete Methods:**
- `to_dict()` → Dict[str, Any]: Converts configuration to dictionary using `asdict()`

**Inheritance Pattern:**
All MLIP-specific configuration classes inherit from this base and must implement the abstract methods while inheriting common relaxation parameters.

## Configuration Classes

### System Configuration Classes

#### `SLURMConfig`
**Purpose:** SLURM job submission configuration

**Attributes:**
- `total_nodes` (int): Number of compute nodes (default: 1)
- `ntasks_per_node` (int): Tasks per node (default: 1)
- `cpus_per_task` (int): CPUs per task (default: 16)
- `walltime_in_hours` (int): Job time limit (default: 12)
- `mem_per_cpu` (int): Memory per CPU in MB (default: 3900)
- `partition` (str): SLURM partition (default: "msismall,msidmc")
- `account` (str): SLURM account (default: "cbartel")
- `gres` (str, optional): GPU resources (default: None)

#### `TorchConfig`
**Purpose:** PyTorch optimization settings

**Attributes:**
- `num_intraop_threads` (int, optional): Intra-operation threads (default: None)
- `num_interop_threads` (int, optional): Inter-operation threads (default: None)

#### `LaunchConfig`
**Purpose:** Workflow execution parameters

**Attributes:**
- `batch_size` (int): Processing batch size (default: 300)
- `save_interval` (int): Save frequency (default: 25)
- `start_index` (int): Starting index for processing (default: 0)

#### `MemoryConfig`
**Purpose:** Memory management for garbage collection

**Attributes:**
- `max_memory_gb` (float): Maximum memory usage in GB (default: 8.0)
- `chunk_size` (int): Processing chunk size (default: 1000)
- `gc_frequency` (int): Garbage collection frequency (default: 10)

### MLIP Architecture Classes

#### `CHGNetConfig`
**Purpose:** CHGNet-specific configuration extending `BaseMLIPConfig`

**Architecture-Specific Attributes:**
- `model` (Versions, optional): CHGNet model version (default: "0.3.0")
- `optimizer` (str): Optimizer type (default: "FIRE")
- `use_device` (Devices, optional): Compute device (default: "cpu")
- `check_cuda_mem` (bool): Check CUDA memory (default: False)
- `stress_weight` (float, optional): Stress tensor weight (default: 1/160.21766208)
- `on_isolated_atoms` (Literal): Isolated atom handling (default: "warn")
- `return_uncorrected_energies` (bool): Return raw energies (default: True)
- `task` (PredTask): Prediction task type (default: "efsm")
- `return_site_energies` (bool): Return per-site energies (default: False)
- `return_atom_feas` (bool): Return atomic features (default: False)
- `return_crystal_feas` (bool): Return crystal features (default: False)
- `batch_size` (int): Prediction batch size (default: 16)

**Methods:**
- `get_architecture_name()` → "CHGNet"
- `get_sectioned_configs()` → Dict with "relaxer_configs", "predict_structure_configs", "relaxation_configs"

#### `MACEConfig`
**Purpose:** MACE-specific configuration extending `BaseMLIPConfig`

**Architecture-Specific Attributes:**
- `models` (str): Model identifier (default: "mediumomat0")
- `device` (Literal): Compute device (default: "cpu")
- `default_dtype` (Literal): Data type (default: "auto")
- `model_type` (Literal): MACE model variant (default: "MACE")
- `energy_units_to_eV` (float): Energy unit conversion (default: 1.0)
- `length_units_to_A` (float): Length unit conversion (default: 1.0)
- `charges_key` (str): Charge attribute key (default: "Qs")
- `compile_mode` (Literal, optional): Compilation mode (default: None)
- `fullgraph` (bool): Full graph compilation (default: True)
- `enable_cueq` (bool): Enable CUEQ (default: False)
- `include_dispersion` (bool): Include dispersion corrections (default: False)
- `damping_function` (Literal): Dispersion damping (default: "bj")
- `dispersion_xc` (str): Exchange-correlation functional (default: "pbe")
- `dispersion_cutoff` (float): Dispersion cutoff distance (default: 40.0 Bohr)
- `remake_cache` (bool): Rebuild model cache (default: False)
- `optimizer` (str): Optimizer type (default: "FIRE")

**Methods:**
- `get_architecture_name()` → "MACE"
- `get_sectioned_configs()` → Dict with "relaxer_configs", "predict_structure_configs" (empty), "relaxation_configs"

#### `FairChemConfig`
**Purpose:** FairChem-specific configuration extending `BaseMLIPConfig`

**Architecture-Specific Attributes:**
- `name_or_path` (str): Model name or path (default: "uma-s-1p1")
- `task_name` (Literal, optional): Task identifier (default: "omat")
- `inference_settings` (str): Inference configuration (default: "default")
- `overrides` (dict, optional): Model overrides (default: None)
- `device` (Literal, optional): Compute device (default: None)
- `seed` (int): Random seed (default: 42)
- `optimizer` (str): Optimizer type (default: "FIRE")

**Methods:**
- `get_architecture_name()` → "FairChem"
- `get_sectioned_configs()` → Dict with "relaxer_configs", "predict_structure_configs" (empty), "relaxation_configs"

## Main Loader Class

### `MLIPConfigLoader`

**Purpose:** Central configuration management system providing unified interface for all MLIP architectures.

#### Class Attributes

- `MODEL_CONFIG_CLASSES`: Mapping of architecture names to configuration classes
  ```python
  {
      "chgnet": CHGNetConfig,
      "mace": MACEConfig,
      "fairchem": FairChemConfig,
  }
  ```
- `SUPPORTED_ARCHITECTURES`: List of supported architecture names (dynamically generated)

#### Instance Attributes

- `configs`: Dictionary mapping section names to configuration objects
- `config_file`: Path to loaded configuration file or configuration dictionary

#### Constructor

**`__init__(self, config_file: Optional[Union[str, Dict]] = None)`**

**Purpose:** Initialize loader with default configurations and optionally load from file/dict.

**Parameters:**
- `config_file`: Configuration file path (str) or configuration dictionary (dict)

**Process:**
1. Calls `_setup_default_configs()` to initialize all default configurations
2. If `config_file` provided, calls `_load_config_file()` to load custom settings, overriding defaults for specified sections

#### Public Methods

##### Configuration Loading

**`_load_config_file(self, config_input: Union[str, Dict]) → None`**

**Purpose:** Load configuration from file or dictionary and update current configuration.

**Parameters:**
- `config_input`: File path (str) or configuration dictionary (dict)

**Process:**
1. Determines input type (file path vs dictionary)
2. Loads JSON data if file path provided
3. Iterates through configuration sections
4. Calls `_update_config()` for each valid section
5. Provides comprehensive error handling and user feedback

**Exceptions:**
- `FileNotFoundError`: Config file doesn't exist
- `json.JSONDecodeError`: Invalid JSON format
- `ValueError`: Invalid configuration format
- `PermissionError`/`OSError`: File access issues

##### Configuration Override

**`apply_overrides(self, overrides) → List[str]`**

**Purpose:** Apply configuration overrides from various input formats.

**Parameters:**
- `overrides`: Multiple format support:
  - List of "SECTION.KEY=VALUE" strings
  - Nested lists (automatically flattened)
  - Single override string
  - argparse Namespace with `config_override` attribute

**Process:**
1. Normalizes input format to flat list
2. Parses each override string (SECTION.KEY=VALUE format)
3. Calls `_update_config()` for each valid override
4. Returns list of successfully applied overrides

**Return:** List of applied override descriptions

##### Configuration Retrieval

**`get_architecture_configs(self, architecture: str) → Dict[str, Any]`**

**Purpose:** Get complete configuration for specific architecture.

**Parameters:**
- `architecture`: Architecture name (case-insensitive)

**Process:**
1. Validates architecture using `_validate_architecture()`
2. Retrieves configuration object
3. Calls object's `get_architecture_name()` and `get_sectioned_configs()`
4. Returns unified dictionary with architecture name and all sections

**Return:** Dictionary with "architecture" key and configuration sections

**`get_slurm_configs(self) → Dict[str, Any]`**
**Purpose:** Get SLURM configuration as dictionary.

**`get_torch_configs(self) → Dict[str, Any]`**
**Purpose:** Get PyTorch configuration as dictionary.

**`get_launch_configs(self) → Dict[str, Any]`**
**Purpose:** Get launch configuration as dictionary.

**`get_memory_configs(self) → Dict[str, Any]`**
**Purpose:** Get memory management configuration as dictionary.

**`get_all_configs(self, architecture: str) → Dict[str, Any]`**

**Purpose:** Get complete configuration set for specified architecture.

**Process:**
1. Calls `get_architecture_configs()` for architecture-specific settings
2. Calls all other `get_*_configs()` methods
3. Combines into nested structure with standardized keys

**Return:** Complete configuration dictionary ready for workflow execution

##### Utility Methods

**`create_example_config(self, output_file: str) → None`**

**Purpose:** Generate example configuration file with all available options.

**Process:**
1. Creates configuration descriptions for all architectures
2. Generates example configurations using default values
3. Creates nested structure with comments and descriptions
4. Writes formatted JSON to specified file path
5. Creates output directories as needed

**`generate_model_identifier(self, architecture: str, configs: Dict[str, Any] = None) → str`**

**Purpose:** Generate unique model identifier for file/directory naming.

**Parameters:**
- `architecture`: ML architecture name
- `configs`: Optional configuration dictionary (for future extensibility)

**Process:**
1. Validates architecture and retrieves configuration
2. Extracts relaxer_configs section
3. Uses architecture-specific identifier generation logic
4. Returns formatted identifier string

**Examples:**
- CHGNet: "chgnet-030" (from model version)
- MACE: "mace-omat" (from model type)
- FairChem: "fairchem-uma-s-1p1-omat" (from name and task)

#### Private Methods

##### Setup and Initialization

**`_setup_default_configs(self) → Dict[str, Any]`**

**Purpose:** Initialize default configurations for all supported architectures.

**Process:**
1. Creates instances of system configuration classes (SLURM, Torch, Launch, Memory)
2. Iterates through `MODEL_CONFIG_CLASSES` to create architecture configurations
3. Returns complete dictionary of all default configurations

**Return:** Dictionary mapping section names to configuration objects

##### Configuration Management

**`_update_config(self, section: str, **kwargs) → None`**

**Purpose:** Internal method to update configuration values for specific section.

**Used By:** `apply_overrides()` and `_load_config_file()`

**Parameters:**
- `section`: Configuration section name
- `**kwargs`: Configuration values to update

**Process:**
1. Validates section exists in `self.configs`
2. Retrieves configuration object for section
3. Iterates through provided key-value pairs
4. For valid attributes:
   - Calls `_convert_value_type()` for type conversion
   - Updates attribute using `setattr()`
5. For architecture sections, handles expected nested configurations
6. Issues warnings for unknown attributes
7. Handles special logic (e.g., batch_size/save_interval compatibility)

**Validation Logic:**
- Uses `hasattr()` to check attribute existence
- Uses `_validate_architecture()` for architecture-specific sections
- Skips warnings for expected nested configs in architecture sections

##### Type Conversion

**`_convert_value_type(self, value)`**

**Purpose:** Convert string representations to appropriate Python types.

**Used By:** `_update_config()` for all value assignments

**Parameters:**
- `value`: Value to convert (any type)

**Process:**
1. Returns non-string values unchanged
2. Handles boolean strings ("true"/"false", case-insensitive)
3. Handles null strings ("none"/"null", case-insensitive)
4. Attempts JSON parsing for numbers, lists, dicts
5. Falls back to string if JSON parsing fails

**Return:** Converted value with appropriate Python type

##### Validation

**`_validate_architecture(self, architecture: str) → bool`**

**Purpose:** Validate architecture is supported.

**Used By:** `get_architecture_configs()`, `_update_config()`

**Parameters:**
- `architecture`: Architecture name to validate

**Process:**
1. Converts architecture to lowercase
2. Checks membership in `SUPPORTED_ARCHITECTURES`

**Return:** True if architecture is supported

##### Model Identification

**`_extract_mace_suffix(self, model_name: str) → str`**

**Purpose:** Extract MACE model suffix for identifier generation.

**Used By:** `generate_model_identifier()` for MACE models

**Parameters:**
- `model_name`: MACE model name string

**Process:**
1. Checks for known model types ("omat", "mpa", "mp0", "medium")
2. Returns standardized suffix
3. Falls back to cleaned model name for unknown types

**Return:** Model suffix string for identifier

## Method Interconnections

### Configuration Loading Flow

```
__init__
├── _setup_default_configs()
│   └── Creates all default configuration objects
└── _load_config_file() [if config_file provided]
    ├── Loads JSON from file or uses provided dict
    └── _update_config() [for each section]
        ├── _convert_value_type() [for each value]
        └── _validate_architecture() [for architecture sections]
```

### Configuration Override Flow

```
apply_overrides()
├── Normalizes input format
├── Parses SECTION.KEY=VALUE strings
└── _update_config() [for each override]
    ├── _convert_value_type() [for value conversion]
    └── _validate_architecture() [for architecture validation]
```

### Configuration Retrieval Flow

```
get_architecture_configs()
├── _validate_architecture() [validates input]
├── config.get_architecture_name() [from specific config class]
└── config.get_sectioned_configs() [from specific config class]

get_all_configs()
├── get_architecture_configs() [architecture-specific]
├── get_slurm_configs() [system configs]
├── get_torch_configs()
├── get_launch_configs()
└── get_memory_configs()
```

### Model Identification Flow

```
generate_model_identifier()
├── _validate_architecture() [implicit through config retrieval]
├── config.get_sectioned_configs() [gets relaxer_configs]
└── _extract_mace_suffix() [for MACE models only]
```

### Type System Integration

All configuration classes follow the dataclass pattern and implement the `BaseMLIPConfig` interface:

```
BaseMLIPConfig (Abstract)
├── get_architecture_name() [abstract → implemented by subclasses]
├── get_sectioned_configs() [abstract → implemented by subclasses]
└── to_dict() [concrete → uses dataclasses.asdict()]

Architecture Classes (CHGNet, MACE, FairChem)
├── Inherit all common relaxation parameters
├── Define architecture-specific parameters
├── Implement required abstract methods
└── Return properly sectioned configurations
```

## Usage Examples

### Basic Configuration Loading

```python
from config import MLIPConfigLoader

# Load with defaults
loader = MLIPConfigLoader()

# Load from file
loader = MLIPConfigLoader("my_config.json")

# Load from dictionary
config_dict = {"chgnet": {"model": "0.3.0"}}
loader = MLIPConfigLoader(config_dict)
```

### Configuration Override

```python
# Single override
loader.apply_overrides("chgnet.model=0.2.1")

# Multiple overrides
overrides = [
    "launch.batch_size=500",
    "slurm.walltime_in_hours=24",
    "mace.device=cuda"
]
loader.apply_overrides(overrides)

# From argparse
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--config-override", action="append", nargs="+")
args = parser.parse_args()
loader.apply_overrides(args)
```

### Configuration Retrieval

```python
# Get architecture-specific configs
chgnet_config = loader.get_architecture_configs("chgnet")

# Get complete configuration for workflow
all_configs = loader.get_all_configs("mace")

# Get specific system configs
slurm_config = loader.get_slurm_configs()
launch_config = loader.get_launch_configs()
```

### Example Configuration File Generation

```python
# Create example configuration
loader.create_example_config("example_config.json")

# Generate model identifier
identifier = loader.generate_model_identifier("chgnet")
print(identifier)  # Output: "chgnet-030"
```

## Adding New Architectures

To add support for a new MLIP architecture:

### 1. Create Configuration Class

```python
@dataclass
class NewMLIPConfig(BaseMLIPConfig):
    """New MLIP specific configuration."""
    
    # Add architecture-specific parameters
    custom_param: str = "default_value"
    
    def get_architecture_name(self) -> str:
        return "NewMLIP"
    
    def get_sectioned_configs(self) -> Dict[str, Dict[str, Any]]:
        # Get base relaxation configs
        configs = super().get_sectioned_configs()
        
        # Add architecture-specific configs
        relaxer_configs = {
            "custom_param": self.custom_param,
        }
        
        predict_structure_configs = {
            # Add prediction-specific params if needed
        }
        
        configs.update({
            "relaxer_configs": relaxer_configs,
            "predict_structure_configs": predict_structure_configs
        })
        
        return configs
```

### 2. Register in MLIPConfigLoader

```python
class MLIPConfigLoader:
    MODEL_CONFIG_CLASSES = {
        "chgnet": CHGNetConfig,
        "mace": MACEConfig,
        "fairchem": FairChemConfig,
        "newmlip": NewMLIPConfig,  # Add here
    }
```

### 3. Add Model Identifier Logic

```python
def generate_model_identifier(self, architecture: str, configs: Dict[str, Any] = None) -> str:
    # In identifier_generators dict, add:
    identifier_generators = {
        # ... existing entries ...
        "newmlip": lambda cfg: f"newmlip-{cfg.get('custom_param', 'unknown')}"
    }
```

### 4. Update Type Annotations (Optional)

If using specific type hints, import and use them in the configuration class.

The architecture will then be automatically available through all loader methods with full type conversion, validation, and configuration management support.
