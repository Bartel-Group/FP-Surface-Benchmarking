# ML Interatomic Potential Workflow Framework

A production-ready, extensible framework for running Machine Learning Interatomic Potentials (MLIPs) on large structure databases with High-Performance Computing (HPC) integration. This generalized framework provides a unified, reusable architecture for CHGNet, MACE, and FairChem models with automatic project setup, intelligent batch processing, and comprehensive result collection.

## Table of Contents

- [Overview](#overview)
- [Supported Workflows](#supported-workflows)
- [Generalized Architecture](#generalized-architecture)
- [Prerequisites and Setup](#prerequisites-and-setup)
- [Package Usage](#package-usage)
- [Extending the Framework](#extending-the-framework)
- [Getting Started](#getting-started)
- [Forward Pass Workflow](#forward-pass-workflow)
- [Relaxation Workflow](#relaxation-workflow)
- [Architecture-Specific Guides](#architecture-specific-guides)
- [Configuration Management](#configuration-management)
- [Structure Format Requirements](#structure-format-requirements)
- [Advanced Features](#advanced-features)
- [Troubleshooting](#troubleshooting)
- [Core Components Deep Dive](#core-components-deep-dive)

## Overview

### Supported ML Architectures

- **CHGNet**: Crystal Hamiltonian Graph Neural Network optimized for crystalline materials
- **MACE**: Machine Learning Accelerated Chemistry Engine with multiple pretrained models
- **FairChem**: Meta's Open Catalyst Project models for surface catalysis and materials

### Supported Workflows

- **Forward Pass Workflow**: Single-point energy, force, and stress predictions
- **Relaxation Workflow**: Structure optimization using ML potentials
- **Extensible Framework**: Easy to add new workflow types (MD, optimization, etc.)

### Key Features

- **Generalized Architecture**: 90% code reuse potential for other workflow types (RelaxationWorkflow, OptimizationWorkflow, etc.)
- **Plugin System**: Completion checker functions enable workflow-specific behavior in generic utilities
- **Zero-configuration startup**: Automatic project directory detection and setup
- **Smart structure detection**: Automatic detection of bulk vs slab structure formats
- **Memory optimization**: Reference-based processing handles massive datasets efficiently
- **HPC-native**: Complete SLURM integration with intelligent resource allocation
- **Environment awareness**: Works with existing conda/pip environments without conflicts
- **Production reliability**: Comprehensive error handling, progress tracking, and resumption
- **Result persistence**: Automatic separation of temporary calculations and permanent results
- **Clean separation of concerns**: Specialized utility classes with clear responsibilities
- **Extensible design**: Template-based script generation and configuration system

## Generalized Architecture

The framework has been refactored into a plugin-based architecture that enables easy extension to other workflow types:

### Core Utility Classes

- **SlurmManager**: Generic HPC job management for any workflow type
- **CacheManager**: Centralized cache management with pluggable completion checkers
- **StructureFileUtils**: Structure processing and batch creation utilities
- **MLIPConfigLoader**: Configuration management and model identification
- **ScriptGenerator**: Template-based script generation for multiple workflow types
- **DirectoryManager**: Project directory structure management

### Plugin Architecture

All utility classes accept function parameters for workflow-specific behavior:

```python
# Example: Generic batch job submission with custom completion checker
def my_completion_checker(batch_metadata):
    # Custom logic for checking if batch is complete
    return check_my_workflow_completion(batch_metadata)

slurm_manager.submit_batch_jobs(
    batches=batches,
    batch_completion_checker=my_completion_checker,
    cache_manager=cache_manager
)
```

### Workflow Orchestration

The `ForwardPassWorkflow` class now serves as pure orchestration, delegating all utility functions to appropriate classes:

```python
class ForwardPassWorkflow:
    def __init__(self, config_loader, cache_manager=None):
        # Initialize utility classes
        self.config_loader = config_loader
        self.cache_manager = cache_manager or CacheManager()
        self.slurm_manager = SlurmManager()
        self.structure_utils = StructureFileUtils()
        self.batch_manager = BatchManager(cache_manager=self.cache_manager)
        
    def submit_jobs(self, batches, submit=True):
        # Delegate to generic batch submission with prediction-specific checker
        return self.slurm_manager.submit_batch_jobs(
            batches=batches,
            batch_completion_checker=self.batch_manager.check_batch_completion,
            cache_manager=self.cache_manager,
            submit=submit
        )
```

## Prerequisites and Setup

### Required Dependencies

1. **pydmclab package**: The core machine learning framework

   ```bash
   # Typically installed in ~/bin/pydmclab/
   # Must include hpc_workflows/prediction_calcs module
   ```

2. **Python environment** with the following packages:

   ```bash
   pip install torch tqdm psutil pymatgen
   pip install ujson  # Optional but recommended for faster JSON processing
   ```

3. **SLURM environment** (for HPC execution):
   - Access to SLURM scheduler
   - Environment variables: `$HOME`, `$SCRATCH_GLOBAL` (optional)
   - Appropriate partition access and account permissions

### Verify Installation

Test that the workflow can access required components:

```bash
python prediction_workflow.py --help
```

This should display the complete command-line interface without errors.

## Package Usage

The workflow is designed to be used directly through the main script or imported as a module:

```bash
# Direct usage - run workflow from any directory
python /path/to/forward-pass-workflow/prediction_workflow.py structures.json chgnet
python /path/to/forward-pass-workflow/prediction_workflow.py structures.json chgnet --submit-jobs
python /path/to/forward-pass-workflow/prediction_workflow.py structures.json mace --check-status
python /path/to/forward-pass-workflow/prediction_workflow.py structures.json chgnet --collect-only
```

### Programmatic Usage

```python
# Import and use as a module
from forward_pass_workflow import PredictionWorkflow
from config.mlip_config_loader import MLIPConfigLoader
from utils.cache_manager import CacheManager

# Initialize components
config_loader = MLIPConfigLoader()
cache_manager = CacheManager(no_cache=False)
workflow = PredictionWorkflow(config_loader, cache_manager)

# Run workflow programmatically
architecture = "chgnet"
configs = config_loader.load_configs(architecture)
batches = workflow.create_batches("structures.json", 50, architecture, configs)
job_ids = workflow.submit_jobs(batches, submit=True)
```

## Extending the Framework

The generalized architecture makes it easy to create new workflow types. Here's how to implement a RelaxationWorkflow:

### 1. Create Custom Completion Checker

```python
def relaxation_completion_checker(batch_metadata):
    """Check if relaxation batch is complete."""
    relaxed_file = os.path.join(batch_metadata["batch_dir"], "relaxed_structures.json")
    return os.path.exists(relaxed_file) and os.path.getsize(relaxed_file) > 0
```

### 2. Implement Custom Workflow Class

```python
class RelaxationWorkflow:
    def __init__(self, config_loader: MLIPConfigLoader, cache_manager: CacheManager = None):
        # Initialize shared utility classes
        self.config_loader = config_loader
        self.cache_manager = cache_manager or CacheManager()
        self.slurm_manager = SlurmManager()
        self.structure_utils = StructureFileUtils()
        self.script_generator = ScriptGenerator()
        
        # Add relaxation-specific managers
        self.relaxation_manager = RelaxationManager(cache_manager=self.cache_manager)
    
    def submit_jobs(self, batches: List[Dict], submit: bool = True) -> List[str]:
        """Submit relaxation jobs using generic batch submission."""
        return self.slurm_manager.submit_batch_jobs(
            batches=batches,
            batch_completion_checker=relaxation_completion_checker,
            cache_manager=self.cache_manager,
            submit=submit
        )
    
    def create_batches(self, structure_file, batch_size, architecture, configs):
        """Create batches for relaxation workflow."""
        # Generate model identifier using shared config loader
        model_id = self.config_loader.generate_model_identifier(architecture, configs)
        
        # Create structure index
        structure_index = self.structure_utils.create_structure_index(structure_file)
        
        # Create batches with relaxation-specific naming
        return self.structure_utils.create_batches(
            structure_index, batch_size, f"relaxation_{model_id}", use_data_splitting=True
        )
```

### 3. Add Custom Script Templates

```python
# In utils/script_generator.py - add new template
relaxation_template = """
#!/usr/bin/env python3
# Relaxation calculation script
import os
from pydmclab.hpc_workflows.relaxation_calcs import run_relaxation

def main():
    # Load structures from batch file
    structures = load_batch_structures("{{batch_structure_file}}")
    
    # Initialize relaxation model
    relaxer = initialize_relaxer("{{architecture}}", {{relaxer_configs}})
    
    # Perform relaxations
    results = run_relaxation(relaxer, structures, {{relaxation_configs}})
    
    # Save results
    save_relaxation_results(results, "{{output_file}}")

if __name__ == "__main__":
    main()
"""
```

### 4. Framework Benefits for New Workflows

- **90% Code Reuse**: All utility classes work out-of-the-box
- **Consistent Interface**: Same patterns for job submission, caching, and configuration
- **HPC Integration**: Automatic SLURM integration with resource management
- **Cache Management**: Built-in job tracking and completion status
- **Error Handling**: Production-ready error handling and recovery

## Getting Started

### Quick Start Example

```bash
# Basic workflow execution
python prediction_workflow.py structures.json chgnet

# With job submission
python prediction_workflow.py structures.json chgnet --submit-jobs

# Check status of running jobs
python prediction_workflow.py structures.json chgnet --check-status

# Collect results only
python prediction_workflow.py structures.json chgnet --collect-only
```

### Configuration Override Examples
python prediction_workflow.py structures.json chgnet --submit-jobs \
  --config-override "launch.batch_size=1000" "slurm.walltime_in_hours=6"

# Use JSON dictionary for multiple overrides
python prediction_workflow.py structures.json chgnet --submit-jobs \
  --config-override '{"launch.batch_size": 500, "slurm.partition": "gpu", "slurm.account": "myaccount"}'

# Load base config and override specific values
python prediction_workflow.py structures.json chgnet --submit-jobs \
  --config-file base_config.json \
  --config-override "launch.batch_size=2000"
```

### Configuration Management

The workflow uses a unified configuration system with the `MLIPConfigLoader` class handling all configuration operations:

```python
from config.mlip_config_loader import MLIPConfigLoader

# Initialize loader
loader = MLIPConfigLoader()

# Load configuration from file
loader.load_config_file("my_config.json")

# Apply configuration overrides
loader.apply_overrides(["launch.batch_size=1000", "slurm.walltime_in_hours=24"])

# Apply JSON dictionary overrides
loader.apply_overrides(['{"memory.max_memory_gb": 16.0, "torch.num_intraop_threads": 8}'])

# Update specific configuration values
loader.update_config("slurm", walltime_in_hours=12, partition="gpu")
loader.update_config("launch", batch_size=1000)

# Get all configurations for an architecture
configs = loader.get_all_configs("chgnet")
```

All configuration management (file loading, overrides, validation) is now handled entirely within the `MLIPConfigLoader` class, providing better encapsulation and easier testing. The loader automatically validates configurations and provides helpful feedback on what was loaded or any issues encountered.

### Using Programmatically

You can also import and use the workflow components directly in your own scripts:

```python
import sys
from pathlib import Path

# Add the workflow package to Python path
workflow_dir = Path("/home/cbartel/shared/projects/ocp/oc22/scripts/forward-pass-workflow")
sys.path.insert(0, str(workflow_dir))

# Import the workflow components
from forward_pass_workflow import PredictionWorkflow
from config.mlip_config_loader import MLIPConfigLoader

# Initialize with configuration file and overrides
config_loader = MLIPConfigLoader()
config_loader.load_config_file("my_config.json")

# Apply runtime overrides
config_loader.apply_overrides([
    "launch.batch_size=2000",
    '{"slurm.walltime_in_hours": 24, "memory.max_memory_gb": 16.0}'
])

# Create and run workflow
workflow = PredictionWorkflow(config_loader)

results = workflow.run_workflow(
    structure_file="structures.json",
    architecture="chgnet",
    submit_jobs=True
)
```

### Main Script Options

```bash
# Basic usage
python prediction_workflow.py STRUCTURE_FILE ARCHITECTURE [OPTIONS]

# Available options:
--submit-jobs           # Create files and submit to SLURM
--collect-only          # Only collect results from existing batches
--check-status          # Check status of existing workflow
--resubmit-failed       # Resubmit only failed batches
--force-regenerate      # Force regeneration of all files
--working-dir PATH      # Specify custom working directory
--config-file PATH      # Load configuration from JSON file
--config-override       # Override specific configuration values
--no-auto-setup        # Disable automatic directory setup
```

### Job Naming Convention

The package uses a smart naming convention: `{model_id}-{structure_type}-batch_{number:03d}`

Examples:
- `chgnet-030-bulk-batch_000`
- `mace-omat-slab-batch_001`
- `fairchem-oc22-bulk-batch_002`

### Centralized Configuration

All configurations are now stored centrally in `workflow_metadata.json`. The prediction scripts read configs from this metadata file at runtime, eliminating the need to embed large config dictionaries in every script.

## Getting Started from Scratch

### Starting Scenario

You have:

- **Project directory**: An empty directory where you want to run predictions
- **Structure file(s)**: JSON files containing bulk and/or slab structures in the correct format
- **HPC access**: Access to a SLURM-enabled cluster

### Step 1: Set Up Your Project

Navigate to your desired project location and create the workflow structure:

```bash
# Create your project directory
mkdir my-mlip-predictions
cd my-mlip-predictions

# Copy the workflow scripts to a 'scripts' subdirectory
mkdir scripts
cp /path/to/forward-pass-workflow/* scripts/

# The workflow will automatically create parallel 'data' and 'calcs' directories
```

**Automatic Directory Structure**:
The workflow follows pydmclab conventions and will automatically create:

```
my-mlip-predictions/
├── scripts/              # Workflow scripts (you create this)
│   ├── prediction_workflow.py
│   ├── config/
│   │   ├── mlip_config_loader.py
│   │   └── mlip_config_base.py
│   ├── utils/
│   │   ├── slurm_manager.py
│   │   ├── structure_file_utils.py
│   │   └── script_generator.py
│   ├── templates/
│   │   ├── prediction_script_template.py
│   │   └── slurm_script_template.sh
│   └── README.md
├── data/                 # Results storage (auto-created on home filesystem)
│   ├── consolidated_results.json
│   ├── workflow_metadata.json
│   └── results_summary.json
└── calcs/                # Temporary calculations (auto-created on scratch)
    ├── batch_000/
    ├── batch_001/
    └── ...
```

### Step 2: Verify Structure Format

Ensure your structure JSON files are in the correct format:

**For Bulk Structures** (`[composition][mpid]` format):

```json
{
  "TiO2": {
    "mp-2657": {
      "@module": "pymatgen.core.structure",
      "@class": "Structure",
      "charge": 0.0,
      "lattice": {...},
      "sites": [...]
    }
  }
}
```

**For Slab Structures** (`[composition][mpid][miller][termination][step]` format):

```json
{
  "TiO2": {
    "mp-2657": {
      "001": {
        "1": {
          "0": {
            "@module": "pymatgen.core.structure",
            "@class": "Structure",
            "charge": 0.0,
            "lattice": {...},
            "sites": [...]
          }
        }
      }
    }
  }
}
```

The workflow automatically detects the format based on the `@module` keys and nesting structure.

## Step-by-Step Workflow Execution

### Phase 1: Configuration and Setup

#### Create Base Configuration

```bash
cd scripts
python prediction_workflow.py --create-example-config ../config.json
```

This creates a comprehensive configuration file with all options documented. Edit as needed for your specific requirements.

#### Test Setup

Always start without job submission to verify everything is configured correctly:

```bash
python prediction_workflow.py /path/to/structures.json chgnet \
    --config-file ../config.json \
    --max-structures 10
```

**What this does**:

- Tests structure file format detection
- Validates pydmclab installation
- Calculates optimal batch sizes
- Creates directory structure
- Generates scripts without submitting jobs
- Shows exactly what would be executed

### Phase 2: Job Submission

#### Submit Production Jobs

Once the setup test succeeds, submit the actual jobs:

```bash
python prediction_workflow.py /path/to/structures.json chgnet \
    --config-file ../config.json \
    --submit-jobs
```

**What happens**:

1. **Structure Analysis**: Automatically detects bulk vs slab format
2. **Memory Optimization**: Calculates optimal batch size based on available memory
3. **Batch Creation**: Creates reference-based batches (no structure duplication)
4. **Script Generation**: Creates prediction and SLURM scripts for each batch
5. **Job Submission**: Submits all batches to SLURM scheduler
6. **Metadata Storage**: Saves workflow metadata to both scratch and permanent storage

#### Monitor Job Progress

```bash
# Check SLURM queue status
squeue -u $USER

# Check workflow-specific status
python prediction_workflow.py /path/to/structures.json chgnet --collect-only
```

### Phase 3: Result Collection

#### Automatic Collection

Once jobs complete, collect all results:

```bash
python prediction_workflow.py /path/to/structures.json chgnet \
    --config-file ../config.json \
    --collect-only
```

**Collection Process**:

1. **Batch Discovery**: Automatically finds all completed batches
2. **Result Aggregation**: Consolidates results from all batches
3. **Data Validation**: Checks for missing or corrupted results
4. **Persistent Storage**: Saves consolidated results to permanent data directory
5. **Summary Generation**: Creates detailed completion reports

#### Verify Results

```bash
# Check the data directory for results
ls -la ../data/

# Files created:
# - consolidated_results.json: All prediction results
# - workflow_metadata.json: Complete workflow configuration and status  
# - results_summary.json: Summary statistics and completion rates
# - collection_report.json: Detailed collection process information
```

## Relaxation Workflow

The relaxation workflow provides structure optimization capabilities using the same infrastructure as the forward pass workflow. Instead of performing single-point energy predictions, it performs full structural relaxations to find equilibrium geometries.

### Quick Start - Relaxation

```bash
# Basic relaxation with CHGNet
python relax_workflow.py structures.json chgnet --submit-jobs

# Relaxation with custom configuration
python relax_workflow.py structures.json mace \
    --config-file custom_config.json \
    --scratch-dir /tmp/my_relaxations \
    --submit-jobs

# Collect relaxation results
python relax_workflow.py structures.json chgnet --collect-only
```

### Key Differences from Forward Pass

1. **Method**: Uses `relax()` instead of `predict_structure()`
2. **Outputs**: Returns optimized structures and trajectories
3. **Time**: Significantly longer runtime per structure
4. **Configuration**: Uses relaxation-specific parameters (max_steps, tolerance, etc.)

### Relaxation Configuration

The relaxation workflow uses the same configuration file format but reads from the `relaxation_configs` section:

```json
{
  "relaxation_configs": {
    "chgnet": {
      "use_device": "cuda",
      "max_steps": 200,
      "force_tolerance": 0.05,
      "stress_tolerance": 0.05
    },
    "mace": {
      "device": "cuda",
      "max_steps": 300,
      "ftol": 0.01,
      "gtol": 0.001
    }
  }
}
```

### Example Workflow

```bash
# 1. Submit relaxation jobs
python relax_workflow.py my_structures.json chgnet \
    --scratch-dir /scratch/relaxations \
    --submit-jobs

# 2. Monitor progress
squeue -u $USER
python relax_workflow.py my_structures.json chgnet --collect-only

# 3. Collect results when complete
python relax_workflow.py my_structures.json chgnet --collect-only

# 4. Check results
ls -la ../data/
# Files created:
# - consolidated_relaxation_results.json: All relaxed structures
# - workflow_metadata.json: Workflow configuration and status
# - results_summary.json: Summary statistics
```

### Output Format

Relaxation results include:

- **relaxed_structure**: Final optimized structure
- **trajectory**: Full optimization trajectory (if enabled)
- **energy**: Final energy after relaxation
- **forces**: Final forces on atoms
- **convergence**: Whether optimization converged

## Workflow Comparison

| Feature | Forward Pass | Relaxation |
|---------|-------------|------------|
| **Primary Function** | Single-point energy predictions | Structure optimization |
| **Method Used** | `predict_structure()` | `relax()` |
| **Runtime** | Fast (~seconds per structure) | Slow (~minutes per structure) |
| **Output** | Energy, forces at initial geometry | Optimized geometry + energy |
| **Use Cases** | Energy landscapes, quick screening | Equilibrium structures, stability |
| **Resource Requirements** | Low memory, short jobs | Higher memory, longer jobs |
| **Batch Size** | Larger batches possible | Smaller batches recommended |

### When to Use Each Workflow

**Forward Pass Workflow**:
- Screening large numbers of structures
- Computing energy landscapes
- Quick feasibility studies
- Comparing energies at fixed geometries

**Relaxation Workflow**:
- Finding equilibrium structures
- Studying structural stability
- Preparing structures for further calculations
- Computing formation energies accurately

## Architecture-Specific Guides

### CHGNet: Crystal Structure Predictions

CHGNet is optimized for bulk crystalline materials and provides fast, accurate predictions.

#### Configuration

```json
{
  "chgnet": {
    "model": "0.3.0",
    "stress_weight": 0.006242,
    "on_isolated_atoms": "warn",
    "task": "efsm",
    "return_site_energies": false,
    "batch_size": 16,
    "verbose": true
  }
}
```

#### Step-by-Step CHGNet Workflow

```bash
# 1. Create CHGNet-optimized configuration
python prediction_workflow.py --create-example-config chgnet_config.json

# 2. Edit configuration for CHGNet specifics
# - Set appropriate batch_size based on structure complexity
# - Configure SLURM resources (typically CPU-only)

# 3. Test with small dataset
python prediction_workflow.py structures.json chgnet \
    --config-file chgnet_config.json \
    --max-structures 100

# 4. Submit production jobs
python prediction_workflow.py structures.json chgnet \
    --config-file chgnet_config.json \
    --submit-jobs

# 5. Monitor and collect
# (Check squeue regularly, then collect when complete)
python prediction_workflow.py structures.json chgnet \
    --config-file chgnet_config.json \
    --collect-only
```

#### CHGNet-Specific Tips

- **Memory**: CHGNet is memory-efficient; larger batch sizes (100-500) work well
- **Speed**: Very fast predictions; suitable for large-scale screening
- **Accuracy**: Excellent for bulk crystals, good for simple surfaces
- **Hardware**: Runs efficiently on CPU; GPU not required

### MACE: High-Accuracy Predictions

MACE provides state-of-the-art accuracy with multiple specialized models available.

#### Available MACE Models

The workflow supports all MACE pretrained models:

- **mediumomat0**: OMAT model (default, recommended for general use)
- **mediummpa0**: MPA model (high accuracy for diverse materials)
- **small**, **medium**, **large**: Original MACE-MP models
- **Foundation models**: PBE and r2SCAN functionals
- **Custom models**: Local .pt files

#### Configuration

```json
{
  "mace": {
    "models": "mediumomat0",
    "default_dtype": "auto",
    "device": "cpu",
    "compile_mode": null,
    "fullgraph": true,
    "enable_cueq": false,
    "remake_cache": false
  }
}
```

#### Step-by-Step MACE Workflow

```bash
# 1. Check available MACE models
python -c "
from config.mlip_config_loader import MLIPConfigLoader
loader = MLIPConfigLoader()
models = loader.list_available_models()
print('Available MACE models:', models['mace'])
"

# 2. Configure for your specific model
python prediction_workflow.py --create-example-config mace_config.json
# Edit mace_config.json to set your desired model

# 3. Test model loading and batch sizing
python prediction_workflow.py structures.json mace \
    --config-file mace_config.json \
    --max-structures 50

# 4. Submit with appropriate resources
python prediction_workflow.py structures.json mace \
    --config-file mace_config.json \
    --submit-jobs

# 5. Collect results
python prediction_workflow.py structures.json mace \
    --config-file mace_config.json \
    --collect-only
```

#### MACE-Specific Tips

- **Model Selection**: Use `mediumomat0` for general materials, `mediummpa0` for high accuracy
- **Memory**: More memory-intensive; use smaller batch sizes (50-200)
- **Caching**: Models are automatically cached locally on first use
- **Performance**: Best accuracy but slower than CHGNet
- **Hardware**: Benefits from GPU acceleration but works well on CPU

### FairChem: Surface and Catalysis Focus

FairChem models are specialized for surface chemistry and catalysis applications.

#### Available FairChem Models

- **uma-s-1, uma-m-1, uma-l-1**: UMA models (small, medium, large)
- **EquiformerV2 models**: Various sizes for different accuracy/speed tradeoffs
- **GemNet models**: Graph-based architectures
- **SchNet models**: Continuous-filter convolutional networks

#### Configuration

```json
{
  "fairchem": {
    "name_or_path": "uma-s-1",
    "task_name": "omat",
    "inference_settings": "default",
    "device": null,
    "seed": 42,
    "optimizer": "FIRE",
    "fmax": 0.1,
    "steps": 500,
    "batch_size": 16
  }
}
```

#### Step-by-Step FairChem Workflow

```bash
# 1. Configure for FairChem
python prediction_workflow.py --create-example-config fairchem_config.json
# Edit to select specific FairChem model

# 2. Test FairChem model loading
python prediction_workflow.py structures.json fairchem \
    --config-file fairchem_config.json \
    --max-structures 25

# 3. Submit jobs (potentially GPU-enabled)
python prediction_workflow.py structures.json fairchem \
    --config-file fairchem_config.json \
    --submit-jobs

# 4. Collect results
python prediction_workflow.py structures.json fairchem \
    --config-file fairchem_config.json \
    --collect-only
```

#### FairChem-Specific Tips

- **Surface Focus**: Optimized for slab structures and surface chemistry
- **GPU Acceleration**: Benefits significantly from GPU resources
- **Memory**: Moderate memory requirements; batch sizes 25-100 typically work well
- **Accuracy**: Excellent for surface phenomena and adsorption

## Configuration Management

### Complete Configuration Structure

The workflow uses a hierarchical configuration system with five main sections:

#### SLURM Configuration

```json
{
  "slurm": {
    "total_nodes": 1,
    "cores_per_node": 16,
    "walltime_in_hours": 12,
    "mem_per_core_in_MB": 3900,
    "partition": "msismall,msidmc",
    "account": "cbartel",
    "gres": null
  }
}
```

#### Launch Configuration

```json
{
  "launch": {
    "batch_size": 300,
    "save_interval": 25,
    "start_index": 0
  }
}
```

#### Memory Management

```json
{
  "memory": {
    "max_memory_gb": 8.0,
    "chunk_size": 1000,
    "gc_frequency": 10
  }
}
```

#### PyTorch Settings

```json
{
  "torch": {
    "num_intraop_threads": null,
    "num_interop_threads": null
  }
}
```

#### Architecture-Specific Settings

Each architecture (chgnet, mace, fairchem) has its own configuration section with model-specific parameters.

### Command-Line Configuration Options

The workflow provides multiple flexible ways to customize configurations:

#### 1. Individual Parameter Overrides

Override specific configuration values using the `SECTION.KEY=VALUE` format:

```bash
# Override individual settings
python forward_pass_workflow.py structures.json chgnet --submit-jobs \
    --config-override "launch.batch_size=500" "slurm.walltime_in_hours=8"

# Use different model version
python forward_pass_workflow.py structures.json chgnet --submit-jobs \
    --config-override "chgnet.model=0.2.0" "chgnet.use_device=cuda"
```

#### 2. Custom Configuration Files

Use a custom JSON configuration file to override multiple settings:

```bash
# Create custom config file
cat > my_config.json << 'EOF'
{
  "launch": {
    "batch_size": 200,
    "save_interval": 50
  },
  "slurm": {
    "walltime_in_hours": 10,
    "cpus_per_task": 32,
    "partition": "gpu"
  },
  "chgnet": {
    "model": "0.2.0",
    "use_device": "cuda"
  }
}
EOF

# Use the custom config file
python forward_pass_workflow.py structures.json chgnet --submit-jobs \
    --config-file my_config.json
```

#### 3. JSON Dictionary Format

Pass multiple overrides as a JSON dictionary:

```bash
# JSON dictionary format for multiple overrides
python forward_pass_workflow.py structures.json chgnet --submit-jobs \
    --config-override '{"launch.batch_size": 300, "slurm.walltime_in_hours": 6, "chgnet.model": "0.1.0"}'
```

#### 4. Combined Approaches

Combine config files with overrides for maximum flexibility. Command-line overrides take precedence:

```bash
# Config file provides base settings, overrides customize specific values
python forward_pass_workflow.py structures.json chgnet --submit-jobs \
    --config-file base_config.json \
    --config-override "launch.batch_size=1000" \
    --config-override '{"slurm.partition": "gpu"}'
```

#### Configuration Precedence Rules

1. **Default configurations** (lowest priority)
2. **Custom config file** (via `--config-file`)
3. **Command-line overrides** (highest priority, via `--config-override`)

This allows you to set base configurations in a file and override specific values as needed.

### Legacy Command-Line Overrides

For backward compatibility, the old-style overrides are still available:

```bash
python forward_pass_workflow.py structures.json mace \
    --batch-size 150 \
    --max-memory-gb 16
```

### Environment-Aware Defaults

The workflow automatically adapts to your environment:

- **Home Directory**: Detected from `$HOME` environment variable
- **Scratch Storage**: Uses `$SCRATCH_GLOBAL` if available, falls back to standard locations
- **User Detection**: Automatically extracts username for directory creation
- **SLURM Integration**: Detects available partitions and resources

## Structure Format Requirements

### Critical Format Requirements

1. **PyMatGen Serialization**: All structures must be serialized pymatgen Structure objects
2. **@module Key**: Must contain `"@module": "pymatgen.core.structure"`
3. **Consistent Nesting**: Follow exactly the bulk or slab hierarchy patterns
4. **Complete Structure Data**: Include lattice, sites, and all required pymatgen fields

### Bulk Format Validation

```python
# Example validation for bulk format
{
  "composition_string": {
    "materials_project_id": {
      "@module": "pymatgen.core.structure",
      "@class": "Structure",
      # ... complete pymatgen structure data
    }
  }
}
```

### Slab Format Validation

```python
# Example validation for slab format  
{
  "composition_string": {
    "materials_project_id": {
      "miller_index": {
        "termination_string": {
          "step_string": {
            "@module": "pymatgen.core.structure",
            "@class": "Structure", 
            # ... complete pymatgen structure data
          }
        }
      }
    }
  }
}
```

### Format Detection Algorithm

The workflow uses a sophisticated detection algorithm:

1. **Sample Reading**: Reads structure file header to avoid loading large files
2. **Hierarchy Analysis**: Traverses the JSON structure to identify nesting patterns
3. **@module Detection**: Looks for pymatgen structure markers at appropriate levels
4. **Format Classification**: Classifies as bulk (shallow nesting) or slab (deep nesting)
5. **Validation**: Confirms format consistency across multiple samples

## Advanced Features

### Memory Optimization Strategies

#### Reference-Based Processing

Instead of loading all structures into memory, the workflow:

1. **Creates Indexes**: Maps structure identifiers to file locations
2. **Streams Processing**: Loads structures on-demand during prediction
3. **Immediate Cleanup**: Releases structure data after processing each item
4. **Batch Optimization**: Calculates optimal batch sizes based on available memory

#### Intelligent Batch Sizing

```python
# Automatic batch size calculation considers:
# - Available system memory
# - Structure complexity estimates  
# - Model memory requirements
# - SLURM resource allocations
```

### HPC Integration Features

#### Environment Awareness

The workflow automatically:

- Detects activated conda/pip environments
- Avoids module conflicts by not loading additional modules
- Uses existing Python installations and package environments
- Preserves environment variables and PATH settings

#### Resource Optimization

- **Dynamic Allocation**: Calculates memory requirements based on structure count
- **Partition Selection**: Chooses appropriate SLURM partitions automatically
- **GPU Detection**: Automatically requests GPU resources when beneficial
- **Load Balancing**: Distributes work evenly across available resources

#### Progress Tracking and Resumption

- **Incremental Processing**: Each batch saves results independently
- **Automatic Resumption**: Skips already-completed structures on restart
- **Progress Reporting**: Real-time progress tracking with tqdm
- **Error Isolation**: Failed structures don't affect successful ones

### Multi-Architecture Workflows

#### Running Multiple Architectures on Same Dataset

```bash
# Run all three architectures on the same structures
for arch in chgnet mace fairchem; do
  python forward_pass_workflow.py structures.json $arch \
    --working-dir ./predictions_$arch \
    --submit-jobs
done

# Collect all results
for arch in chgnet mace fairchem; do
  python forward_pass_workflow.py structures.json $arch \
    --working-dir ./predictions_$arch \
    --collect-only
done
```

#### Comparative Analysis Setup

```bash
# Create comparative analysis directory
mkdir comparative_analysis
cd comparative_analysis

# Set up architecture-specific subdirectories
mkdir chgnet_results mace_results fairchem_results

# Run workflows with organized output
python ../prediction_workflow.py ../structures.json chgnet \
    --working-dir ./chgnet_results \
    --submit-jobs
```

## Troubleshooting

### Common Installation Issues

#### pydmclab Import Errors

```bash
# Error: ImportError: No module named 'pydmclab'
# Solution: Verify pydmclab path
echo $HOME/bin/pydmclab
ls -la $HOME/bin/pydmclab/

# The workflow automatically adds this path, but check it exists
```

#### Missing Dependencies

```bash
# Error: ImportError: No module named 'torch'
# Solution: Install required packages
pip install torch tqdm psutil pymatgen

# For better performance:
pip install ujson
```

### Workflow Execution Issues

#### Structure Format Problems

```bash
# Error: "No structures found" or "Invalid format"
# Solution: Validate structure format

python -c "
import json
with open('structures.json') as f:
    data = json.load(f)
    
# Check for required keys
sample = next(iter(data.values()))
print('Sample structure keys:', list(sample.keys()))

# Look for @module in structures
for comp in data:
    for mpid in data[comp]:
        if '@module' in data[comp][mpid]:
            print(f'Found bulk format: {comp}/{mpid}')
        else:
            print(f'Checking nested format: {comp}/{mpid}')
"
```

#### Memory and Resource Issues

```bash
# Error: Out of memory during batch processing
# Solution: Reduce batch size
python forward_pass_workflow.py structures.json chgnet \
    --batch-size 50 \
    --max-memory-gb 4

# Error: SLURM job failed with memory error
# Edit config.json to increase memory allocation:
{
  "slurm": {
    "mem_per_core_in_MB": 7800  // Increase from default 3900
  }
}
```

#### Job Submission Failures

```bash
# Error: sbatch command failed
# Check SLURM account and partition access
sinfo  # Check available partitions
sacctmgr show assoc user=$USER  # Check account access

# Verify SLURM script generation
python forward_pass_workflow.py structures.json chgnet --dry-run
# Check generated scripts in working directory
```

### Performance Optimization

#### Optimizing Batch Sizes

```bash
# Start with automatic sizing
python forward_pass_workflow.py structures.json chgnet

# Monitor memory usage during test run  
python forward_pass_workflow.py structures.json chgnet \
    --max-structures 10

# Adjust based on observed performance
python forward_pass_workflow.py structures.json chgnet \
    --batch-size 200 \  # Increase if memory allows
    --submit-jobs
```

#### Hardware-Specific Tuning

For **CPU-intensive** workloads (CHGNet):

```json
{
  "slurm": {
    "cores_per_node": 32,
    "mem_per_core_in_MB": 2000
  },
  "torch": {
    "num_intraop_threads": 8
  }
}
```

For **GPU-accelerated** workloads (MACE, FairChem):

```json
{
  "slurm": {
    "partition": "gpu",
    "gres": "gpu:1",
    "cores_per_node": 8
  },
  "mace": {
    "device": "cuda"
  }
}
```

## Core Components Deep Dive

### Generalized Utility Classes

#### SlurmManager
**Purpose**: Generic HPC job management for any workflow type
**Key Features**:
- `submit_batch_jobs()`: Accepts completion checker functions for workflow flexibility
- Consolidated job submission logic with working directory support
- Generic resource allocation and queue management

#### CacheManager  
**Purpose**: Centralized cache management with pluggable completion checkers
**Key Features**:
- `load_job_cache()` / `save_job_cache()`: Persistent job cache management
- `refresh_completion_cache()`: Takes completion checker function as parameter
- TTL-based queue status caching and batch reference caching
- Generic cache cleanup with configurable policies

#### StructureFileUtils
**Purpose**: Structure processing and batch creation utilities
**Key Features**:
- `create_structure_index()`: Memory-efficient structure indexing
- `create_batches_with_data()`: Optimized batch creation with data splitting
- `detect_structure_format()`: Automatic bulk vs slab format detection
- Reusable across all structure-based workflows

#### MLIPConfigLoader
**Purpose**: Configuration management and model identification
**Key Features**:
- `generate_model_identifier()`: Creates unique model identifiers from configs
- `get_all_configs()`: Architecture-agnostic configuration loading
- `validate_architecture()`: Unified architecture validation
- Template-based configuration system for extensibility

#### ScriptGenerator
**Purpose**: Template-based script generation for multiple workflow types
**Key Features**:
- Configurable templates for different workflow types
- Dynamic placeholder substitution
- Extensible template system for new workflows

### PredictionWorkflow Class (Orchestration Layer)

The main workflow class now serves as pure orchestration, delegating to utility classes:

#### Key Architectural Changes

- **Delegation Pattern**: All utility functions delegated to appropriate classes
- **Plugin Integration**: Uses completion checker functions for batch management  
- **Shared Resources**: Utility classes shared across workflow instances
- **Clean Interfaces**: Clear separation between orchestration and implementation

#### Core Methods

- **`create_batches()`**: Delegates to StructureFileUtils with model identification
- **`submit_jobs()`**: Delegates to SlurmManager with prediction-specific completion checker
- **`check_status()`**: Uses CacheManager with pluggable completion checking
- **`collect_results()`**: Orchestrates result collection using multiple utility classes

#### Workflow-Specific Logic

The workflow retains only prediction-specific logic:
- Prediction result validation and aggregation
- Prediction-specific error handling and recovery
- Prediction output format management

The main orchestrator class that handles the complete workflow:

#### Core Workflow Methods

1. **`setup_project_directories()`**: Automatically creates pydmclab-style directory structure
2. **`detect_structure_format()`**: Analyzes structure files to determine bulk vs slab format
3. **`create_structure_index()`**: Creates memory-efficient indexes of all structures
4. **`calculate_optimal_batch_size()`**: Determines optimal batch size based on memory constraints
5. **`create_batches()`**: Creates reference-based batches for parallel processing
6. **`create_prediction_script()`**: Generates Python prediction scripts for each batch
7. **`create_slurm_script()`**: Creates SLURM submission scripts with proper resource allocation
8. **`submit_jobs()`**: Submits all batches to SLURM scheduler
9. **`collect_results()`**: Consolidates results from all completed batches

#### Memory Management

Advanced memory management features:

```python
# Reference-based processing
structure_index = {
    "structure_paths": {
        "TiO2_mp-2657": ["TiO2", "mp-2657"],  # Path only, no structure data
    }
}

# On-demand loading during prediction
structure = get_structure_by_path(source_data, path)
results = predict_structure(relaxer, structure, configs)
# Structure immediately eligible for garbage collection
```

#### Error Handling and Recovery

Comprehensive error handling:

- Individual structure failures don't affect batch completion
- Automatic retry logic for transient failures
- Detailed error logging for debugging
- Graceful degradation when optional components fail

### Prediction Script Generation

The workflow dynamically generates prediction scripts for each batch:

#### Generated Script Features

1. **Environment Setup**: Adds pydmclab to path and handles imports
2. **Configuration Embedding**: Embeds complete configuration in script
3. **Progress Tracking**: Includes tqdm progress bars
4. **Incremental Saving**: Saves results periodically to prevent data loss
5. **Error Handling**: Comprehensive try/catch blocks
6. **Memory Management**: Strategic garbage collection

#### Script Template Structure

```python
# Generated script includes:
# - Complete configuration embedding
# - pydmclab import handling  
# - Model initialization
# - Structure streaming and processing
# - Incremental result saving
# - Progress tracking
# - Error handling and logging
```

### SLURM Integration

#### Dynamic Script Generation

SLURM scripts are generated with:

- **Resource Calculation**: Memory and CPU allocation based on batch size
- **Environment Preservation**: Maintains activated environments
- **Output Management**: Organized log files for debugging
- **Job Dependencies**: Optional dependency management for large workflows

#### Resource Optimization

```python
# Automatic resource calculation
memory_needed = batch_size * estimated_memory_per_structure
cores_optimal = min(cores_available, batch_size // structures_per_core)
walltime_estimate = (batch_size * time_per_structure) * safety_factor
```

### Result Collection and Analysis

#### Consolidation Process

The collection process:

1. **Batch Discovery**: Automatically finds all batch directories
2. **Result Validation**: Checks for corrupted or incomplete results
3. **Data Aggregation**: Merges results from all batches
4. **Metadata Preservation**: Maintains provenance and configuration information
5. **Summary Generation**: Creates comprehensive completion reports

#### Output File Structure

```
data/
├── consolidated_results.json    # All prediction results
├── workflow_metadata.json      # Complete workflow configuration and status
├── results_summary.json        # Summary statistics and completion rates
└── collection_report.json      # Detailed collection process information
```

#### Statistical Reporting

Automatic generation of:

- Completion rates per batch
- Error summaries and categorization
- Performance metrics (structures/hour)
- Resource utilization statistics
- Quality metrics (when applicable)

## Example Workflows and Use Cases

### Large-Scale Materials Screening

For screening thousands of materials:

```bash
# Configure for high-throughput processing
python forward_pass_workflow.py --create-example-config screening_config.json

# Edit config for screening optimization:
{
  "launch": {
    "batch_size": 500,
    "save_interval": 50
  },
  "slurm": {
    "walltime_in_hours": 24,
    "mem_per_core_in_MB": 2000
  }
}

# Submit large-scale screening
python forward_pass_workflow.py bulk_materials.json chgnet \
    --config-file screening_config.json \
    --submit-jobs
```

### High-Accuracy Surface Studies

For detailed surface chemistry analysis:

```bash
# Configure for accuracy over speed
{
  "launch": {
    "batch_size": 50,
    "save_interval": 10
  },
  "mace": {
    "models": "mediummpa0"
  },
  "slurm": {
    "walltime_in_hours": 48,
    "partition": "gpu",
    "gres": "gpu:1"
  }
}

# Run high-accuracy predictions
python forward_pass_workflow.py slab_surfaces.json mace \
    --config-file accuracy_config.json \
    --submit-jobs
```

### Comparative Method Studies

For comparing different ML potentials:

```bash
# Create separate workflows for each method
methods=("chgnet" "mace" "fairchem")

for method in "${methods[@]}"; do
  python forward_pass_workflow.py structures.json $method \
    --working-dir ./comparison_$method \
    --batch-size 100 \
    --submit-jobs
done

# Collect and compare results
for method in "${methods[@]}"; do
  python forward_pass_workflow.py structures.json $method \
    --working-dir ./comparison_$method \
    --collect-only
done
```

## Architectural Design & Separation of Concerns

The Forward Pass Workflow has been designed with clean architecture principles, featuring separated utility classes for better maintainability, testability, and reusability.

### Architecture Overview

The workflow follows a modular design with clear separation of concerns:

```
PredictionWorkflow (Main Orchestrator)
├── MLIPConfigLoader (Configuration Management)
├── SlurmManager (HPC Job Management)
├── StructureFileUtils (File Analysis)
└── ScriptGenerator (Script Creation)
```

### Core Classes

#### `PredictionWorkflow` - Main Orchestrator
- **Purpose**: Workflow orchestration and high-level job management
- **Responsibilities**: 
  - Project setup and directory management
  - Batch creation and workflow coordination
  - Result collection and status monitoring
- **Public Methods**: `run_workflow()`, `setup_project_directories()`, `create_batches()`, `submit_jobs()`, `collect_results()`
- **Private Methods**: `_get_memory_usage()`, `_generate_model_identifier()`, `_check_batch_completion()`

#### `MLIPConfigLoader` - Configuration Management
- **Purpose**: Unified configuration handling for all ML architectures
- **Responsibilities**:
  - Loading and validating configuration files
  - Managing architecture-specific settings
  - Applying configuration overrides
- **Key Methods**: `load_config_file()`, `apply_overrides()`, `get_all_configs()`, `validate_architecture()`
- **Private Methods**: `_update_config()` for internal configuration updates

#### `SlurmManager` - HPC Job Management
- **Purpose**: SLURM-specific job operations and queue management
- **Responsibilities**:
  - Job submission and status monitoring
  - Queue analysis and job tracking
  - SLURM command execution and parsing
- **Key Methods**: `submit_job()`, `check_queue()`, `check_job_status()`
- **Private Methods**: `_parse_squeue_output()` for internal command parsing

#### `StructureFileUtils` - File Analysis & Detection
- **Purpose**: Efficient structure file analysis and format detection
- **Responsibilities**:
  - Memory-efficient JSON structure analysis
  - Bulk vs slab format detection
  - File parsing and content analysis
- **Key Methods**: `detect_structure_format()`, `detect_json_structure_efficiently()`
- **Private Methods**: `_analyze_parsed_sample()`, `_extract_sample_keys()`, `_estimate_nesting_depth()`

#### `ScriptGenerator` - Script Creation
- **Purpose**: Dynamic generation of prediction and SLURM scripts
- **Responsibilities**:
  - Creating architecture-specific prediction scripts
  - Generating SLURM submission scripts
  - Template management and customization
- **Key Methods**: `create_prediction_script()`, `create_slurm_script()`
- **Private Methods**: `_generate_script_header()`, `_generate_script_body()`, `_generate_slurm_header()`

### Design Benefits

#### **🎯 Single Responsibility Principle**
- Each class has a clear, focused purpose
- Utilities can be tested and maintained independently
- Easier to debug and extend specific functionality

#### **🔄 Reusability**
- `SlurmManager` can be used in other HPC workflows
- `StructureFileUtils` is useful for any structure analysis project
- `ScriptGenerator` can create scripts for different ML frameworks

#### **🧪 Testability**
- Each utility class can be unit tested independently
- Easy to mock dependencies for isolated testing
- Clear interfaces make integration testing straightforward

#### **🚀 Extensibility**
- Adding new ML architectures requires minimal changes
- SLURM functionality can be enhanced without touching workflow logic
- Structure detection can be improved independently

### Usage Examples

#### Using Individual Utility Classes

```python
from utils.slurm_manager import SlurmManager
from utils.structure_file_utils import StructureFileUtils
from utils.script_generator import ScriptGenerator

# HPC job management
slurm = SlurmManager()
job_id = slurm.submit_job("my_script.sh", "my_job")
status = slurm.check_job_status(job_id)

# Structure analysis
utils = StructureFileUtils()
format_type = utils.detect_structure_format("structures.json", verbose=True)
structure_info = utils.detect_json_structure_efficiently("large_file.json")

# Script generation
generator = ScriptGenerator()
generator.create_prediction_script(
    script_path="predict.py",
    architecture="chgnet",
    configs=config_dict,
    structure_batch_file="batch_001.json",
    output_file="results_001.json"
)
```

#### Integrated Workflow Usage

```python
from forward_pass_workflow import PredictionWorkflow
from config.mlip_config_loader import MLIPConfigLoader

# The main workflow automatically uses all utility classes
loader = MLIPConfigLoader()
workflow = PredictionWorkflow(loader)

# All utility classes are accessible through the workflow
print(f"Queue status: {workflow.slurm_manager.check_queue()}")
print(f"File format: {workflow.structure_utils.detect_structure_format('file.json')}")
```

### API Design Principles

#### **Public vs Private Methods**
- **Public Methods**: Stable APIs for external use
- **Private Methods**: Internal implementation details, subject to change
- **Naming Convention**: Private methods prefixed with underscore (`_method_name`)

#### **Delegation Pattern**
- Main workflow delegates to specialized utility classes
- Maintains clean separation while preserving unified interface
- Backward compatibility maintained for existing API

#### **Configuration-Driven**
- All classes accept configuration parameters
- Sensible defaults provided for ease of use
- Override capabilities for customization

This architectural design ensures the Forward Pass Workflow is maintainable, extensible, and follows software engineering best practices while remaining easy to use for both simple and complex use cases.

### Organized File Structure

The workflow follows a clean, modular file organization:

```
forward-pass-workflow/
├── __init__.py                       # Main package initialization
├── forward_pass_workflow.py         # Main orchestrator script
├── README.md                         # Comprehensive documentation
├── config/                           # Configuration management
│   ├── __init__.py
│   ├── mlip_config_loader.py        # Unified config loader
│   └── mlip_config_base.py          # Base configurations
├── utils/                            # Utility classes
│   ├── __init__.py
│   ├── slurm_manager.py             # HPC job management
│   ├── structure_file_utils.py      # File analysis utilities
│   └── script_generator.py          # Script generation
└── templates/                        # Script templates
    ├── __init__.py
    ├── prediction_script_template.py # Python script template
    └── slurm_script_template.sh      # SLURM script template
```

This organization provides:
- **Clear separation of concerns**: Each directory has a specific purpose
- **Easy maintenance**: Related functionality is grouped together
- **Simplified imports**: Clean import paths reflect the logical structure
- **Extensibility**: Easy to add new utilities or templates
- **Professional standards**: Follows Python packaging conventions

## Migration and Integration

### Integration with Existing Workflows

#### Workflow-Specific Logic

The workflow retains only prediction-specific logic:
- Prediction result validation and aggregation
- Prediction-specific error handling and recovery
- Prediction output format management

### Framework Architecture Summary

The generalized framework follows these design principles:

#### **Plugin Architecture**
- Completion checker functions enable workflow-specific behavior
- Cache managers provide standardized interfaces
- Template-based script generation for extensibility

#### **Separation of Concerns**
- **Utility Classes**: Generic, reusable functionality
- **Workflow Classes**: Orchestration and workflow-specific logic
- **Configuration System**: Centralized, template-based configuration

#### **Extensibility**
- 90% code reuse potential for new workflow types
- Clean APIs for adding new ML architectures
- Template system for custom script generation

#### **Production Ready**
- Comprehensive error handling and recovery
- Memory-efficient processing for large datasets
- HPC-native with SLURM integration
- Persistent caching and job tracking

This generalized architecture enables rapid development of new computational workflows while maintaining production-grade reliability and performance, making it an ideal foundation for materials science ML workflows in HPC environments.
