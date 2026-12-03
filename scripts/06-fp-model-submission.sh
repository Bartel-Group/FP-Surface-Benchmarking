#!/bin/bash

# Universal OC22 Model Workflow Submission Script
# ===============================================
# This script allows you to interactively select:
# - Model: chgnet-030, mace-mp0, mace-mpa, mace-omat, uma-oc20, uma-omat, old-uma-omat
# - Workflow: prediction (zeroshot) or relaxation
# - Data type: bulk, final-step-slabs, or all-slabs
#
# CONFIGURATION CUSTOMIZATION:
# Before running, scroll down to the "CONFIG_OVERRIDES" section to customize settings.
# All major configuration options are included and commented out with descriptions.
# To use a setting, simply uncomment the line and modify the value as needed.
# The script will apply reasonable defaults based on your selections, but you can
# override any of them by uncommenting the corresponding configuration line.
#
# Author: GitHub Copilot
# Date: August 8, 2025

set -e  # Exit on any error

SCRIPT_DIR=$(dirname "$(realpath "$0")")
LOG_DIR=$(realpath "$SCRIPT_DIR/../logs")
STRUCS_DIR=$(realpath "$SCRIPT_DIR/../data/4_strucs")
EVAL_DIR=$(realpath "$SCRIPT_DIR/../FP-evaluations")
WORKFLOW_DIR=$(realpath "$SCRIPT_DIR/../forward-pass-workflow")

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m' # No Color

# Function to display header
show_header() {
    echo ""
    echo -e "${BOLD}${BLUE}================================================${NC}"
    echo -e "${BOLD}${BLUE}  Universal OC22 Model Workflow Submission${NC}"
    echo -e "${BOLD}${BLUE}================================================${NC}"
    echo ""
}

# Function to display menu and get selection
select_option() {
    local prompt="$1"
    shift
    local options=("$@")
    
    # Display prompt
    echo -e "${CYAN}${prompt}${NC}" >&2
    
    # Display menu options with explicit output to stderr to avoid buffering
    local i=0
    for option in "${options[@]}"; do
        i=$((i+1))
        echo "  $i. $option" >&2
    done
    echo "" >&2
    
    while true; do
        echo -n "Enter your choice (1-${#options[@]}): " >&2
        read choice
        if [[ "$choice" =~ ^[0-9]+$ ]] && [ "$choice" -ge 1 ] && [ "$choice" -le "${#options[@]}" ]; then
            echo "${options[$((choice-1))]}"
            return
        else
            echo -e "${RED}Invalid choice. Please enter a number between 1 and ${#options[@]}.${NC}" >&2
            echo "Available options:" >&2
            local j=0
            for option in "${options[@]}"; do
                j=$((j+1))
                echo "  $j. $option" >&2
            done
            echo "" >&2
        fi
    done
}

# Function to get yes/no input
get_yes_no() {
    local prompt="$1"
    local default="$2"
    
    while true; do
        if [ "$default" = "y" ]; then
            echo -n "$prompt (Y/n): " >&2
        else
            echo -n "$prompt (y/N): " >&2
        fi
        
        read -r response
        
        # Handle empty response (just pressed Enter)
        if [ -z "$response" ]; then
            echo "$default"
            return
        fi
        
        # Check the response
        case "$response" in
            [Yy]|[Yy][Ee][Ss])
                echo "y"
                return
                ;;
            [Nn]|[Nn][Oo])
                echo "n"
                return
                ;;
            *)
                echo "Please enter y/yes or n/no." >&2
                ;;
        esac
    done
}

# Main script starts here
show_header

# Optional prebatching flags (can be provided before interactive prompts)
PREBATCH_ONLY=false
USE_PREBATCHED=true
FORCE_PREBATCH_RECREATE=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prebatch-only)
            PREBATCH_ONLY=true
            shift
            ;;
        --use-prebatched)
            USE_PREBATCHED=true
            shift
            ;;
        --force-prebatch-recreate)
            FORCE_PREBATCH_RECREATE=true
            shift
            ;;
        --)
            shift
            break
            ;;
        *)
            break
            ;;
    esac
done

# Select model
MODEL_OPTIONS=(
    "chgnet-030"
    "mace-mp0" 
    "mace-mpa"
    "mace-omat"
    "uma-omat"
)

SELECTED_MODEL=$(select_option "Select the model to run:" "${MODEL_OPTIONS[@]}")
echo -e "${GREEN}Selected model: $SELECTED_MODEL${NC}"
echo ""

# Select workflow type
WORKFLOW_OPTIONS=(
    "prediction (zeroshot)"
    "relaxation"
)

SELECTED_WORKFLOW_DISPLAY=$(select_option "Select the workflow type:" "${WORKFLOW_OPTIONS[@]}")
if [[ "$SELECTED_WORKFLOW_DISPLAY" == "prediction (zeroshot)" ]]; then
    SELECTED_WORKFLOW="prediction"
    WORKFLOW_SCRIPT_NAME="prediction_workflow.py"
else
    SELECTED_WORKFLOW="relaxation"
    WORKFLOW_SCRIPT_NAME="relaxation_workflow.py"
fi
echo -e "${GREEN}Selected workflow: $SELECTED_WORKFLOW_DISPLAY${NC}"
echo ""

# Select data type
DATA_OPTIONS=(
    "bulk"
    "all-slabs"
    "initial-step-slabs"
    "final-step-slabs"
    "initial-step-slabs-rerun"
)

SELECTED_DATA=$(select_option "Select the data type:" "${DATA_OPTIONS[@]}")
echo -e "${GREEN}Selected data type: $SELECTED_DATA${NC}"
echo ""

# Select workflow mode
WORKFLOW_MODE_OPTIONS=(
    "full-run (setup and submit jobs)"
    "setup-only (test configuration without submitting)"
    "check-status (monitor job progress)"
    "collect-only (gather completed results)"
    "resubmit-failed (retry failed jobs)"
)

SELECTED_WORKFLOW_MODE_DISPLAY=$(select_option "Select the workflow mode:" "${WORKFLOW_MODE_OPTIONS[@]}")

case "$SELECTED_WORKFLOW_MODE_DISPLAY" in
    "full-run (setup and submit jobs)")
        WORKFLOW_MODE="full-run"
        ;;
    "setup-only (test configuration without submitting)")
        WORKFLOW_MODE="setup-only"
        ;;
    "check-status (monitor job progress)")
        WORKFLOW_MODE="check-status"
        ;;
    "collect-only (gather completed results)")
        WORKFLOW_MODE="collect-only"
        ;;
    "resubmit-failed (retry failed jobs)")
        WORKFLOW_MODE="resubmit-failed"
        ;;
esac
echo -e "${GREEN}Selected workflow mode: $SELECTED_WORKFLOW_MODE_DISPLAY${NC}"
echo ""

# Configuration based on selections
# Initialize configuration overrides array
declare -a CONFIG_OVERRIDES

# Set architecture, model directory, and automatic configuration overrides
case "$SELECTED_MODEL" in
    "chgnet-030")
        ARCHITECTURE="chgnet"
        MODEL_DIR="chgnet-030"
        CONFIG_OVERRIDES+=("chgnet.model=0.3.0")
        ;;
    "mace-mp0")
        ARCHITECTURE="mace"
        MODEL_DIR="mace-mp0"
        CONFIG_OVERRIDES+=("mace.models=medium")
        ;;
    "mace-mpa")
        ARCHITECTURE="mace"
        MODEL_DIR="mace-mpa"
        CONFIG_OVERRIDES+=("mace.models=mediummpa0")
        ;;
    "mace-omat")
        ARCHITECTURE="mace"
        MODEL_DIR="mace-omat"
        CONFIG_OVERRIDES+=("mace.models=mediumomat0")
        ;;
    "uma-omat")
        ARCHITECTURE="fairchem"
        MODEL_DIR="uma-omat"
        CONFIG_OVERRIDES+=("fairchem.name_or_path=uma-s-1p2")
        CONFIG_OVERRIDES+=("fairchem.task_name=omat")
        ;;
esac

# Data type configuration
case "$SELECTED_DATA" in
    "bulk")
        STRUCTURE_FILE="$STRUCS_DIR/4_bulk_strucs.json"
        DATA_TYPE="bulk"
        # Automatic data type configuration overrides
        CONFIG_OVERRIDES+=("launch.batch_size=50")
        CONFIG_OVERRIDES+=("launch.save_interval=5")
        CONFIG_OVERRIDES+=("slurm.cpus_per_task=8")
        CONFIG_OVERRIDES+=("slurm.walltime_in_hours=4")
        ;;
    "initial-step-slabs")
        STRUCTURE_FILE="$STRUCS_DIR/4_slab_strucs_initial.json"
        DATA_TYPE="initial-step-slabs"
        # Automatic data type configuration overrides
        CONFIG_OVERRIDES+=("launch.batch_size=250")
        CONFIG_OVERRIDES+=("launch.save_interval=5")
        CONFIG_OVERRIDES+=("slurm.cpus_per_task=32")
        CONFIG_OVERRIDES+=("slurm.walltime_in_hours=12")
        ;;
    "final-step-slabs")
        STRUCTURE_FILE="$STRUCS_DIR/4_slab_strucs_final.json"
        DATA_TYPE="final-step-slabs"
        # Automatic data type configuration overrides
        CONFIG_OVERRIDES+=("launch.batch_size=250")
        CONFIG_OVERRIDES+=("launch.save_interval=5")
        CONFIG_OVERRIDES+=("slurm.cpus_per_task=32")
        CONFIG_OVERRIDES+=("slurm.walltime_in_hours=12")
        ;;
    "initial-step-slabs-rerun")
        # Method C slabs whose initial frame changed (built by 6.5-build-initial-rerun-strucs.py).
        # Same settings as initial-step-slabs; results go to a separate FP-evaluations directory.
        STRUCTURE_FILE="$STRUCS_DIR/4_slab_strucs_initial_rerun.json"
        DATA_TYPE="initial-step-slabs-rerun"
        # Automatic data type configuration overrides
        CONFIG_OVERRIDES+=("launch.batch_size=250")
        CONFIG_OVERRIDES+=("launch.save_interval=5")
        CONFIG_OVERRIDES+=("slurm.cpus_per_task=32")
        CONFIG_OVERRIDES+=("slurm.walltime_in_hours=12")
        ;;
    "all-slabs")
        STRUCTURE_FILE="$STRUCS_DIR/4_slab_strucs_all.json"
        DATA_TYPE="all-slabs"
        # Automatic data type configuration overrides
        CONFIG_OVERRIDES+=("launch.batch_size=2500")
        CONFIG_OVERRIDES+=("launch.save_interval=5")
        CONFIG_OVERRIDES+=("slurm.cpus_per_task=8")
        CONFIG_OVERRIDES+=("slurm.walltime_in_hours=8")
        ;;
esac

# Apply model and data type specific cell relaxation settings
if [[ "$SELECTED_MODEL" == "chgnet-030" ]]; then
    if [[ "$SELECTED_DATA" == "bulk" ]]; then
        CONFIG_OVERRIDES+=("chgnet.relax_cell=True")
    elif [[ "$SELECTED_DATA" == "initial-step-slabs" || "$SELECTED_DATA" == "initial-step-slabs-rerun" || "$SELECTED_DATA" == "final-step-slabs" || "$SELECTED_DATA" == "all-slabs" ]]; then
        CONFIG_OVERRIDES+=("chgnet.relax_cell=False")
    fi
elif [[ "$SELECTED_MODEL" == "mace-mpa" || "$SELECTED_MODEL" == "mace-omat" || "$SELECTED_MODEL" == "mace-mp0" ]]; then
    if [[ "$SELECTED_DATA" == "bulk" ]]; then
        CONFIG_OVERRIDES+=("mace.relax_cell=True")
    elif [[ "$SELECTED_DATA" == "initial-step-slabs" || "$SELECTED_DATA" == "initial-step-slabs-rerun" || "$SELECTED_DATA" == "final-step-slabs" || "$SELECTED_DATA" == "all-slabs" ]]; then
        CONFIG_OVERRIDES+=("mace.relax_cell=False")
    elif [[ "$SELECTED_DATA" == "mace-perovskite-ref-bulks" || "$SELECTED_DATA" == "mace-perovskite-interfaces" ]]; then
        CONFIG_OVERRIDES+=("mace.relax_cell=True")
        CONFIG_OVERRIDES+=('mace.params_asefilter={"mask":[false, false, true, false, false, false]}')
    fi
elif [[ "$SELECTED_MODEL" == "uma-omat" ]]; then
    if [[ "$SELECTED_DATA" == "bulk" ]]; then
        CONFIG_OVERRIDES+=("fairchem.relax_cell=True")
    elif [[ "$SELECTED_DATA" == "initial-step-slabs" || "$SELECTED_DATA" == "initial-step-slabs-rerun" || "$SELECTED_DATA" == "final-step-slabs" || "$SELECTED_DATA" == "all-slabs" ]]; then
        CONFIG_OVERRIDES+=("fairchem.relax_cell=False")
    fi
fi

# Load user configuration if available or default to baseline configuration
load_user_config() {
    local user_config_file="$SCRIPT_DIR/user-config.json"
    local baseline_config="$SCRIPT_DIR/updated-baseline-universal-configs.json"
    local config_file_to_load=""
    local config_type=""
    
    # Determine which config file to load
    if [ -f "$user_config_file" ]; then
        config_file_to_load="$user_config_file"
        config_type="user"
        echo -e "${BLUE}Loading user configuration from: $user_config_file${NC}"
    elif [ -f "$baseline_config" ]; then
        config_file_to_load="$baseline_config"
        config_type="baseline"
        echo -e "${BLUE}Loading baseline configuration from: $baseline_config${NC}"
        echo -e "${YELLOW}Note: Model and data-type automatic settings will take precedence over baseline config.${NC}"
    else
        echo -e "${YELLOW}No user or baseline configuration found.${NC}"
        echo -e "${Blue}To generate the baseline configurations run the following:${NC}"
        echo "  from mlip_config_loader import MLIPConfigLoader"
        echo "  loader = MLIPConfigLoader()"
        echo "  loader.create_example_config('baseline-universal-configurations.json')"
        echo ""
        echo -e "${Blue}Then edit the file to customize your settings before rerunning.${NC}"
        echo ""
        echo -e "${YELLOW}Note: Model and data-type automatic settings will take precedence over user config.${NC}"
        echo ""
        return
    fi
    
    # Load and process the configuration file
    if [ -n "$config_file_to_load" ]; then
        # Create array of protected keys (automatic overrides that shouldn't be overridden)
        local protected_keys=()
        for override in "${CONFIG_OVERRIDES[@]}"; do
            protected_keys+=("${override%%=*}")  # Extract key before '='
        done
        
        # Convert JSON to config overrides using Python, filtering out protected keys
        local config_overrides
        config_overrides=$(python3 -c "
import json, sys
try:
    # Read the protected keys from command line arguments
    protected = set('${protected_keys[*]}'.split())
    
    with open('$config_file_to_load') as f:
        config = json.load(f)
    
    def flatten(d, parent=''):
        items = []
        # Define config sections that should be flattened directly to model level
        config_sections = {'relaxation_configs', 'relaxer_configs', 'predict_structure_configs'}
        
        for k, v in d.items():
            if k.startswith('_'):  # Skip metadata keys
                continue
            
            # Build the new key
            if parent == '':
                new_key = k
            elif k in config_sections:
                # Skip config section level - flatten directly to parent (model level)
                new_key = parent
            else:
                new_key = parent + '.' + k if parent else k
            
            if isinstance(v, dict):
                if k in config_sections:
                    # For config sections, pass the parent key and flatten contents directly
                    items.extend(flatten(v, parent))
                else:
                    # For other dicts, include the current key in the path
                    items.extend(flatten(v, new_key))
            else:
                # For leaf values, use the constructed key
                items.append((new_key, v))
        return items
    
    config_applied = []
    config_skipped = []
    
    for k, v in flatten(config):
        if k in protected:
            config_skipped.append(k)
            print('# Skipped protected: ' + k, file=sys.stderr)
        else:
            config_applied.append(k + '=' + str(v))
    
    # Print applied overrides to stdout
    for override in config_applied:
        print(override)
        
    # Print summary to stderr
    if config_applied:
        print('Applied ' + str(len(config_applied)) + ' $config_type configuration overrides', file=sys.stderr)
    if config_skipped:
        print('Skipped ' + str(len(config_skipped)) + ' protected settings (automatic behavior preserved)', file=sys.stderr)
        
except Exception as e:
    print('Error loading $config_type config: ' + str(e), file=sys.stderr)
    exit(1)
" 2>/tmp/config_status)
        
        # Add config overrides to CONFIG_OVERRIDES
        if [ -n "$config_overrides" ]; then
            while IFS= read -r override; do
                if [[ -n "$override" && ! "$override" =~ ^# ]]; then
                    CONFIG_OVERRIDES+=("$override")
                fi
            done <<< "$config_overrides"
        fi
        
        # Show status messages
        if [ -f /tmp/config_status ]; then
            cat /tmp/config_status
            rm -f /tmp/config_status
        fi
        echo ""
    fi
}

# Load user configuration
load_user_config

# Display automatic configuration overrides applied
if [ ${#CONFIG_OVERRIDES[@]} -gt 0 ]; then
    echo -e "${BLUE}Automatic model configuration applied:${NC}"
    for override in "${CONFIG_OVERRIDES[@]}"; do
        echo "  - $override"
    done
    echo ""
fi

# Workflow script path
WORKFLOW_SCRIPT="$WORKFLOW_DIR/$WORKFLOW_SCRIPT_NAME"
# Parent reference directory path
PARENT_REFERENCE_DIR="$EVAL_DIR/$MODEL_DIR/$SELECTED_WORKFLOW/$DATA_TYPE/scripts"

# Display configuration summary
echo -e "${YELLOW}Configuration Summary:${NC}"
echo "  Model: $SELECTED_MODEL"
echo "  Architecture: $ARCHITECTURE"
echo "  Workflow: $SELECTED_WORKFLOW_DISPLAY"
echo "  Data type: $SELECTED_DATA"
echo "  Workflow mode: $SELECTED_WORKFLOW_MODE_DISPLAY"
echo "  Structure file: $STRUCTURE_FILE"
echo "  Workflow script: $WORKFLOW_SCRIPT"
echo "  Reference directory: $PARENT_REFERENCE_DIR"
echo "  Prebatch only: $PREBATCH_ONLY"
echo "  Use prebatched: $USE_PREBATCHED"
echo "  Force prebatch recreate: $FORCE_PREBATCH_RECREATE"
echo ""

# Verify prerequisites
echo -e "${YELLOW}Checking prerequisites...${NC}"

if [ ! -f "$STRUCTURE_FILE" ]; then
    echo -e "${RED}Error: Structure file not found: $STRUCTURE_FILE${NC}"
    exit 1
fi

if [ ! -f "$WORKFLOW_SCRIPT" ]; then
    echo -e "${RED}Error: Workflow script not found: $WORKFLOW_SCRIPT${NC}"
    exit 1
fi

echo -e "${GREEN}✓ All prerequisites satisfied${NC}"
echo ""

# Get structure file info
STRUCTURE_SIZE=$(du -h "$STRUCTURE_FILE" | cut -f1)
echo -e "${BLUE}Structure file information:${NC}"
echo "  Path: $STRUCTURE_FILE"
echo "  Size: $STRUCTURE_SIZE"
echo ""

# Final confirmation
if [ "$WORKFLOW_MODE" = "full-run" ]; then
    PROCEED=$(get_yes_no "Proceed with job submission?" "y")
    if [ "$PROCEED" != "y" ]; then
        echo -e "${YELLOW}Operation cancelled by user.${NC}"
        exit 0
    fi
    echo ""
fi

# Build and execute command based on workflow mode
case "$WORKFLOW_MODE" in
    "setup-only")
        echo -e "${YELLOW}Running in setup-only mode...${NC}"
        
        SETUP_CMD=(
            python "$WORKFLOW_SCRIPT" "$STRUCTURE_FILE" "$ARCHITECTURE" 
            --parent-reference-dir "$PARENT_REFERENCE_DIR"
        )
        
        if [ ${#CONFIG_OVERRIDES[@]} -gt 0 ]; then
            SETUP_CMD+=(--config-override)
            SETUP_CMD+=("${CONFIG_OVERRIDES[@]}")
        fi

        if [ "$PREBATCH_ONLY" = "true" ]; then
            SETUP_CMD+=(--prebatch-only)
        fi
        if [ "$USE_PREBATCHED" = "true" ]; then
            SETUP_CMD+=(--use-prebatched)
        fi
        if [ "$FORCE_PREBATCH_RECREATE" = "true" ]; then
            SETUP_CMD+=(--force-prebatch-recreate)
        fi
        
        "${SETUP_CMD[@]}"
        RESULT=$?
        
        if [ $RESULT -eq 0 ]; then
            echo -e "${GREEN}✓ Setup successful - verify files before rerunning to submit${NC}"
        else
            echo -e "${RED}✗ Setup failed (exit code: $RESULT)${NC}"
            exit 1
        fi
        ;;
        
    "full-run")
        echo -e "${YELLOW}Submitting $SELECTED_MODEL $SELECTED_WORKFLOW jobs for $SELECTED_DATA...${NC}"
        
        SUBMIT_CMD=(
            python "$WORKFLOW_SCRIPT" "$STRUCTURE_FILE" "$ARCHITECTURE"
            --parent-reference-dir "$PARENT_REFERENCE_DIR"
            --submit-jobs
        )
        
        if [ ${#CONFIG_OVERRIDES[@]} -gt 0 ]; then
            SUBMIT_CMD+=(--config-override)
            SUBMIT_CMD+=("${CONFIG_OVERRIDES[@]}")
        fi

        if [ "$PREBATCH_ONLY" = "true" ]; then
            SUBMIT_CMD+=(--prebatch-only)
        fi
        if [ "$USE_PREBATCHED" = "true" ]; then
            SUBMIT_CMD+=(--use-prebatched)
        fi
        if [ "$FORCE_PREBATCH_RECREATE" = "true" ]; then
            SUBMIT_CMD+=(--force-prebatch-recreate)
        fi
        
        "${SUBMIT_CMD[@]}"
        RESULT=$?
        
        if [ $RESULT -eq 0 ]; then
            echo ""
            echo -e "${GREEN}✓ Jobs submitted successfully!${NC}"
            echo ""
            echo -e "${BLUE}Next steps:${NC}"
            echo "1. Monitor job progress:"
            echo "   Re-run this script and select 'check-status'"
            echo ""
            echo "2. Collect results when jobs complete:"
            echo "   Re-run this script and select 'collect-only'"
            echo ""
            echo "3. Resubmit failed jobs if needed:"
            echo "   Re-run this script and select 'resubmit-failed'"
            echo ""
        else
            echo -e "${RED}✗ Job submission failed (exit code: $RESULT)${NC}"
            exit 1
        fi
        ;;
        
    "check-status")
        echo -e "${YELLOW}Checking job status for $SELECTED_MODEL $SELECTED_WORKFLOW on $SELECTED_DATA...${NC}"
        
        STATUS_CMD=(
            python "$WORKFLOW_SCRIPT" "$STRUCTURE_FILE" "$ARCHITECTURE"
            --parent-reference-dir "$PARENT_REFERENCE_DIR"
            --check-status
        )
        
        "${STATUS_CMD[@]}"
        RESULT=$?
        
        if [ $RESULT -eq 0 ]; then
            echo -e "${GREEN}✓ Status check completed${NC}"
        else
            echo -e "${RED}✗ Status check failed (exit code: $RESULT)${NC}"
            exit 1
        fi
        ;;
        
    "collect-only")
        echo -e "${YELLOW}Collecting results for $SELECTED_MODEL $SELECTED_WORKFLOW on $SELECTED_DATA...${NC}"
        
        COLLECT_CMD=(
            python "$WORKFLOW_SCRIPT" "$STRUCTURE_FILE" "$ARCHITECTURE"
            --parent-reference-dir "$PARENT_REFERENCE_DIR"
            --collect-only
        )
        
        "${COLLECT_CMD[@]}"
        RESULT=$?
        
        if [ $RESULT -eq 0 ]; then
            echo -e "${GREEN}✓ Results collected successfully${NC}"
        else
            echo -e "${RED}✗ Results collection failed (exit code: $RESULT)${NC}"
            exit 1
        fi
        ;;
        
    "resubmit-failed")
        echo -e "${YELLOW}Resubmitting failed jobs for $SELECTED_MODEL $SELECTED_WORKFLOW on $SELECTED_DATA...${NC}"
        
        RESUBMIT_CMD=(
            python "$WORKFLOW_SCRIPT" "$STRUCTURE_FILE" "$ARCHITECTURE"
            --parent-reference-dir "$PARENT_REFERENCE_DIR"
            --resubmit-failed
        )
        
        if [ ${#CONFIG_OVERRIDES[@]} -gt 0 ]; then
            RESUBMIT_CMD+=(--config-override)
            RESUBMIT_CMD+=("${CONFIG_OVERRIDES[@]}")
        fi

        if [ "$PREBATCH_ONLY" = "true" ]; then
            RESUBMIT_CMD+=(--prebatch-only)
        fi
        if [ "$USE_PREBATCHED" = "true" ]; then
            RESUBMIT_CMD+=(--use-prebatched)
        fi
        if [ "$FORCE_PREBATCH_RECREATE" = "true" ]; then
            RESUBMIT_CMD+=(--force-prebatch-recreate)
        fi
        
        "${RESUBMIT_CMD[@]}"
        RESULT=$?
        
        if [ $RESULT -eq 0 ]; then
            echo -e "${GREEN}✓ Failed jobs resubmitted successfully${NC}"
        else
            echo -e "${RED}✗ Failed job resubmission failed (exit code: $RESULT)${NC}"
            exit 1
        fi
        ;;
esac

echo -e "${BOLD}${BLUE}================================================${NC}"
echo -e "${BOLD}${BLUE}  Workflow Complete${NC}"
echo -e "${BOLD}${BLUE}================================================${NC}"
