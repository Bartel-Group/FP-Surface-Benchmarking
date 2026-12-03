#!/bin/bash
#SBATCH --job-name={{batch_id}}
#SBATCH --output={{batch_id}}.out
#SBATCH --error={{batch_id}}.err
#SBATCH --nodes={{nodes}}
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task={{cpus_per_task}}
#SBATCH --mem-per-cpu={{mem_per_cpu}}M
#SBATCH --time={{walltime}}:00:00
#SBATCH --partition={{partition}}
#SBATCH --account={{account}}
{{gres_line}}

echo "Starting batch {{batch_id}}"
echo "Node: $SLURMD_NODENAME"
echo "Date: $(date)"

# Change to batch directory
cd {{batch_dir}}

# Run script
echo "Running {{script_name}}..."
python {{script_name}}

echo "Batch completed at $(date)"
