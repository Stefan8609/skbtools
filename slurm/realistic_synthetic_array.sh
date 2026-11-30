#!/bin/bash
# Realistic synthetic ensembles: one block of seeds per array task.
#
# slurm/submit_realistic_synthetic.sh submits every run. RS_EXPERIMENT picks an
# experiment of experiment_cells() in
# src/Inversion_Workflow/Synthetic/Realistic_Synthetic_Ensemble.py (coverage,
# budget, halfsplit, currents), RS_OCEAN_MODEL (glorys | hycom) the current and
# gradient, RS_TRACK (bermuda | cross) the ship track. Task i runs seeds
# [i * RS_SEEDS_PER_TASK, (i + 1) * RS_SEEDS_PER_TASK) of every cell on RS_WORKERS
# cores and writes Bermuda_Data/Output/Realistic_Synthetic/<name>_seed<first>.csv
# plus one npz per realization (task 0 writes <name>.csv), <name> being the
# experiment plus "_hycom" and "_cross" when set. The "summary" phase of the
# submit script merges them into <name>_all.csv and <name>_all_summary.csv.
#
# --time: about 3 s per DOG and realization with the lever fixed and up to 15 s
# with it free (offset search at downsample 10), on one core.
#SBATCH --time=06:00:00
#SBATCH --mem=16G
#SBATCH --job-name=skb-realsyn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --output=slurm/logs/%x-%A_%a.out
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=sk8609@princeton.edu

module purge
module load anaconda3/2024.10
conda activate geodesy

set -euo pipefail

export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg
export RS_EXPERIMENT="${RS_EXPERIMENT:-coverage}"
export RS_SEEDS_PER_TASK="${RS_SEEDS_PER_TASK:-50}"
export RS_OCEAN_MODEL="${RS_OCEAN_MODEL:-glorys}"
export RS_TRACK="${RS_TRACK:-bermuda}"
export RS_WORKERS="${SLURM_CPUS_PER_TASK:-10}"
export PYTHONPATH="$SLURM_SUBMIT_DIR/src"

echo "experiment $RS_EXPERIMENT, ocean $RS_OCEAN_MODEL, track $RS_TRACK, task $SLURM_ARRAY_TASK_ID, host $(hostname), commit $(git -C "$SLURM_SUBMIT_DIR" rev-parse --short HEAD)"
cd "$SLURM_SUBMIT_DIR/src"
python -u -m Inversion_Workflow.Synthetic.Realistic_Synthetic_Ensemble
