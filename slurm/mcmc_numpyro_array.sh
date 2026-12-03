#!/bin/bash
# Bermuda NUTS chains (NumPyro): one chain per Slurm array task.
#
# The array index sets each chain's seed, start point and output file
# (Bermuda_Data/Output/MCMC_Chains/<MCMC_RUN>/chain_<index>.npz). MCMC_RUN picks
# a variant from RUN_VARIANTS in src/Inversion_Workflow/MCMC_Functions/MCMC_sampler.py;
# the run lengths are n_burn and n_samples in its CONFIG. A task whose chain file exists
# does nothing, so resubmitting the same command reruns only the missing chains.
#
# Submit from the repository root, after the warm-up job (README, "Running on Adroit"):
#   sbatch --dependency=afterok:<warmup job id> --export=ALL,MCMC_RUN=ar1_common30 slurm/mcmc_numpyro_array.sh
#
#SBATCH --time=01:00:00
#SBATCH --mem=4G
#SBATCH --job-name=skb-nuts
#SBATCH --array=0-7
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --output=slurm/logs/%x-%A_%a.out
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=sk8609@princeton.edu

module purge
module load anaconda3/2024.10
conda activate geodesy

set -euo pipefail

export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg
export MCMC_RUN="${MCMC_RUN:-ar1_common30}"
export PYTHONPATH="$SLURM_SUBMIT_DIR/src"

echo "run $MCMC_RUN, chain $SLURM_ARRAY_TASK_ID, host $(hostname), commit $(git -C "$SLURM_SUBMIT_DIR" rev-parse --short HEAD)"
cd "$SLURM_SUBMIT_DIR/src"
python -u -m Inversion_Workflow.MCMC_Functions.MCMC_Numpyro
