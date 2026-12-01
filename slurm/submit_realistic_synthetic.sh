#!/bin/bash
# Run the realistic synthetics, from the repository root, one phase at a time:
#   bash slurm/submit_realistic_synthetic.sh gauss_newton   Slurm, about 300 core-h
#   bash slurm/submit_realistic_synthetic.sh chains         Slurm, 18 NUTS chains of minutes
#   bash slurm/submit_realistic_synthetic.sh laplace        this shell, about 11 core-h
#   bash slurm/submit_realistic_synthetic.sh summary        this shell, minutes
# Every run is made on the Bermuda track and on the cross, with the GLORYS current
# and gradient (the main set) and the HYCOM ones (the high end). "laplace" writes
# every final-model summary from the sampler's Laplace approximation, "chains"
# samples three surveys of three runs to check it, and "summary" merges the
# Gauss-Newton task CSVs and writes the chain CSVs once everything has finished.
# The last two phases need the project's Python active and no cluster.
set -euo pipefail
phase=${1:?phase: gauss_newton, chains, laplace or summary}
# One thread per process: "laplace" runs its surveys in parallel processes.
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Gauss-Newton ensembles: experiment, array tasks, seeds per task, ocean model, track.
gauss_newton() {
    sbatch --array=0-$(($2 - 1)) \
        --export=ALL,RS_EXPERIMENT=$1,RS_SEEDS_PER_TASK=$3,RS_OCEAN_MODEL=${4:-glorys},RS_TRACK=${5:-bermuda} \
        slurm/realistic_synthetic_array.sh
}
if [[ $phase == gauss_newton ]]; then
    for track in bermuda cross; do
        for model in glorys hycom; do
            gauss_newton coverage 10 100 $model $track  # 1000 surveys
            gauss_newton budget 2 50 $model $track      # 100 surveys
        done
    done
    gauss_newton halfsplit 4 50  # 200 surveys, Bermuda track
    gauss_newton currents 1 10
fi

# Final model: final_model [check] VAR=value ...; "check" also gets chains
# (N_SURVEYS x N_CHAINS = 6 array tasks, after the Numba warm-up).
if [[ $phase == chains ]]; then
    warmup=$(sbatch --parsable slurm/mcmc_warmup.sh)
fi
final_model() {
    local check=""
    if [[ $1 == check ]]; then
        check=1
        shift
    fi
    if [[ $phase == laplace ]]; then
        (cd src && env "$@" SYN_LAPLACE=1 PYTHONPATH=. \
            python -m Inversion_Workflow.Synthetic.Realistic_Synthetic_MCMC)
    elif [[ -n $check && $phase == summary ]]; then
        (cd src && env "$@" SYN_MCMC_SUMMARY=1 PYTHONPATH=. \
            python -m Inversion_Workflow.Synthetic.Realistic_Synthetic_MCMC)
    elif [[ -n $check && $phase == chains ]]; then
        sbatch --dependency=afterok:$warmup --array=0-5 \
            --export=ALL,$(IFS=,; echo "$*") slurm/realistic_synthetic_mcmc_array.sh
    fi
}
for track in bermuda cross; do
    # Accuracy and coverage, with the GLORYS and HYCOM ocean.
    final_model check SYN_TRACK=$track
    final_model SYN_TRACK=$track SYN_OCEAN_MODEL=hycom
    # The same with the dc(t) we estimated from the survey.
    final_model SYN_TRACK=$track SYN_PRESET=observed
    # Error budget: the larger sources, one at a time over the measurement floor.
    for only in floor esv_profile dc_series dc_gradient current gnss_common; do
        final_model SYN_TRACK=$track SYN_ONLY=$only
    done
done
# Do the synthetics reproduce the real subset behaviour? Bermuda track only (the
# subsets are windows of the Bermuda survey); each pairs by seed with the full run.
final_model check SYN_RUN=ar1_common30_legs
final_model SYN_RUN=ar1_common30_half1
final_model SYN_RUN=ar1_common30_half2

if [[ $phase == summary ]]; then
    (cd src && PYTHONPATH=. python -c "
from Inversion_Workflow.Synthetic.Realistic_Synthetic_Ensemble import (
    merge_task_csvs, summary_table)
for track in ('bermuda', 'cross'):
    for model in ('glorys', 'hycom'):
        for experiment in ('coverage', 'budget'):
            summary_table(merge_task_csvs(experiment, model, track))
for experiment in ('halfsplit', 'currents'):
    summary_table(merge_task_csvs(experiment))
")
fi
