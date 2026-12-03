#!/bin/bash
#SBATCH --job-name=analysis_lscx_2026119_decay
#SBATCH --nodes=1
#SBATCH --cpus-per-task=72
#SBATCH --time=48:00:00
#SBATCH --output=../logs/analysis_lscx_20261129_decay.log
#SBATCH --mail-user=bhanselman@berkeley.edu
#SBATCH --mail-type=BEGIN,END,FAIL

export OPENBLAS_NUM_THREADS=1
export NUMBA_NUM_THREADS=$SLURM_CPUS_PER_TASK

python -u /home/bhanselman/bhanselman/scripts/analysis_main_lscx.py "/home/bhanselman/bhanselman/scripts/analysis_lscx_20261129_decay_config.yml"