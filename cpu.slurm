#!/bin/bash
#SBATCH --partition=high
#SBATCH --time=00:14:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -e
cd "$SLURM_SUBMIT_DIR"
bash run_skvorets.sh "$@"
