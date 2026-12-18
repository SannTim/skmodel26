#!/bin/bash
set -e
cd "$(dirname "$0")"
module load OpenMPI
export PATH="/usr/local/cuda/bin:$PATH"
make all
mkdir -p logs
bsub < cuda.lsf
bsub < gpu1.lsf
bsub < gpu2.lsf
bsub < cpu864.lsf
bsub < cpu1088.lsf
