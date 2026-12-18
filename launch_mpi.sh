#!/bin/bash
set -e
p=$1
t=$2
shift 2
export OMP_NUM_THREADS=$t
export OMP_DYNAMIC=FALSE
export OMP_PLACES=threads
export OMP_PROC_BIND=close
export OMP_WAIT_POLICY=ACTIVE


if mpirun --version 2>&1 | grep -Eqi 'Open MPI|OpenRTE'; then
    exec mpirun -np "$p" --use-hwthread-cpus --map-by "slot:PE=$t" --bind-to hwthread "$@"
else
    exec mpirun -np "$p" -bind-to "hwthread:$t" "$@"
fi
