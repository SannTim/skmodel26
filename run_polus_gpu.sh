#!/bin/bash
set -e
variant=$1
export LC_ALL=C
export WAVE_CLUSTER=polus
extra=()
case "$variant" in
    cuda_old) sizes="128 256 512 864"; command=(./bin/wave_cuda) ;;
    mpi_cuda_g1) sizes="128 256 512 864"; command=(mpirun -np 1 ./bin/wave_mpi_cuda) ;;
    mpi_cuda_g2) sizes="128 256 512 864 1088"; command=(mpirun -np 2 ./bin/wave_mpi_cuda) ;;
    mpi_cuda_g2_serial) sizes="864 1088"; command=(mpirun -np 2 ./bin/wave_mpi_cuda); extra=(--no-overlap) ;;
    *) exit 1 ;;
esac
mkdir -p "results/polus/$variant"


for n in $sizes; do
    steps=300
    if [ "$n" -ge 864 ]; then steps=10; fi
    for length in 1 pi; do
        "${command[@]}" "$n" 2 "$length" "$length" "$length" "${extra[@]}" > /dev/null
        for repeat in 1 2 3 4 5; do
            file="results/polus/$variant/N${n}_L${length}_s${steps}_r${repeat}.txt"
            if [ -s "$file" ]; then continue; fi
            "${command[@]}" "$n" "$steps" "$length" "$length" "$length" "${extra[@]}" > "$file.part"
            grep -q '^final_max_error=' "$file.part"
            printf 'run_cluster=polus variant=%s length=%s repeat=%s host=%s job=%s\n' \
                "$variant" "$length" "$repeat" "$(hostname)" "$LSB_JOBID" >> "$file.part"
            mv "$file.part" "$file"
        done
    done
done
