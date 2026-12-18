#!/bin/bash
set -e
n=$1
export LC_ALL=C
export OMP_DYNAMIC=FALSE
export OMP_PLACES=threads
export OMP_PROC_BIND=close


for length in 1 pi; do
    for variant in seq mpi_p20 omp_t20 omp_t160 collapse_t20 collapse_t160 hybrid_p20_t8; do
        case "$variant" in
            seq) export OMP_NUM_THREADS=1; command=(./bin/wave_seq) ;;
            mpi_p20) export OMP_NUM_THREADS=1; command=(mpirun -np 20 --map-by core --bind-to core ./bin/wave_mpi) ;;
            omp_t20) export OMP_NUM_THREADS=20; command=(./bin/wave_omp) ;;
            omp_t160) export OMP_NUM_THREADS=160; command=(./bin/wave_omp) ;;
            collapse_t20) export OMP_NUM_THREADS=20; command=(./bin/wave_omp_collapse) ;;
            collapse_t160) export OMP_NUM_THREADS=160; command=(./bin/wave_omp_collapse) ;;
            hybrid_p20_t8) export OMP_NUM_THREADS=8; command=(mpirun -np 20 --map-by core --bind-to core ./bin/wave_hybrid) ;;
        esac
        mkdir -p "results/polus/$variant"
        for repeat in 1 2 3 4 5; do
            file="results/polus/$variant/N${n}_L${length}_s10_r${repeat}.txt"
            if [ -s "$file" ]; then continue; fi
            "${command[@]}" "$n" 10 "$length" "$length" "$length" > "$file.part"
            grep -q '^final_max_error=' "$file.part"
            printf 'run_cluster=polus variant=%s length=%s repeat=%s host=%s job=%s\n' \
                "$variant" "$length" "$repeat" "$(hostname)" "$LSB_JOBID" >> "$file.part"
            mv "$file.part" "$file"
        done
    done
done
