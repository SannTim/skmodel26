#!/bin/bash
set -e
cd "$(dirname "$0")"
make cpu
mkdir -p logs


for n in 128 256 512; do
    for length in 1 pi; do
        for variant in seq omp collapse mpi hybrid; do
            points="1 2 4 8 12 16 20 32 40 60 80 100 120 140"
            if [ "$variant" = seq ]; then points="1"; fi
            if [ "$variant" = hybrid ]; then points="4 8 12 16 20 32 40 60 80 100 120 140"; fi
            mkdir -p "results/skvorets/$variant"
            for workers in $points; do
                p=1
                t=1
                nodes=1
                cpus=1
                per_node=1
                case "$variant" in
                    omp|collapse) t=$workers; cpus=20 ;;
                    mpi) p=$workers; per_node=32 ;;
                    hybrid) p=$((workers / 4)); t=4; cpus=4; per_node=8 ;;
                esac
                if [ "$variant" = mpi ] || [ "$variant" = hybrid ]; then
                    nodes=$(((workers + 31) / 32))
                    if [ "$p" -lt "$per_node" ]; then per_node=$p; fi
                fi
                for repeat in 1 2 3 4 5; do
                    file="results/skvorets/$variant/N${n}_L${length}_p${p}_t${t}_r${repeat}.txt"
                    if [ -s "$file" ]; then continue; fi
                    sbatch --job-name="${variant}_N${n}_L${length}_p${p}_t${t}_r${repeat}" \
                        --nodes="$nodes" --ntasks="$p" --ntasks-per-node="$per_node" \
                        --cpus-per-task="$cpus" --distribution=block:block --mem=8G \
                        cpu.slurm "$variant" "$n" "$length" "$p" "$t" "$repeat"
                done
            done
        done
    done
done
