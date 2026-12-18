#!/bin/bash
set -e
variant=$1
n=$2
length=$3
p=$4
t=$5
repeat=$6
export LC_ALL=C
export OMP_NUM_THREADS=$t
export OMP_DYNAMIC=FALSE
export OMP_WAIT_POLICY=PASSIVE


program="wave_$variant"
if [ "$variant" = collapse ]; then program=wave_omp_collapse; fi
mkdir -p "results/skvorets/$variant"
file="results/skvorets/$variant/N${n}_L${length}_p${p}_t${t}_r${repeat}.txt"
if [ "$variant" = mpi ] || [ "$variant" = hybrid ]; then
    bash launch_mpi.sh "$p" "$t" "./bin/$program" "$n" 300 "$length" "$length" "$length" > "$file.part"
else
    "./bin/$program" "$n" 300 "$length" "$length" "$length" > "$file.part"
fi
grep -q '^final_max_error=' "$file.part"
printf 'run_cluster=skvorets variant=%s length=%s repeat=%s host=%s job=%s\n' \
    "$variant" "$length" "$repeat" "$SLURM_JOB_NODELIST" "$SLURM_JOB_ID" >> "$file.part"
mv "$file.part" "$file"
