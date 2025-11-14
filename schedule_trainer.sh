#!/bin/bash
#SBATCH --job-name=dop_mem
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --qos=qos_nmi
#SBATCH --ntasks-per-node=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --mail-user=aalap.shah@yale.edu
#SBATCH --mail-type=ALL
#SBATCH --output=job_%A_%a.out
#SBATCH --array=0-6
pwd; hostname; date

layer_num=($(seq 1 7))
run_num=(1)

possibilities=()
for i in "${!layer_num[@]}"; do
    for j in "${!run_num[@]}"; do
        possibilities+=("-ln ${layer_num[$i]} -r ${run_num[$j]}")
    done
done


./run.sh python src/dop_main.py -t "${possibilities[$SLURM_ARRAY_TASK_ID]}"

date
