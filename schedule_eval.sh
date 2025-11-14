#!/bin/bash
#SBATCH --job-name=dop_mem
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --qos=qos_nmi
#SBATCH --ntasks-per-node=1
#SBATCH --mem=10G
#SBATCH --time=1:00:00
#SBATCH --mail-user=aalap.shah@yale.edu
#SBATCH --mail-type=ALL
#SBATCH --output=job_%A_%a.out
#SBATCH --array=0-279
pwd; hostname; date

layer_num=($(seq 1 7))
epoch_num=($(seq 1 40))
run_num=(1)

possibilities=()
for l_num in "${!layer_num[@]}"; do
    for e_num in "${!epoch_num[@]}"; do
        for r_num in "${!run_num[@]}"; do
            possibilities+=("-ln ${layer_num[$l_num]} -en ${epoch_num[$e_num]} -r ${run_num[$r_num]}")
        done
    done
done

./run.sh python src/dop_main.py -ei "${possibilities[$SLURM_ARRAY_TASK_ID]}"

date
