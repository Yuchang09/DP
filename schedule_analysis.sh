#!/bin/bash
#SBATCH --job-name=dop_mem
#SBATCH --partition=week
#SBATCH --time=6-23:59:59
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --mail-user=aalap.shah@yale.edu
#SBATCH --mail-type=ALL
#SBATCH --output=job_%A_%a.out
#SBATCH --array=4
pwd; hostname; date

aux_model=("autoencoder_200" "sp_autoencoder_4000" "autoencoder_500" "autoencoder_600" "autoencoder_800")

./run.sh python src/analysis/perform_analysis.py -aux "${aux_model[$SLURM_ARRAY_TASK_ID]}"

date
