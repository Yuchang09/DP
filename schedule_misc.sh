#!/bin/bash
#SBATCH --job-name=dop_mem
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --qos=qos_nmi
#SBATCH --ntasks-per-node=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --mail-user=aalap.shah@yale.edu
#SBATCH --mail-type=ALL
#SBATCH --output=job_%A_%a.out
pwd; hostname; date

./run.sh python src/dop_main.py -ld

date
