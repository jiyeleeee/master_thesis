#!/bin/bash

#SBATCH --job-name=two-scripts
#SBATCH --output=slurm_logs/belebele-eval_%j.out
#SBATCH --error=slurm_logs/belebele-eval_%j.err

#SBATCH --mail-type=ALL
#SBATCH --mail-user=jiyexxnx@gmail.com

#SBATCH --time=5:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --gres=gpu:2
#SBATCH --mem=100G
#SBATCH --partition=gpu-vram-48gb