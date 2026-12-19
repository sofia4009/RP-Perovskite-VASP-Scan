#!/bin/bash
#SBATCH -J structure_features
#SBATCH -o %x.o%j
#SBATCH -p your_partition
#SBATCH -A your_account
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem-per-cpu=7500M
#SBATCH -t 10:0:0

# Step 3 of the feature workflow: structural descriptors.
# Set these two paths, then submit with: sbatch features/run_structure_features.sh

PROJECT_DIR=/path/to/RP-Perovskite-VASP-Scan   # this repository
DFT_BASE=/path/to/dft_calculations             # folder with the mp-*/dos/ calculations

module load miniforge
source activate your_env

cd "${PROJECT_DIR}"
python features/02_add_structure_features.py \
  --input 2_RP_perovskites_TM_MAG.csv \
  --output 3_RP_perovskites_TM_MAG.csv \
  --sample-output 4_sample.csv \
  --base "${DFT_BASE}"
