#!/bin/bash
#SBATCH -J dos_descriptors
#SBATCH -o %x.o%j
#SBATCH -p your_partition
#SBATCH -A your_account
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH -t 6:0:0
# This job only uses the CPU. Add "#SBATCH --gres=gpu:1" only if your
# partition refuses jobs without a GPU.

# Step 4 of the feature workflow: DOS descriptors.
# Set these two paths, then submit with: sbatch features/run_dos_descriptors.sh

PROJECT_DIR=/path/to/RP-Perovskite-VASP-Scan   # this repository
DFT_BASE=/path/to/dft_calculations             # folder with the mp-*/dos/ calculations

module load miniforge
source activate your_env

# Stop early if a package is missing, rather than after an hour of parsing.
python - <<'PYCHECK'
import numpy, pandas
from pymatgen.io.vasp.outputs import Vasprun, Outcar
from importlib.metadata import version
print(f"numpy {numpy.__version__} | pandas {pandas.__version__} | pymatgen {version('pymatgen')}")
PYCHECK
if [ $? -ne 0 ]; then
    echo "A required package is missing from the environment." >&2
    exit 1
fi

cd "${PROJECT_DIR}"

# Each --master is paired with the --out after it. Keep the order.
python features/03_extract_dos_descriptors.py \
  --root "${DFT_BASE}" \
  --pattern "**/dos" \
  --master 3_RP_perovskites_TM_MAG.csv --out 4_RP_perovskites_TM_MAG.csv \
  --master 4_sample.csv                --out 5_sample.csv \
  --b-elements Fe Mn Co Ni Cu \
  --drop-stale
