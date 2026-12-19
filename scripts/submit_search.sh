#!/bin/bash -l
# Runs stage 1 (the Materials Project search) as a batch job on its own, on an
# SGE cluster. run_pipeline.sh already does this as part of the full pipeline;
# use this script only to run the search separately.
#
# Submit from the repository root:
#   qsub scripts/submit_search.sh
#
# Edit the project/account lines for your cluster, or delete them if it does
# not use them.

#$ -S /bin/bash
#$ -N RP_search
#$ -l h_rt=48:00:0
#$ -l mem=4G
#$ -cwd
##$ -P your_project
##$ -A your_account

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/work/stage1}"
PYTHON_BIN="${PYTHON_BIN:-python}"

# The search reads the API key from ~/.mp_api_key (a line "MP_API_KEY=<key>").
[[ -s "${HOME}/.mp_api_key" ]] || { echo "~/.mp_api_key not found or empty" >&2; exit 1; }

export OMP_NUM_THREADS=1

# Load your Python environment here if the job does not inherit it, e.g.
#   module load python
#   conda activate rp-perovskite-vasp-scan

echo "Project root : ${PROJECT_ROOT}"
echo "Output dir   : ${OUTPUT_DIR}"
mkdir -p "${OUTPUT_DIR}"

"${PYTHON_BIN}" "${PROJECT_ROOT}/src/01_search_magnetic_ABO_RP_spacegroup_candidates.py" \
    --output-dir "${OUTPUT_DIR}"

echo "Search finished"
