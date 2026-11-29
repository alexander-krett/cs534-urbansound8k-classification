#!/bin/bash
#SBATCH --job-name=urbansound-cnn
#SBATCH --account=cs534
#SBATCH --partition=academic
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --error=slurm-logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"

source /etc/profile
module load python/3.12.10

if [[ ! -d .venv ]]; then
    echo "Missing .venv. See README.md for environment setup." >&2
    exit 1
fi
source .venv/bin/activate

CLIP_LIST="${CLIP_LIST:-features/beats_features.csv}"
if [[ ! -f "${CLIP_LIST}" ]]; then
    echo "Missing clip list CSV: ${CLIP_LIST}. Copy beats_features.csv there or set CLIP_LIST." >&2
    exit 1
fi

python src/train_baselines.py \
    --model cnn \
    --data-dir "${URBANSOUND_DATA_DIR:-data/UrbanSound8K}" \
    --clip-list "${CLIP_LIST}" \
    --output-dir models \
    --epochs 30 \
    --batch-size 64 \
    --seed 122333
