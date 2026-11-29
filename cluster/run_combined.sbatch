#!/bin/bash
#SBATCH --job-name=urbansound-combined
#SBATCH --account=cs534
#SBATCH --partition=academic
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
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

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

DATA_DIR="${URBANSOUND_DATA_DIR:-data/UrbanSound8K}"
if [[ ! -f "${DATA_DIR}/metadata/UrbanSound8K.csv" ]]; then
    echo "Missing UrbanSound8K metadata at ${DATA_DIR}/metadata/UrbanSound8K.csv. Set URBANSOUND_DATA_DIR." >&2
    exit 1
fi

MFCC_CSV="features/mfcc_features.csv"
CLAP_CSV="clap_experiment/features/clap_features.csv"
BEATS_CSV="beats_experiment/features/beats_features.csv"

if [[ ! -f "${MFCC_CSV}" ]]; then
    python src/features.py --data-dir "${DATA_DIR}" --output "${MFCC_CSV}"
fi
if [[ ! -f "${CLAP_CSV}" ]]; then
    python clap_experiment/src/features_clap.py --data-dir "${DATA_DIR}" --output "${CLAP_CSV}"
fi
if [[ ! -f "${BEATS_CSV}" ]]; then
    python beats_experiment/src/features_beats.py --data-dir "${DATA_DIR}" --output "${BEATS_CSV}"
fi

python src/combine_methods.py \
    --mfcc "${MFCC_CSV}" \
    --clap "${CLAP_CSV}" \
    --beats "${BEATS_CSV}" \
    --data-dir "${DATA_DIR}" \
    --cnn-cache features/cnn_features.npz \
    --cnn-models-dir models \
    --output-dir models/combined \
    --seed 122333
