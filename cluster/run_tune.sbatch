#!/bin/bash
#SBATCH --job-name=urbansound-tune
#SBATCH --account=cs534
#SBATCH --partition=academic
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --requeue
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

python -u src/tune_and_track.py \
    --mfcc features/mfcc_features.csv \
    --clap clap_experiment/features/clap_features.csv \
    --beats beats_experiment/features/beats_features.csv \
    --data-dir "${DATA_DIR}" \
    --cnn-cache features/cnn_features.npz \
    --cnn-models-dir models \
    --output-dir models/tuned \
    --tracking-uri "sqlite:///mlruns.db" \
    --experiment-name "urbansound8k-tuning" \
    --svm-trials 25 \
    --mlp-trials 20 \
    --ensemble-trials 40 \
    --inner-cv-folds 3 \
    --seed 122333
