#!/bin/bash
#SBATCH -N 1
#SBATCH -p i64m1tga40u
#SBATCH --gres=gpu:1
#SBATCH --time=7-00:00:00
#SBATCH --job-name=03-baseline-esl-large
#SBATCH --output=logs/%j-job.out
#SBATCH --error=logs/%j-job.err
#SBATCH --cpus-per-task=1

# Useful pre-submit checks (run in login shell):
#   sinfo -a -h -o "%P %D %t" | grep -Ei "ga|gpu|a100|h100|v100|rtx|tesla"
#   sinfo -N -h -p i64m1tga40u  -o "%N %t %G"
#   sinfo -N -h -p i64m1tga800u -o "%N %t %G"

set -euo pipefail

echo "Job start at $(date '+%Y-%m-%d %H:%M:%S')"
echo "Job run at:"
echo "$(hostnamectl)"
echo "Python version: $(python --version 2>&1)"
echo "              : $(which python)"
if command -v nvcc >/dev/null 2>&1; then
  echo "CUDA version: $(nvcc --version | tail -n 1)"
else
  echo "CUDA version: nvcc not found"
fi
if command -v sinfo >/dev/null 2>&1; then
  echo "GPU partitions snapshot:"
  sinfo -a -h -o "%P %D %t" | grep -Ei "ga|gpu|a100|h100|v100|rtx|tesla" || true
fi
nvidia-smi || true

PROJECT_DIR="${SLURM_SUBMIT_DIR}"
cd "$PROJECT_DIR"

mkdir -p logs outputs_server .cache/huggingface

# Load your cluster modules here if needed.
# module purge
# module load cuda/12.1

# Initialize Conda for non-interactive Slurm shell.
if [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
else
  echo "Conda not found. Install Miniconda or edit this script to use venv."
  exit 1
fi

conda activate nlp

# Cache/model paths to avoid filling HOME quota and to speed up retries.
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_ETAG_TIMEOUT=60
export HF_HUB_DOWNLOAD_TIMEOUT=120
export PYTHONPATH="$PROJECT_DIR/3rdparty:$PYTHONPATH"
export PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/tools:$PYTHONPATH"

# Respect Slurm-assigned GPUs; do not pin to a single card.
export NUM_GPUS="${SLURM_GPUS_ON_NODE:-1}"
# Optional: export HF_TOKEN before submission if your model needs auth.
# export HF_TOKEN="your_token_here"

echo "Running on host: $(hostname)"
echo "HF_ENDPOINT=${HF_ENDPOINT}"
echo "SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset}"
echo "SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-unset}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true

bash hpc/run_train_server.sh
