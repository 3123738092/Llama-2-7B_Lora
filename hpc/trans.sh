#!/bin/bash
set -euo pipefail

MODEL_NAME="${MODEL_NAME:-meta-llama/Llama-2-7b-hf}"
DATASET_PATH="${DATASET_PATH:-dataset.json}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs_server}"

SEED="${SEED:-42}"
VAL_RATIO="${VAL_RATIO:-0.1}"
MAX_LENGTH="${MAX_LENGTH:-256}"
LEARNING_RATE="${LEARNING_RATE:-2e-4}"
EPOCHS="${EPOCHS:-3}"
TRAIN_BS="${TRAIN_BS:-4}"
EVAL_BS="${EVAL_BS:-4}"
GRAD_ACC="${GRAD_ACC:-4}"
LOGGING_STEPS="${LOGGING_STEPS:-20}"
EVAL_STEPS="${EVAL_STEPS:-200}"
SAVE_STEPS="${SAVE_STEPS:-200}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
MAX_EVAL_SAMPLES="${MAX_EVAL_SAMPLES:-1200}"
MAX_NEW_TOKENS_EVAL="${MAX_NEW_TOKENS_EVAL:-16}"

if [[ "$MODEL_NAME" == meta-llama/* ]] && [[ -z "${HF_TOKEN:-}" ]]; then
  echo "ERROR: MODEL_NAME=$MODEL_NAME requires gated access."
  echo "Set HF_TOKEN before submission, for example:"
  echo "  HF_TOKEN=your_token MODEL_NAME=$MODEL_NAME sbatch hpc/slurm_train_lora.sbatch"
  exit 1
fi

python trans.py
