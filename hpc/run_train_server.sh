#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MODEL_NAME="${MODEL_NAME:-$REPO_ROOT/llama2-7b-hf}"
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

[[ -f "$MODEL_NAME/config.json" ]] || { echo "Missing model: $MODEL_NAME/config.json"; exit 1; }

python train_server_lora.py \
  --model_name_or_path "$MODEL_NAME" \
  --dataset_path "$DATASET_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --seed "$SEED" \
  --val_ratio "$VAL_RATIO" \
  --max_length "$MAX_LENGTH" \
  --learning_rate "$LEARNING_RATE" \
  --num_train_epochs "$EPOCHS" \
  --per_device_train_batch_size "$TRAIN_BS" \
  --per_device_eval_batch_size "$EVAL_BS" \
  --gradient_accumulation_steps "$GRAD_ACC" \
  --logging_steps "$LOGGING_STEPS" \
  --eval_steps "$EVAL_STEPS" \
  --save_steps "$SAVE_STEPS" \
  --lora_r "$LORA_R" \
  --lora_alpha "$LORA_ALPHA" \
  --lora_dropout "$LORA_DROPOUT" \
  --max_eval_samples "$MAX_EVAL_SAMPLES" \
  --max_new_tokens_eval "$MAX_NEW_TOKENS_EVAL"
