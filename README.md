# LoRA Fine-Tuning Template for AIAA4051 Individual Project

This repo provides a complete starter implementation that follows your PDF requirements:

- Use `Llama-2-7B` with PEFT LoRA
- Split dataset into train/validation
- Fine-tune and record loss
- Compute accuracy where a sample is correct if the ground-truth answer appears in generated output
- Save LoRA adapter files

## 1) Install

```bash
pip install -r requirements.txt
```

## 2) Train

```bash
python train_lora.py ^
  --model_name_or_path "shakechen/Llama-2-7b" ^
  --dataset_path "dataset.json" ^
  --output_dir "outputs" ^
  --num_train_epochs 3 ^
  --learning_rate 2e-4 ^
  --lora_r 16 ^
  --lora_alpha 32 ^
  --lora_dropout 0.05
```

After training, the following files are produced in `outputs/`:

- LoRA adapter model files (`adapter_config.json`, `adapter_model.safetensors`, etc.)
- `metrics.json` (train/val accuracy and key hyperparameters)
- `loss_history.json` (raw train/val loss logs)
- `loss_curve.png` (plot for report)

## 3) Evaluate an adapter again

```bash
python evaluate_lora.py ^
  --base_model_name_or_path "shakechen/Llama-2-7b" ^
  --adapter_path "outputs" ^
  --dataset_path "dataset.json" ^
  --output_path "outputs/eval_metrics.json"
```

## 4) Suggested submission structure

```text
studentID name/
├── studentID name.pdf
├── studentID name code/
│   ├── train_lora.py
│   ├── evaluate_lora.py
│   ├── requirements.txt
│   └── src/
└── studentID name model/
    ├── adapter_config.json
    └── adapter_model.safetensors
```

## 5) Notes

- You need proper permission/token to download and use Llama 2 checkpoints.
- `target_modules` in LoRA are set for Llama architecture (`q_proj`, `k_proj`, `v_proj`, `o_proj`).
- If GPU memory is limited, reduce batch size, increase gradient accumulation, or lower max length.
