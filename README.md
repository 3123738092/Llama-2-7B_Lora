# LoRA Fine-Tuning Template for AIAA4051 Individual Project

This repo provides a complete starter implementation that follows your PDF requirements:

- Use `Llama-2-7B` with PEFT LoRA
- Split dataset into train/validation
- Fine-tune and record loss
- Compute accuracy where a sample is correct if the ground-truth answer appears in generated output
- Save LoRA adapter files

## 1) Environment and versions

- Python: `3.10.x` (recommended `3.10.13`)
- CUDA runtime for PyTorch: `12.1`
- OS tested: Windows 10/11

Pinned library versions used by this project:

- `torch==2.3.1` (install from PyTorch CUDA 12.1 index)
- `transformers==4.41.2`
- `datasets==2.20.0`
- `peft==0.11.1`
- `accelerate==0.31.0`
- `bitsandbytes==0.43.1`
- `matplotlib==3.8.4`
- `numpy==1.26.4`
- `tqdm==4.66.4`

## 2) Install

Install PyTorch first (CUDA 12.1), then install the rest:

```bash
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Check versions:

```bash
python --version
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

## 3) Train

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

### Local version (RTX 4060 / low VRAM): 4-bit QLoRA

```bash
python train_local_qlora.py ^
  --model_name_or_path "shakechen/Llama-2-7b" ^
  --dataset_path "dataset.json" ^
  --output_dir "outputs_local" ^
  --num_train_epochs 3 ^
  --learning_rate 2e-4 ^
  --lora_r 16 ^
  --lora_alpha 32 ^
  --lora_dropout 0.05
```

### Server version (larger GPU): standard LoRA

```bash
python train_server_lora.py ^
  --model_name_or_path "shakechen/Llama-2-7b" ^
  --dataset_path "dataset.json" ^
  --output_dir "outputs_server" ^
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

## 4) Evaluate an adapter again

```bash
python evaluate_lora.py ^
  --base_model_name_or_path "shakechen/Llama-2-7b" ^
  --adapter_path "outputs" ^
  --dataset_path "dataset.json" ^
  --output_path "outputs/eval_metrics.json"
```

## 5) Suggested submission structure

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

## 6) Notes

- You need proper permission/token to download and use Llama 2 checkpoints.
- `target_modules` in LoRA are set for Llama architecture (`q_proj`, `k_proj`, `v_proj`, `o_proj`).
- If GPU memory is limited, reduce batch size, increase gradient accumulation, or lower max length.
