# HPC Quick Start (Slurm)

This folder contains a minimal setup to run training on a Slurm-based HPC cluster.

## Files

- `hpc/environment.yml`: reproducible Conda environment (Python, PyTorch CUDA, and project deps)
- `hpc/slurm_train_lora.sbatch`: Slurm job script (resources + environment activation)
- `hpc/run_train_server.sh`: training command wrapper with overridable env vars

## 1) Create environment (first time)

```bash
conda env create -f hpc/environment.yml
```

If the environment already exists:

```bash
conda env update -f hpc/environment.yml --prune
```

## 2) Optional permission setup

```bash
chmod +x hpc/run_train_server.sh
```

## 3) Edit Slurm resources

In `hpc/slurm_train_lora.sbatch`, update these lines for your cluster:

- `--partition`
- `--gres=gpu:1`
- `--cpus-per-task`
- `--mem`
- `--time`

## 4) Submit training

```bash
sbatch hpc/slurm_train_lora.sbatch
```

## 5) Check logs

```bash
squeue -u "$USER"
tail -f logs/lora-train-<job_id>.out
```

## 6) Override parameters without editing scripts

```bash
MODEL_NAME="shakechen/Llama-2-7b" \
DATASET_PATH="dataset.json" \
OUTPUT_DIR="outputs_server_run2" \
EPOCHS=4 \
TRAIN_BS=2 \
GRAD_ACC=8 \
sbatch hpc/slurm_train_lora.sbatch
```

## Notes

- If model access requires authentication, set `HF_TOKEN` before submitting.
- If your cluster uses modules, uncomment and edit the module lines in `slurm_train_lora.sbatch`.
- If your cluster forbids internet on compute nodes, pre-download models on login node and point `MODEL_NAME` to a local path.
