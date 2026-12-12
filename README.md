<div align="center">

# 🌪️ llmtie · Retrieval-Augmented LLM for Multimodal Tropical Cyclone Intensity Estimation

**Text · GridSat satellite imagery · TIGGE meteorological fields**

[🚀 Quick start](#quick-start) · [📊 Results](#results) · [🧪 Train and ablate](#train-and-ablate) · [🛰️ Pretrain the ViTs](#pretrain-the-vits) · [📂 Data and code availability](#data-and-code-availability)

</div>

## Quick start

Run these commands from the repository root on Linux with one visible NVIDIA GPU. All three reference runs use an NVIDIA H20 and CUDA 12.4. The `llmtie` recipe uses language LoRA rank 16 and late fusion of text, GridSat, and TIGGE features. The text includes the current pressure and one retrieved discussion.

### 1. 🛠️ Set up the environment

```bash
conda create -n llmtie python=3.12.8 pip -y
conda activate llmtie
python -m pip install -r requirements.txt
```

The reference environment uses Transformers 4.57.0, which PyPI marks as yanked. The requirements pin that exact release. [PyPI release record](https://pypi.org/project/transformers/4.57.0/)

### 2. 📦 Prepare models and imagery

| Asset | Local directory | Source |
| --- | --- | --- |
| Original `best_checkpoint.pt` and `run_metadata.json` for each run | `checkpoints/llmtie/seed42/`, `seed43/`, `seed44/` | The three original `llmtie` experiment archives |
| GridSat and TIGGE ViTs, ViT configuration, and normalization statistics | `checkpoints/pretrain_vit/` | The assets recorded in the experiment metadata |
| MiniCPM5-1B base model and tokenizer | `checkpoints/minicpm5-1b/` | [Pinned Hugging Face snapshot](https://huggingface.co/openbmb/MiniCPM5-1B/commit/ac83f813ba7da263c51a9f3ec37c2072597e54af) |
| GridSat and TIGGE ZIP archives | `data/` | [ModelScope dataset](https://www.modelscope.cn/datasets/xuguangzhu/LLMTIE_TROPICAL_CYCLONE_MULTIMODAL) |

```bash
hf download openbmb/MiniCPM5-1B \
  config.json model-00000-of-00001.safetensors model.safetensors.index.json \
  special_tokens_map.json tokenizer.json tokenizer_config.json \
  --revision ac83f813ba7da263c51a9f3ec37c2072597e54af \
  --local-dir checkpoints/minicpm5-1b

ms-hub download xuguangzhu/LLMTIE_TROPICAL_CYCLONE_MULTIMODAL \
  --repo-type dataset --local-dir data
```

Copy each checkpoint and its matching metadata as a pair. The default recipe specifies the checkpoint SHA-256 for every seed. The evaluation checks the local files against the recorded model and input assets. [Configuration](configs/llmtie.yaml)

### 3. 📂 Extract the imagery

Once both ZIP downloads finish, run this from the repository root. It places the `.npy` files under `data/GridSat_B1_new_TIGGE_npy/` and `data/tigge_typhoon_npy/`, whether the ZIP already contains its dataset directory or starts with cyclone subdirectories.

```bash
python - <<'PY'
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

data = Path("data")
for name in ("GridSat_B1_new_TIGGE_npy", "tigge_typhoon_npy"):
    zip_path = data / f"{name}.zip"
    with ZipFile(zip_path) as archive:
        has_dataset_dir = any(
            PurePosixPath(entry).parts[0] == name
            for entry in archive.namelist() if entry.endswith(".npy")
        )
        destination = data if has_dataset_dir else data / name
        print(f"Extracting {zip_path} into {destination}", flush=True)
        archive.extractall(destination)
PY
```

> [!TIP]
> The repository includes the aligned observations, 5,409 historical discussion summaries, and the cyclone split. Runs with text inputs use these frozen retrieval results. [RAG files](data/rag/) · [Cyclone split](data/splits/cyclone_seed42.json)

<details>
<summary>📁 Expected local layout after extraction</summary>

```text
data/
├── GridSat_B1_new_TIGGE_npy/<SID>/*.npy
├── tigge_typhoon_npy/<SID>/*.npy
├── rag/
│   ├── aligned_rag_inputs.csv
│   └── TCD_records_revision.pt
└── splits/cyclone_seed42.json
checkpoints/
├── minicpm5-1b/
├── pretrain_vit/
│   ├── config.json
│   ├── preprocessor_config.json
│   ├── vit-base-patch16-224-gridsat-pretrained.pth
│   ├── vit-base-patch16-224-tigge-pretrained.pth
│   ├── global_norm.json
│   ├── gridsat_cls_norm.json
│   └── tigge_cls_norm.json
└── llmtie/
    ├── seed42/{best_checkpoint.pt,run_metadata.json}
    ├── seed43/{best_checkpoint.pt,run_metadata.json}
    └── seed44/{best_checkpoint.pt,run_metadata.json}
```

</details>

### 4. ▶️ Reproduce the reference tests

```bash
bash scripts/test.sh            # Seed 42
bash scripts/test.sh --seed 43
bash scripts/test.sh --seed 44
```

Training and testing use the same YAML recipe. Paths in the file are relative to the repository root. Set `GPU_ID` to select a GPU. The three settings select different training checkpoints while keeping the cyclone split fixed. [Configuration](configs/llmtie.yaml)

## Results

| Training seed | Test observations | MAE (kt) | RMSE (kt) |
| ---: | ---: | ---: | ---: |
| 42 | 8,234 | 4.686738968 | 6.447556496 |
| 43 | 8,234 | 4.893474102 | 6.710207939 |
| 44 | 8,234 | 4.809477329 | 6.681060314 |

Each run prints its output directory and writes `test_predictions_with_estimated_wind.csv`, `test_metrics.json`, and `replay_manifest.json`. Exact reproduction requires the same ordered `DATA_ID` values, targets, and predictions for all 8,234 samples per seed, with a maximum absolute prediction difference of 0 kt. Compare the complete metrics JSON with the original test archive for that seed. It covers the full test set, years, basins, and Simpson intensity classes. The table rounds the reference metrics for display.

## Train and ablate

```bash
bash scripts/train.sh                           # Full model
bash scripts/train.sh --seed 43                 # Full model, another seed
bash scripts/train.sh --variant textual_gridsat  # Text and GridSat
bash scripts/train.sh --variant fix_vit          # Freeze both ViTs
bash scripts/train.sh --help                     # All options and variants
```

Each training run saves `best_checkpoint.pt`, `run_metadata.json`, and its evaluation. To evaluate a trained variant, pass its checkpoint with `--checkpoint` and keep `run_metadata.json` beside it. Use `--config` with the training YAML if you used custom model or data paths.

## Pretrain the ViTs

Use the quick-start Conda environment and the two extracted ModelScope image directories. Download the ImageNet ViT initialization snapshot and run the joint pretraining script on one NVIDIA GPU. [Pretraining configuration](configs/pretrain_vit.yaml)

```bash
hf download google/vit-base-patch16-224 \
  config.json preprocessor_config.json model.safetensors \
  --revision 3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3 \
  --local-dir checkpoints/vit_init

bash scripts/pretrain_vit.sh
```

The joint model uses the archived global pixel min-max statistics and FP32 training. It learns to regress wind speed from both modalities and enables training-set CLS standardization for both branches before epoch 6. Validation loss selects the best checkpoint from epoch 6 onward.

Each run saves its configuration and software versions alongside `best_checkpoint.pt` under `outputs/pretrain_vit/<run>/`. Its `encoders/` directory contains both exported ViTs, their model and processor configuration, and the two CLS statistics fitted for LLMTIE. The three reference tests require the exact ViT assets and normalization statistics recorded in their metadata.

For a new LLMTIE training run, copy the recipe, set `checkpoints.pretrain_vit` to the new `encoders/` directory, and place `global_norm.json` fitted on that run's training observations in the directory. When rebuilding retrieval with a new GridSat encoder, use the same GridSat weights to encode the historical archive and rank the queries. Point `data.rag_bank` and `data.observations` in the copied recipe to those outputs, and pass it to `scripts/train.sh` with `--config`. [Configuration](configs/llmtie.yaml) · [Retrieval rebuild commands](data_preparation/README.md#rebuild-the-retrieval-archive)

## Data and code availability

The repository provides the training and test code, training configuration, cyclone split, aligned observations, and frozen retrieval archive used for the reported results. ModelScope provides the prepared GridSat and TIGGE arrays. The quick start specifies the MiniCPM5-1B revision and the layout for the three original checkpoints and ViT assets. [Training configuration](configs/llmtie.yaml) · [Retrieval inputs](data/rag/) · [Imagery](https://www.modelscope.cn/datasets/xuguangzhu/LLMTIE_TROPICAL_CYCLONE_MULTIMODAL)

The data preparation guide includes scripts for GridSat and TIGGE processing, paired observation construction, discussion refinement, and retrieval archive building and ranking. It lists the source inputs required for each step. The repository also includes the joint ViT pretraining and export code. [Data preparation guide](data_preparation/README.md) · [Refinement prompt](data_preparation/refinement/refinement_prompt.md) · [Historical pairings](data_preparation/retrieval/historical_pairings.csv) · [ViT pretraining](#pretrain-the-vits)
