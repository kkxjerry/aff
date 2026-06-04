# AFF-MNN

Official implementation of **Align-Filter-Fuse Tokens with Mutual Nearest Neighbor Matching for Training-Free Few-Shot Classification**.

This clean release contains the core AFF-MNN evaluation/training code only. Datasets, model weights, and experiment logs are not included.

## Setup

```bash
conda create -n aff-mnn python=3.10 -y
conda activate aff-mnn
pip install -r requirements.txt
```

## Data and Weights

Set dataset and checkpoint paths through environment variables or CLI arguments.

```bash
export MINIIMAGENET_ROOT=/path/to/MiniImageNet
export CIFAR_FS_ROOT=/path/to/CIFAR-FS
export CUB_ROOT=/path/to/CUB
export TIEREDIMAGENET_ROOT=/path/to/tieredImageNet
export FC100_ROOT=/path/to/FC100

export DINOV3_REPO_DIR=/path/to/dinov3
export DINOV3_VITB16_CKPT=/path/to/dinov3_vitb16_pretrain_lvd1689m.pth
```

Expected dataset layout:

```text
DATASET_ROOT/
  train/
  val/
  test/
```

## Evaluate AFF-MNN

```bash
python evaluate.py \
  --dataset MiniImageNet \
  --way 5 \
  --shot 1 \
  --query 15 \
  --test_episodes 600 \
  --head aff \
  --aff_keep_ratio 0.6 \
  --aff_lambda_align 1.0 \
  --aff_lambda_fuse 1.0 \
  --aff_reducer mnn \
  --device cuda:0
```

You can also pass paths explicitly:

```bash
python evaluate.py \
  --data_root /path/to/MiniImageNet \
  --repo_dir /path/to/dinov3 \
  --ckpt /path/to/dinov3_vitb16_pretrain_lvd1689m.pth
```

## Train / Evaluate Through Unified Entry

```bash
python train.py \
  --data_root /path/to/CIFAR-FS \
  --head aff \
  --tune none \
  --shot 1 \
  --query 15 \
  --test_episodes 600
```

## Notes

- `evaluate.py` is the public entry point.
- `evalute.py` is kept only as a backward-compatible alias for old scripts.
- The core release supports `proto` and `aff` heads. Baseline reproduction code is intentionally excluded from this clean package.
- Reported confidence intervals are computed over episodic evaluations by `src.engine.trainer.Trainer`.

## Citation

```bibtex
@article{TODO,
  title={Align-Filter-Fuse Tokens with Mutual Nearest Neighbor Matching for Training-Free Few-Shot Classification},
  author={TODO},
  journal={Pattern Recognition},
  year={2026}
}
```

