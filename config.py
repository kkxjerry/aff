import os


DATASET_ROOTS = {
    "MiniImageNet": os.environ.get("MINIIMAGENET_ROOT", ""),
    "CIFAR-FS": os.environ.get("CIFAR_FS_ROOT", ""),
    "CUB": os.environ.get("CUB_ROOT", ""),
    "TieredImageNet": os.environ.get("TIEREDIMAGENET_ROOT", ""),
    "FC100": os.environ.get("FC100_ROOT", ""),
}


BACKBONE_CONFIGS = {
    "dinov3_vitb16": {
        "backend": "dinov3",
        "repo_dir": os.environ.get("DINOV3_REPO_DIR", ""),
        "ckpt": os.environ.get("DINOV3_VITB16_CKPT", ""),
        "model_name": "dinov3_vitb16",
    },
    "dinov2_base_hf": {
        "backend": "dinov2_hf",
        "ckpt": os.environ.get("DINOV2_BASE_HF_DIR", ""),
        "img_size": 224,
        "patch_size": 14,
        "extra": {},
    },
    "clip_vitb32_openai": {
        "backend": "clip_openai",
        "clip_name": "ViT-B/32",
        "ckpt": os.environ.get("CLIP_CACHE_DIR", ""),
        "return_patch_for_clip": True,
        "extra": {},
    },
}

