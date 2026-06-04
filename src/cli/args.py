# -*- coding: utf-8 -*-
import argparse
import os


def build_parser():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_root", type=str, default=os.environ.get("CIFAR_FS_ROOT", ""))
    parser.add_argument("--way", type=int, default=5)
    parser.add_argument("--shot", type=int, default=1)
    parser.add_argument("--query", type=int, default=15)
    parser.add_argument("--episodes_per_epoch", type=int, default=50)
    parser.add_argument("--test_episodes", type=int, default=600)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num_workers", type=int, default=8)

    parser.add_argument("--repo_dir", type=str, default=os.environ.get("DINOV3_REPO_DIR", ""))
    parser.add_argument("--ckpt", type=str, default=os.environ.get("DINOV3_VITB16_CKPT", ""))
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--patch_size", type=int, default=16)
    parser.add_argument("--unfreeze_ln", default=False, action="store_true")

    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--grad_clip", type=float, default=1.0)

    parser.add_argument("--head", type=str, default="aff", choices=["proto", "aff"])
    parser.add_argument("--tune", type=str, default="none", choices=["none", "ln"])

    parser.add_argument("--lr_ln", type=float, default=2e-5)
    parser.add_argument("--wd_ln", type=float, default=0.0)
    parser.add_argument("--lr_head", type=float, default=1e-4)
    parser.add_argument("--wd_head", type=float, default=1e-4)

    parser.add_argument("--aff_keep_ratio", type=float, default=0.6)
    parser.add_argument("--aff_lambda_align", type=float, default=1.0)
    parser.add_argument("--aff_lambda_fuse", type=float, default=1.0)
    parser.add_argument("--aff_order", type=str, default="align,filter,fuse")
    parser.add_argument("--aff_use_align", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--aff_use_filter", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--aff_use_fuse", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--aff_reducer", type=str, default="mnn",
                        choices=["mean", "max", "topk_mean", "oneway_nn", "mnn"])
    parser.add_argument("--aff_topk", type=int, default=20)
    parser.add_argument("--aff_token_dropout", type=float, default=0.0)

    parser.add_argument("--eval_split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--log_json", type=str, default="")
    parser.add_argument("--profile", action="store_true", default=False)

    return parser

