# -*- coding: utf-8 -*-
import argparse
import os

import torch

from config import BACKBONE_CONFIGS, DATASET_ROOTS
from src.data.episodic_loader import build_episode_loader
from src.engine.trainer import Trainer
from src.episodic.episode import EpisodeSpec
from src.models.backbone import BackboneWrapper
from src.models.heads.aff import AFFHead, AFFHeadConfig
from src.models.heads.episodic_model import EpisodicModel
from src.models.heads.proto import ProtoHead, ProtoHeadConfig
from src.utils.json_logger import log_result
from src.utils.seed import set_seed


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="MiniImageNet")
    parser.add_argument("--data_root", type=str, default="")
    parser.add_argument("--way", type=int, default=5)
    parser.add_argument("--shot", type=int, default=1)
    parser.add_argument("--query", type=int, default=15)
    parser.add_argument("--test_episodes", type=int, default=600)
    parser.add_argument("--eval_split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num_workers", type=int, default=8)

    parser.add_argument("--repo_dir", type=str, default="")
    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--patch_size", type=int, default=16)
    parser.add_argument("--model_name", type=str, default="dinov3_vitb16")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--head", type=str, default="aff", choices=["proto", "aff"])

    parser.add_argument("--aff_keep_ratio", type=float, default=0.6)
    parser.add_argument("--aff_lambda_align", type=float, default=1.0)
    parser.add_argument("--aff_lambda_fuse", type=float, default=1.0)
    parser.add_argument("--aff_order", type=str, default="align,filter,fuse")
    parser.add_argument("--aff_reducer", type=str, default="mnn",
                        choices=["mean", "max", "topk_mean", "oneway_nn", "mnn"])
    parser.add_argument("--aff_topk", type=int, default=20)
    return parser


def resolve_data_root(args) -> str:
    root = args.data_root or DATASET_ROOTS.get(args.dataset, "")
    if not root:
        raise ValueError(
            f"No dataset root configured for {args.dataset}. "
            "Pass --data_root or set the matching environment variable."
        )
    return root


def build_backbone(args, device: str):
    cfg = dict(BACKBONE_CONFIGS["dinov3_vitb16"])
    cfg.update({
        "repo_dir": args.repo_dir or cfg.get("repo_dir", ""),
        "ckpt": args.ckpt or cfg.get("ckpt", ""),
        "model_name": args.model_name,
        "img_size": args.img_size,
        "patch_size": args.patch_size,
    })
    if not cfg["repo_dir"] or not cfg["ckpt"]:
        raise ValueError("DINOv3 requires --repo_dir/--ckpt or DINOV3_REPO_DIR/DINOV3_VITB16_CKPT.")
    return BackboneWrapper(**cfg).to(device)


def build_head(args, device: str):
    if args.head == "proto":
        return ProtoHead(ProtoHeadConfig(normalize=True)).to(device)

    hcfg = AFFHeadConfig(
        order=args.aff_order,
        keep_ratio=args.aff_keep_ratio,
        lambda_align=args.aff_lambda_align,
        lambda_fuse=args.aff_lambda_fuse,
        reducer=args.aff_reducer,
        topk=args.aff_topk,
    )
    return AFFHead(hcfg).to(device)


def main():
    args = build_parser().parse_args()
    set_seed(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"

    backbone = build_backbone(args, device=device)
    head = build_head(args, device=device)
    spec = EpisodeSpec(way=args.way, shot=args.shot, query=args.query)
    model = EpisodicModel(
        backbone=backbone,
        head=head,
        spec=spec,
        temperature=args.temperature,
        amp=True,
    ).to(device)

    data_root = resolve_data_root(args)
    test_loader, n_te = build_episode_loader(
        os.path.join(data_root, args.eval_split),
        args.way,
        args.shot,
        args.query,
        args.test_episodes,
        num_workers=args.num_workers,
        train=False,
    )

    trainer = Trainer(model)
    mean, ci = trainer.evaluate(test_loader)
    print(f"[Eval] classes={n_te} ACC={mean:.4f} ± {ci:.4f}")
    print("saved to:", log_result(args, mean, ci))


if __name__ == "__main__":
    main()
