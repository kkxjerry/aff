# -*- coding: utf-8 -*-
import os

import torch

from src.cli.args import build_parser
from src.data.episodic_loader import build_episode_loader
from src.engine.optim import build_optimizer
from src.engine.trainer import Trainer
from src.episodic.episode import EpisodeSpec
from src.models.backbone import BackboneWrapper
from src.models.heads.aff import AFFHead, AFFHeadConfig
from src.models.heads.episodic_model import EpisodicModel
from src.models.heads.proto import ProtoHead, ProtoHeadConfig
from src.utils.seed import set_seed


def build_backbone_from_args(args, device: str, verbose: bool = True):
    if not args.repo_dir or not args.ckpt:
        raise ValueError("DINOv3 requires --repo_dir/--ckpt or DINOV3_REPO_DIR/DINOV3_VITB16_CKPT.")
    tune_ln = "ln" in args.tune.lower()
    return BackboneWrapper(
        backend="dinov3",
        repo_dir=args.repo_dir,
        ckpt=args.ckpt,
        img_size=args.img_size,
        patch_size=args.patch_size,
        unfreeze_ln=tune_ln,
        verbose=verbose,
    ).to(device)


def build_head_from_args(args, L: int, device: str):
    del L
    if args.head == "proto":
        return ProtoHead(ProtoHeadConfig(normalize=True)).to(device)

    if args.head == "aff":
        hcfg = AFFHeadConfig(
            order=args.aff_order,
            use_align=args.aff_use_align,
            use_filter=args.aff_use_filter,
            use_fuse=args.aff_use_fuse,
            keep_ratio=args.aff_keep_ratio,
            lambda_align=args.aff_lambda_align,
            lambda_fuse=args.aff_lambda_fuse,
            reducer=args.aff_reducer,
            topk=args.aff_topk,
            token_dropout_p=args.aff_token_dropout,
        )
        return AFFHead(hcfg).to(device)

    raise ValueError(f"Unknown head: {args.head}")


def main():
    args = build_parser().parse_args()
    if not args.data_root:
        raise ValueError("Please pass --data_root or set the dataset environment variable.")

    set_seed(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"
    backbone = build_backbone_from_args(args, device=device, verbose=True)

    _, L = backbone.probe_dims(device=device)
    head = build_head_from_args(args, L=L, device=device)

    spec = EpisodeSpec(way=args.way, shot=args.shot, query=args.query)
    model = EpisodicModel(
        backbone=backbone,
        head=head,
        spec=spec,
        temperature=args.temperature,
        amp=True,
    ).to(device)

    optimizer = build_optimizer(
        tune=args.tune,
        backbone_wrapper=backbone,
        head=head,
        lr_head=args.lr_head,
        wd_head=args.wd_head,
        lr_ln=args.lr_ln,
        wd_ln=args.wd_ln,
    )

    if args.tune != "none" and optimizer is None:
        raise ValueError(f"--tune {args.tune} selected but no trainable parameters were found.")

    train_loader = None
    n_tr = 0
    if optimizer is not None:
        train_loader, n_tr = build_episode_loader(
            os.path.join(args.data_root, "train"),
            args.way,
            args.shot,
            args.query,
            args.episodes_per_epoch,
            num_workers=args.num_workers,
            train=True,
        )

    test_loader, n_te = build_episode_loader(
        os.path.join(args.data_root, args.eval_split),
        args.way,
        args.shot,
        args.query,
        args.test_episodes,
        num_workers=args.num_workers,
        train=False,
    )

    print(f"[Info] head={args.head} tune={args.tune} | Train classes={n_tr} Eval classes={n_te}")

    trainer = Trainer(model, optimizer=optimizer, grad_clip=args.grad_clip, amp=True)
    if optimizer is None:
        mean, ci = trainer.evaluate(test_loader)
        print(f"[Eval] ACC={mean:.4f} ± {ci:.4f}")
    else:
        trainer.fit(train_loader, test_loader, args.epochs)


if __name__ == "__main__":
    main()

