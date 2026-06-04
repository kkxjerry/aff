# -*- coding: utf-8 -*-
from typing import Optional, List
import torch
import torch.nn as nn

def _split_decay(params: List[nn.Parameter]):
    decay, no_decay = [], []
    for p in params:
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    return decay, no_decay

def collect_backbone_ln_params(backbone_wrapper) -> List[nn.Parameter]:
    # BackboneWrapper 内部已经把 requires_grad 设置好了（冻结全参数，按需解冻 LN）
    return [p for p in backbone_wrapper.model.parameters() if p.requires_grad]

def build_optimizer(
    tune: str,
    backbone_wrapper,
    head: nn.Module,
    lr_head: float,
    wd_head: float,
    lr_ln: float,
    wd_ln: float
) -> Optional[torch.optim.Optimizer]:

    tune = tune.lower()
    tune_head = ("head" in tune)
    tune_ln = ("ln" in tune)

    # 冻结/解冻 head 参数（如果你希望 tune=ln 时 head 完全不参与）
    if not tune_head:
        for p in head.parameters():
            p.requires_grad = False

    head_params = [p for p in head.parameters() if p.requires_grad]
    ln_params = collect_backbone_ln_params(backbone_wrapper) if tune_ln else []

    if (len(head_params) == 0) and (len(ln_params) == 0):
        return None

    groups = []

    if len(head_params) > 0:
        decay, no_decay = _split_decay(head_params)
        if len(decay) > 0:
            groups.append({"params": decay, "lr": lr_head, "weight_decay": wd_head})
        if len(no_decay) > 0:
            groups.append({"params": no_decay, "lr": lr_head, "weight_decay": 0.0})

    if len(ln_params) > 0:
        groups.append({"params": ln_params, "lr": lr_ln, "weight_decay": wd_ln})

    return torch.optim.AdamW(groups)
