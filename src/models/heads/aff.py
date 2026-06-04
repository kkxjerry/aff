# src/models/heads/aff.py
# -*- coding: utf-8 -*-
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.heads.base import EpisodicHead
from src.episodic.episode import EpisodeTokens

@dataclass
class AFFHeadConfig:
    # modules + order
    order: str = "align,filter,fuse"           # any permutation of align/filter/fuse
    use_align: bool = True
    use_filter: bool = True
    use_fuse: bool = True

    # hyperparams
    keep_ratio: float = 0.7                   # rho in paper
    lambda_align: float = 1.0
    lambda_fuse: float = 1.0

    # reducer ablation
    reducer: str = "mnn"                      # mean|max|topk_mean|oneway_nn|mnn
    topk: int = 20                            # for topk_mean

    # robustness
    token_dropout_p: float = 0.0              # test-time token dropout
    dropout_apply_on: str = "after_pipeline"  # after_pipeline is enough

    # numerics
    normalize_tokens: bool = True             # Eq.(8) uses normalized tokens
    mnn_fallback: str = "oneway_nn"           # if |M|=0

def _parse_order(order: str) -> List[str]:
    ops = [x.strip().lower() for x in order.split(",") if x.strip()]
    valid = {"align","filter","fuse"}
    for o in ops:
        if o not in valid:
            raise ValueError(f"Unknown op in order: {o}")
    # allow missing ops (for ablation)
    return ops

def _mnn_score(S: torch.Tensor, fallback: str = "oneway_nn") -> torch.Tensor:
    # S: [m, mb]
    r_idx = S.argmax(dim=1)    # [m]
    c_idx = S.argmax(dim=0)    # [mb]
    i = torch.arange(S.size(0), device=S.device)
    mnn_mask = (c_idx[r_idx] == i)
    vals = S[i[mnn_mask], r_idx[mnn_mask]]
    if vals.numel() > 0:
        return vals.mean()
    # fallback when |M|=0
    if fallback == "oneway_nn":
        return S.max(dim=1).values.mean()
    return torch.tensor(0.0, device=S.device)

def _reduce_score(S: torch.Tensor, reducer: str, topk: int, mnn_fallback: str) -> torch.Tensor:
    reducer = reducer.lower()
    if reducer == "mean":
        return S.mean()
    if reducer == "max":
        return S.max()
    if reducer == "topk_mean":
        k = min(max(1, topk), S.numel())
        return S.flatten().topk(k=k).values.mean()
    if reducer == "oneway_nn":
        return S.max(dim=1).values.mean()
    if reducer == "mnn":
        return _mnn_score(S, fallback=mnn_fallback)
    raise ValueError(f"Unknown reducer: {reducer}")

class AFFHead(EpisodicHead):
    """
    Paper-style AFF:
      Align (Eq.2) -> Filter top-rho (Eq.3-5) -> Fuse (Eq.6)
      Support bank: stack K-shot (Eq.7)
      Similarity: cosine via normalization (Eq.8)
      Reducer: MNN default (Eq.9-10) + ablations
    """
    def __init__(self, cfg: AFFHeadConfig):
        super().__init__()
        self.cfg = cfg
        self.ops = _parse_order(cfg.order)

    def _align(self, patches: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
        if (not self.cfg.use_align) or (self.cfg.lambda_align == 0):
            return patches
        c = F.normalize(cls, dim=-1)
        p_hat = F.normalize(patches, dim=-1)
        coef = (p_hat * c[None, :]).sum(-1, keepdim=True)  # [L,1]
        return patches + self.cfg.lambda_align * coef * c[None, :]

    def _filter(self, patches: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
        if not self.cfg.use_filter:
            return patches
        L = patches.size(0)
        m = max(1, int(round(self.cfg.keep_ratio * L)))
        m = min(m, L)
        with torch.no_grad():
            s = torch.einsum("ld,d->l", F.normalize(patches, dim=-1), F.normalize(cls, dim=-1))
            idx = s.topk(k=m, dim=0).indices
        return patches.index_select(0, idx)

    def _fuse(self, patches: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
        if (not self.cfg.use_fuse) or (self.cfg.lambda_fuse == 0):
            return patches
        return patches + self.cfg.lambda_fuse * cls[None, :]

    def _token_dropout(self, tokens: torch.Tensor) -> torch.Tensor:
        p = self.cfg.token_dropout_p
        if p <= 0:
            return tokens
        # test-time only：如果你想强制只在 eval 生效，用 `if self.training: return tokens`
        L = tokens.size(0)
        keep = max(1, int(round((1.0 - p) * L)))
        if keep >= L:
            return tokens
        idx = torch.randperm(L, device=tokens.device)[:keep]
        return tokens.index_select(0, idx)

    def _process_one(self, patches: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
        x = patches
        for op in self.ops:
            if op == "align":
                x = self._align(x, cls)
            elif op == "filter":
                x = self._filter(x, cls)
            elif op == "fuse":
                x = self._fuse(x, cls)

        if self.cfg.dropout_apply_on == "after_pipeline":
            x = self._token_dropout(x)
        return x

    def build_support(self, ep: EpisodeTokens) -> Dict[str, Any]:
        W, K = ep.spec.way, ep.spec.shot
        s_cls_by_c = ep.support_cls_by_class()      # [W,K,D]
        s_patch_by = ep.support_patch_by_class()    # [K,W,L,D]

        banks: List[torch.Tensor] = []
        for c in range(W):
            per_shot = []
            for k in range(K):
                H = self._process_one(s_patch_by[k, c], s_cls_by_c[c, k])  # [m_k, D]
                per_shot.append(H)
            Bc = torch.cat(per_shot, dim=0)  # Eq.(7): [m_b, D]
            banks.append(Bc)

        return {"banks": banks}

    def score(self, ep: EpisodeTokens, state: Dict[str, Any]) -> torch.Tensor:
        W = ep.spec.way
        banks = state["banks"]  # list of [m_b, D]

        q_cls = ep.query_cls()      # [W*Q, D]
        q_patch = ep.query_patch()  # [W*Q, L, D]

        logits = []
        for qi in range(q_patch.size(0)):
            Hq = self._process_one(q_patch[qi], q_cls[qi])  # [m, D]
            if self.cfg.normalize_tokens:
                Hq_n = F.normalize(Hq, dim=-1)
            row = []
            for c in range(W):
                Bc = banks[c]
                if self.cfg.normalize_tokens:
                    Bc_n = F.normalize(Bc, dim=-1)
                    S = Hq_n @ Bc_n.t()  # Eq.(8): [m, m_b]
                else:
                    S = Hq @ Bc.t()
                score = _reduce_score(S, self.cfg.reducer, self.cfg.topk, self.cfg.mnn_fallback)
                row.append(score)
            logits.append(torch.stack(row))
        return torch.stack(logits, dim=0)  # [W*Q, W]
