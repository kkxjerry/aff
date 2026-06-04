# -*- coding: utf-8 -*-
from dataclasses import dataclass
import torch

@dataclass
class EpisodeSpec:
    way: int
    shot: int
    query: int

class EpisodeTokens:
    """
    约定 batch 排列与您现有 CategoriesSampler 对齐：
    batch = [ (shot+query) rounds, each round has 'way' classes ] flatten row-major
    => 前 way*shot 是 support，后 way*query 是 query。
    """
    def __init__(self, cls: torch.Tensor, patch: torch.Tensor, spec: EpisodeSpec):
        self.cls = cls          # [B, D]
        self.patch = patch      # [B, L, D]
        self.spec = spec
        self.W, self.S, self.Q = spec.way, spec.shot, spec.query
        self.n_support = self.W * self.S

        B = cls.size(0)
        assert B == self.W * (self.S + self.Q), f"B={B} != way*(shot+query)"

    @property
    def device(self):
        return self.cls.device

    def split(self):
        s_cls = self.cls[:self.n_support]
        q_cls = self.cls[self.n_support:]
        s_patch = self.patch[:self.n_support]
        q_patch = self.patch[self.n_support:]
        return s_cls, q_cls, s_patch, q_patch

    def support_cls_by_class(self):
        s_cls, _, _, _ = self.split()
        # [W,S,D]
        return s_cls.view(self.S, self.W, -1).permute(1,0,2).contiguous()

    def support_patch_by_class(self):
        _, _, s_patch, _ = self.split()
        # [S,W,L,D]
        S, W = self.S, self.W
        L, D = s_patch.size(1), s_patch.size(2)
        return s_patch.view(S, W, L, D)

    def query_cls(self):
        _, q_cls, _, _ = self.split()
        return q_cls  # [W*Q, D]

    def query_patch(self):
        _, _, _, q_patch = self.split()
        return q_patch  # [W*Q, L, D]

    def labels(self):
        return torch.arange(self.W, device=self.device).repeat(self.Q)
