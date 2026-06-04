# -*- coding: utf-8 -*-
import torch
import torch.nn.functional as F
from dataclasses import dataclass
from src.models.heads.base import EpisodicHead
from src.episodic.episode import EpisodeTokens

@dataclass
class ProtoHeadConfig:
    normalize: bool = True

class ProtoHead(EpisodicHead):
    def __init__(self, cfg: ProtoHeadConfig):
        super().__init__()
        self.cfg = cfg

    def build_support(self, ep: EpisodeTokens):
        s_by_c = ep.support_cls_by_class()  # [W,S,D]
        proto = s_by_c.mean(dim=1)         # [W,D]
        if self.cfg.normalize:
            proto = F.normalize(proto, dim=-1)
        return {"proto": proto}

    def score(self, ep: EpisodeTokens, state):
        q = ep.query_cls()                 # [W*Q,D]
        proto = state["proto"]             # [W,D]
        if self.cfg.normalize:
            q = F.normalize(q, dim=-1)
        logits = q @ proto.t()             # cosine if normalized
        return logits
