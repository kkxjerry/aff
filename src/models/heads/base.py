# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
from typing import Any
from src.episodic.episode import EpisodeTokens

class EpisodicHead(nn.Module):
    """
    所有 head 统一成：build_support -> score
    """
    def build_support(self, ep: EpisodeTokens) -> Any:
        raise NotImplementedError

    def score(self, ep: EpisodeTokens, state: Any) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, ep: EpisodeTokens) -> torch.Tensor:
        state = self.build_support(ep)
        logits = self.score(ep, state)
        return logits
