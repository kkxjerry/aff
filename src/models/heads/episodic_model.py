# -*- coding: utf-8 -*-
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.episodic.episode import EpisodeSpec, EpisodeTokens

class EpisodicModel(nn.Module):
    def __init__(self, backbone, head, spec: EpisodeSpec, temperature: float = 1.0, amp: bool = True):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.spec = spec
        self.temperature = temperature
        self.amp = amp

    def forward_episode(self, images: torch.Tensor):
        # 只对 backbone 做 autocast（更安全；head 自己做 float/normalize）
        with torch.amp.autocast('cuda', enabled=self.amp):
            t1 =time.time()
            cls, patch = self.backbone.extract_tokens(images)
            t2 = time.time()
        ep = EpisodeTokens(cls=cls, patch=patch, spec=self.spec)
        t3 = time.time()
        logits = self.head(ep) / self.temperature
        labels = ep.labels()
        loss = F.cross_entropy(logits, labels)
        t4 = time.time()
        # print(f"backbone: {t2 - t1:.4f}s, episode_tokens: {t3 - t2:.4f}s, head+loss: {t4 - t3:.4f}s, total: {t4 - t1:.4f}s")
        return loss, logits.detach(), labels
