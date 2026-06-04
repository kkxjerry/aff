from __future__ import annotations
import numpy as np
import torch
from torch.utils.data import Sampler

class CategoriesSampler(Sampler):
    """
    每个 batch 采样 n_cls 类，每类采样 n_per 张（shot+query），返回 index 列表。
    用于 episodic few-shot.
    """
    def __init__(self, labels, n_batch: int, n_cls: int, n_per: int):
        self.n_batch = n_batch
        self.n_cls = n_cls
        self.n_per = n_per

        labels = np.asarray(labels)
        self.classes = np.unique(labels).tolist()
        self.class_to_indices = {}
        for c in self.classes:
            self.class_to_indices[c] = np.where(labels == c)[0]

    def __len__(self):
        return self.n_batch

    def __iter__(self):
        for _ in range(self.n_batch):
            selected = np.random.choice(self.classes, self.n_cls, replace=False)
            batch = []
            for c in selected:
                idx = np.random.choice(self.class_to_indices[c], self.n_per, replace=False)
                batch.append(torch.from_numpy(idx))
            batch = torch.stack(batch).t().reshape(-1)  # [n_cls*n_per]
            yield batch.tolist()
