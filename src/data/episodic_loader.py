# -*- coding: utf-8 -*-
import os
from torchvision import datasets
from torch.utils.data import DataLoader

from .transforms import make_transforms
from .samplers import CategoriesSampler

def build_episode_loader(split_root: str, way: int, shot: int, query: int, n_episodes: int,
                         num_workers: int = 8, train: bool = True):
    ds = datasets.ImageFolder(split_root, transform=make_transforms(train=train))
    labels = [y for (_, y) in ds.samples]
    sampler = CategoriesSampler(labels, n_batch=n_episodes, n_cls=way, n_per=shot+query)
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=num_workers,
                        pin_memory=True)
    return loader, len(ds.classes)
