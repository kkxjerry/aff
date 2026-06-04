# -*- coding: utf-8 -*-
import math
import torch
import torch.nn as nn
from tqdm import tqdm

class Trainer:
    def __init__(self, model: nn.Module, optimizer=None, grad_clip=1.0, amp=True):
        self.model = model
        self.opt = optimizer
        self.grad_clip = grad_clip
        self.amp = amp
        self.scaler = torch.amp.GradScaler('cuda', enabled=amp)

    def fit(self, train_loader, test_loader, epochs: int):
        assert self.opt is not None, "fit() 需要 optimizer；若 tune=none 请直接 evaluate()"

        for ep in range(1, epochs+1):
            self.model.train()  # 统一交给模型/模块自己决定（LN/Dropout等）
            run = 0.0
            pbar = tqdm(train_loader, desc=f"[Train] Epoch {ep}/{epochs}")
            for images, _ in pbar:
                images = images.to(next(self.model.parameters()).device, non_blocking=True)
                self.opt.zero_grad(set_to_none=True)

                loss, _, _ = self.model.forward_episode(images)

                self.scaler.scale(loss).backward()
                if self.grad_clip and self.grad_clip > 0:
                    self.scaler.unscale_(self.opt)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.opt)
                self.scaler.update()

                run += loss.item()
                pbar.set_postfix(loss=f"{run/(pbar.n or 1):.4f}")

            self.model.eval()
            mean, ci = self.evaluate(test_loader)
            print(f"[Epoch {ep}] TEST ACC={mean:.4f} ± {ci:.4f}")

    @torch.no_grad()
    def evaluate(self, loader):
        import numpy as np
        import  time
        acc = []
        device = next(self.model.parameters()).device
        self.model.eval()
        for images, _ in tqdm(loader, desc="[Eval]", leave=False):
            images = images.to(device, non_blocking=True)
            _, logits, labels = self.model.forward_episode(images)
            preds = logits.argmax(dim=1)
            acc.append((preds == labels).float().mean().item())
        arr = np.array(acc)
        return arr.mean(), 1.96 * arr.std(ddof=1) / math.sqrt(len(arr))
