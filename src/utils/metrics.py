# -*- coding: utf-8 -*-
import torch
import torch.nn.functional as F

def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x / (x.norm(dim=dim, keepdim=True) + eps)

def cosine_sim(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    A = l2norm(A, -1); B = l2norm(B, -1)
    return A @ B.T

def diverse_topm(pool: torch.Tensor, guide: torch.Tensor, m: int) -> torch.Tensor:
    N, D = pool.size()
    m = min(m, N)
    P = F.normalize(pool, dim=-1)
    g = F.normalize(guide, dim=-1)

    sim0 = P @ g
    first = sim0.argmax()
    sel_idx = [first.item()]

    sims = P @ P.t()
    dist = 1.0 - sims
    chosen = torch.tensor(sel_idx, device=pool.device)
    min_dist = dist[:, chosen].min(dim=1).values

    for _ in range(1, m):
        min_dist[chosen] = -1.0
        nxt = min_dist.argmax()
        sel_idx.append(nxt.item())
        chosen = torch.tensor(sel_idx, device=pool.device)
        min_dist = dist[:, chosen].min(dim=1).values

    return pool[sel_idx, :]
