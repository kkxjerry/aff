# -*- coding: utf-8 -*-
from typing import Tuple, Optional, Literal, Dict, Any
import os

import torch
import torch.nn as nn


Backend = Literal["dinov3", "dinov2_hf", "clip_openai"]


class BackboneWrapper(nn.Module):
    """
    Unified wrapper for:
      - DINOv3 (torch.hub local repo, weights=ckpt)
      - DINOv2 (local Hugging Face model directory)
      - CLIP (OpenAI CLIP cache directory)

    Contract:
      - extract_tokens(x) -> (cls, patch)
        cls:   [B, D]
        patch: [B, L, D]  (or None for CLIP unless return_patch_for_clip=True)
    """

    def __init__(
        self,
        backend: Backend,
        # --- DINOv3 args ---
        repo_dir: Optional[str] = None,
        ckpt: Optional[str] = None,
        model_name: str = "dinov3_vitb16",
        # --- DINOv2 HF args ---
        # ckpt: Optional[str] = None,          # local Hugging Face model directory
        # --- CLIP args ---
        clip_name: str = "ViT-B/32",
        # ckpt: str = None,                    # local CLIP cache directory
        return_patch_for_clip: bool = True,
        # --- shared ---
        img_size: int = 224,
        patch_size: int = 16,
        unfreeze_ln: bool = False,
        verbose: bool = True,
    ):
        super().__init__()
        self.backend = backend
        self.img_size = img_size
        self.patch_size = patch_size
        self.return_patch_for_clip = return_patch_for_clip

        self.model: nn.Module

        # These are used only for specific backends
        self._hf_proc = None
        self._clip_preprocess = None

        if backend == "dinov3":
            assert repo_dir is not None and ckpt is not None, "dinov3 requires repo_dir and ckpt"
            self.model = torch.hub.load(repo_dir, model_name, source="local", weights=ckpt)

        elif backend == "dinov2_hf":
            # assert ckpt is not None, "dinov2_hf requires ckpt (local HF folder)"
            from transformers import AutoImageProcessor, AutoModel
            self._hf_proc = AutoImageProcessor.from_pretrained(ckpt, local_files_only=True)
            self.model = AutoModel.from_pretrained(ckpt, local_files_only=True)

        elif backend == "clip_openai":
            import clip  # openai/CLIP
            self.model, self._clip_preprocess = clip.load(
                clip_name,
                device="cpu",            # keep on CPU for now; caller will .to(device)
                jit=False,
                download_root=ckpt,
            )
        else:
            raise ValueError(f"Unknown backend: {backend}")

        self.model.eval()

        # Freeze everything by default
        for p in self.model.parameters():
            p.requires_grad = False

        if unfreeze_ln:
            self._unfreeze_layernorms(self.model, verbose)

        if verbose:
            print(f"[BackboneWrapper] backend={backend} model={type(self.model).__name__}")

    @staticmethod
    def _unfreeze_layernorms(backbone: nn.Module, verbose: bool):
        ln_names = {"LayerNorm", "LayerNormFp32", "FusedLayerNorm", "RMSNorm"}
        n = 0
        for name, module in backbone.named_modules():
            is_ln = (
                isinstance(module, nn.LayerNorm)
                or (module.__class__.__name__ in ln_names)
                or ("norm" in name.lower())
            )
            if is_ln:
                for p in module.parameters(recurse=True):
                    if not p.requires_grad:
                        p.requires_grad = True
                        n += p.numel()
        if verbose:
            print(f"[Unfreeze LN] Unfroze {n} parameters in LayerNorm-like modules.")

    @torch.no_grad()
    def probe_dims(self, device: str = "cuda"):
        dummy = torch.randn(1, 3, self.img_size, self.img_size, device=device)
        cls, patch = self.extract_tokens(dummy)
        D = cls.shape[-1]
        L = 0 if patch is None else patch.shape[1]
        return D, L

    def extract_tokens(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        x: preprocessed tensor [B,3,H,W] already on correct device.
        returns:
          cls:   [B, D]
          patch: [B, L, D] or None (CLIP default)
        """
        if self.backend == "dinov3":
            return self._extract_dinov3(x)

        if self.backend == "dinov2_hf":
            return self._extract_dinov2_hf(x)

        if self.backend == "clip_openai":
            return self._extract_clip(x)

        raise RuntimeError("unreachable")

    # -------------------------
    # backend implementations
    # -------------------------
    def _extract_dinov3(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Keep your original DINOv3 approach (intermediate layers)
        feats = self.model.get_intermediate_layers(
            x, n=1, reshape=False, return_class_token=True, norm=True
        )
        outs, cls = feats[0]  # outs: [B, N, D], cls: [B, D]
        L = (self.img_size // self.patch_size) ** 2
        patch = outs[:, :L, :]
        return cls, patch

    def _extract_dinov2_hf(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        HF DINOv2 output:
          last_hidden_state: [B, 1+N, C] (CLS + patch tokens)
        Here N depends on model patch size and input size; we align with (img_size/patch_size)^2 if possible.
        """
        out = self.model(pixel_values=x)
        h = out.last_hidden_state           # [B, 1+N, C]
        cls = h[:, 0]                       # [B, C]
        patch_all = h[:, 1:]                # [B, N, C]

        # align to expected L if user provided patch_size/img_size
        L_expected = (self.img_size // self.patch_size) ** 2
        if patch_all.shape[1] >= L_expected:
            patch = patch_all[:, :L_expected, :]
        else:
            # fallback: use whatever it has
            patch = patch_all
        return cls, patch

    def _extract_clip(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Extract OpenAI CLIP ViT tokens.

        Token mode is controlled by AFF_CLIP_TOKEN_MODE:
          - raw: transformer output before ln_post/proj, dim=width
          - ln: ln_post applied to all tokens, dim=width
          - ln_norm: ln + L2 normalize cls/patch
          - proj: ln_post + visual projection applied to all tokens, dim=embed
          - proj_norm: proj + L2 normalize cls/patch
          - global_repeat: legacy compatibility path, repeats encode_image() CLS
        """
        if not hasattr(self.model, "visual"):
            raise RuntimeError("CLIP model has no visual tower")

        mode = os.environ.get("AFF_CLIP_TOKEN_MODE", "proj_norm")
        visual = self.model.visual

        if mode == "global_repeat":
            if not hasattr(self.model, "encode_image"):
                raise RuntimeError("CLIP model has no encode_image() fallback")
            cls = self.model.encode_image(x)
            cls = cls / (cls.norm(dim=-1, keepdim=True) + 1e-6)
            if not self.return_patch_for_clip:
                return cls, None
            L = (self.img_size // self.patch_size) ** 2
            return cls, cls.unsqueeze(1).repeat(1, L, 1)

        if not all(hasattr(visual, name) for name in ["conv1", "class_embedding", "positional_embedding", "ln_pre", "transformer", "ln_post"]):
            if not hasattr(self.model, "encode_image"):
                raise RuntimeError("CLIP model has no encode_image() fallback")
            cls = self.model.encode_image(x)
            cls = cls / (cls.norm(dim=-1, keepdim=True) + 1e-6)
            return cls, None

        x = visual.conv1(x)                         # [B, width, grid, grid]
        x = x.reshape(x.shape[0], x.shape[1], -1)   # [B, width, L]
        x = x.permute(0, 2, 1)                      # [B, L, width]
        cls_tok = visual.class_embedding.to(x.dtype)
        cls_tok = cls_tok + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([cls_tok, x], dim=1)           # [B, 1+L, width]
        x = x + visual.positional_embedding.to(x.dtype)
        x = visual.ln_pre(x)

        x = x.permute(1, 0, 2)                      # NLD -> LND
        x = visual.transformer(x)
        x = x.permute(1, 0, 2)                      # LND -> NLD

        if mode == "raw":
            tokens = x
        elif mode in {"ln", "ln_norm", "proj", "proj_norm"}:
            tokens = visual.ln_post(x)
            if mode in {"proj", "proj_norm"} and visual.proj is not None:
                tokens = tokens @ visual.proj
        else:
            raise ValueError(f"Unknown AFF_CLIP_TOKEN_MODE={mode}")

        cls = tokens[:, 0, :]
        patch = None if not self.return_patch_for_clip else tokens[:, 1:, :]

        if mode.endswith("_norm"):
            cls = cls / (cls.norm(dim=-1, keepdim=True) + 1e-6)
            if patch is not None:
                patch = patch / (patch.norm(dim=-1, keepdim=True) + 1e-6)

        return cls, patch

    # -------------------------
    # optional preprocess helpers
    # -------------------------
    def preprocess_pil(self, pil_image) -> torch.Tensor:
        """
        Optional convenience: preprocess a PIL image into tensor [1,3,H,W].
        Use ONLY if you need preprocessing inside wrapper.
        Your training code can still do its own preprocessing and call extract_tokens directly.
        """
        if self.backend == "dinov2_hf":
            assert self._hf_proc is not None
            return self._hf_proc(images=pil_image, return_tensors="pt")["pixel_values"]

        if self.backend == "clip_openai":
            assert self._clip_preprocess is not None
            return self._clip_preprocess(pil_image).unsqueeze(0)

        # dinov3: no official preprocess here; assume ImageNet mean/std outside
        raise NotImplementedError("dinov3 preprocess is dataset/domain-specific; do it outside.")



