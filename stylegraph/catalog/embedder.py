"""Image embedders.

CLIPEmbedder: real path — open_clip ViT-B/32 (512-d), lazy-imported.
HistogramEmbedder: dependency-free fallback used for local dev/tests — a
color-histogram + downsampled-luminance embedding. It is NOT a semantic
substitute for CLIP; it exists so the pipeline is runnable and testable
without a GPU/torch. Swap is one line via `get_embedder()`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


class HistogramEmbedder:
    """Deterministic 512-d embedding: 3x8x8x8=... simplified to RGB 8-bin
    joint histogram (512 dims). Similar colors/patterns land near each other,
    which is enough to exercise vector search end-to-end."""

    dim = 512

    def embed_image(self, path: str | Path) -> np.ndarray:
        img = np.asarray(Image.open(path).convert("RGB").resize((64, 64)))
        bins = (img // 32).reshape(-1, 3)  # 8 bins/channel
        idx = bins[:, 0] * 64 + bins[:, 1] * 8 + bins[:, 2]
        hist = np.bincount(idx, minlength=512).astype(np.float32)
        return hist / (np.linalg.norm(hist) + 1e-12)

    def embed_text(self, text: str) -> np.ndarray:
        # crude lexical->color prior so text-to-image search demos work offline
        colors = {"red": (6, 1, 1), "blue": (1, 2, 6), "black": (0, 0, 0),
                  "white": (7, 7, 7), "green": (1, 5, 2), "yellow": (7, 6, 1)}
        vec = np.zeros(512, dtype=np.float32)
        for word, (r, g, b) in colors.items():
            if word in text.lower():
                vec[r * 64 + g * 8 + b] = 1.0
        n = np.linalg.norm(vec)
        return vec / n if n else np.full(512, 1 / 512, dtype=np.float32)

    def embed_images(self, paths: list[str | Path]) -> np.ndarray:
        return np.stack([self.embed_image(p) for p in paths])


class CLIPEmbedder:
    """open_clip wrapper — text and image share the embedding space, which is
    what makes 'search by text OR image' one index instead of two."""

    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "laion2b_s34b_b79k"):
        import open_clip  # lazy
        import torch

        self._torch = torch
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()
        self.dim = self.model.visual.output_dim

    def embed_image(self, path) -> np.ndarray:
        img = self.preprocess(Image.open(path).convert("RGB")).unsqueeze(0)
        with self._torch.no_grad():
            v = self.model.encode_image(img)
            v = v / v.norm(dim=-1, keepdim=True)
        return v.squeeze(0).numpy().astype(np.float32)

    def embed_text(self, text: str) -> np.ndarray:
        tokens = self.tokenizer([text])
        with self._torch.no_grad():
            v = self.model.encode_text(tokens)
            v = v / v.norm(dim=-1, keepdim=True)
        return v.squeeze(0).numpy().astype(np.float32)

    def embed_images(self, paths) -> np.ndarray:
        return np.stack([self.embed_image(p) for p in paths])


def get_embedder():
    try:
        from stylegraph.config import settings
        return CLIPEmbedder(settings.clip_model, settings.clip_pretrained)
    except Exception:
        return HistogramEmbedder()
