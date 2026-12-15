"""SigLIP2 (B/16 NaFlex) text and image encoders in pure torch.
Weights and tokenizer are not bundled; point the paths at a local copy.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

PATCH_SIZE = 16
MAX_SEQUENCE_LEN = 256
TEXT_LEN = 64
EOS_ID = 1
PAD_ID = 0
LN_EPS = 1e-6
NORM_EPS = 1e-8
NUM_HEADS = 12
HEAD_DIM = 64
POSEMB_GRID = 16
POSEMB_MAX = 64


class Siglip2Tokenizer:
    """Gemma BPE tokenizer with the research preprocessing (lowercase, sticky
    EOS at the truncation point, zero padding to 64 tokens)."""

    def __init__(self, tokenizer_path: str | Path) -> None:
        from tokenizers import Tokenizer
        self._tokenizer = Tokenizer.from_file(str(tokenizer_path))

    def encode(self, text: str) -> np.ndarray:
        ids = self._tokenizer.encode(text.lower()).ids
        if len(ids) >= TEXT_LEN:
            ids = ids[:TEXT_LEN - 1]
        ids.append(EOS_ID)
        ids.extend([PAD_ID] * (TEXT_LEN - len(ids)))
        return np.asarray(ids, dtype=np.int64)


def resize_to_sequence(image_hw, patch_size: int = PATCH_SIZE,
                       max_sequence_len: int = MAX_SEQUENCE_LEN):
    """Binary-search the resize ratio."""
    h, w = image_hw

    def get_target_hw(ratio):
        target_h = int(np.ceil(h * ratio / patch_size) * patch_size)
        target_w = int(np.ceil(w * ratio / patch_size) * patch_size)
        return max(target_h, patch_size), max(target_w, patch_size)

    def is_feasible(ratio):
        th, tw = get_target_hw(ratio)
        return (th // patch_size) * (tw // patch_size) <= max_sequence_len

    lo, hi, best = 1e-6, 100.0, 1e-6
    for _ in range(50):
        mid = (lo + hi) / 2.0
        if is_feasible(mid):
            best = mid
            lo = mid
        else:
            hi = mid
    return get_target_hw(best)


def preprocess_image(image, patch_size: int = PATCH_SIZE,
                     max_sequence_len: int = MAX_SEQUENCE_LEN):
    """NaFlex preprocessing: resize, normalize to [-1, 1], flatten patches
    row-major, zero-pad to the static sequence length.

    image: file path or HWC uint8 array. Returns (patches, patch_types,
    y_coords, x_coords) plus the patch-grid shape (nh, nw).
    """
    from PIL import Image
    if isinstance(image, np.ndarray):
        img = Image.fromarray(image.astype(np.uint8)).convert("RGB")
    else:
        img = Image.open(image).convert("RGB")
    img_np = np.asarray(img, dtype=np.float32)
    target_h, target_w = resize_to_sequence(img_np.shape[:2], patch_size, max_sequence_len)
    img_resized = img.resize((target_w, target_h), Image.BILINEAR)
    img_np = np.asarray(img_resized, dtype=np.float32) / 127.5 - 1.0

    nh, nw = target_h // patch_size, target_w // patch_size
    patches = (img_np.reshape(nh, patch_size, nw, patch_size, 3)
               .transpose(0, 2, 1, 3, 4).reshape(nh * nw, -1).astype(np.float32))
    coords = np.stack(np.meshgrid(np.arange(nh), np.arange(nw), indexing="ij"), axis=-1)
    y_coords, x_coords = coords[..., 0].reshape(-1), coords[..., 1].reshape(-1)
    patch_types = np.ones(nh * nw, dtype=np.int64)

    pad_len = max_sequence_len - nh * nw
    if pad_len > 0:
        patches = np.concatenate(
            [patches, np.zeros((pad_len, patches.shape[1]), dtype=np.float32)], axis=0)
        y_coords = np.concatenate([y_coords, np.zeros(pad_len, dtype=np.int64)])
        x_coords = np.concatenate([x_coords, np.zeros(pad_len, dtype=np.int64)])
        patch_types = np.concatenate([patch_types, np.zeros(pad_len, dtype=np.int64)])
    return patches, patch_types, y_coords.astype(np.int64), x_coords.astype(np.int64), nh, nw


def _resize_weights(in_size: int, out_size: int, scale: float) -> np.ndarray:
    """TF/JAX-compatible antialiased bilinear resize weights, shape (in, out).

    Matches jax.image.scale_and_translate: sample centers follow
    (j + 0.5) / scale - 0.5, the bilinear kernel is stretched by
    max(1 / scale, 1), weights are L1-normalized over inputs per output, and
    outputs whose sample location falls outside [-0.5, in - 0.5] are zeroed.
    """
    inv_scale = 1.0 / scale
    kernel_scale = max(inv_scale, 1.0)
    centers = (np.arange(out_size, dtype=np.float64) + 0.5) * inv_scale - 0.5
    xs = np.arange(in_size, dtype=np.float64)
    weights = np.maximum(0.0, 1.0 - np.abs(centers[None, :] - xs[:, None]) / kernel_scale)
    totals = weights.sum(axis=0, keepdims=True)
    eps = 1000.0 * float(np.finfo(np.float32).eps)
    weights = np.where(np.abs(totals) > eps,
                       weights / np.where(totals != 0, totals, 1), 0.0)
    out_of_range = (centers < -0.5) | (centers > in_size - 0.5)
    weights[:, out_of_range] = 0.0
    return weights.astype(np.float32)


def resize_posemb(posemb: np.ndarray, nh: int, nw: int,
                  out_len: int = POSEMB_MAX) -> np.ndarray:
    """Resize the 2D positional embedding like big_vision's _pos_emb_resize:
    antialiased bilinear resize to the static grid with per-axis scale
    grid_size / POSEMB_GRID.
    """
    weights_h = _resize_weights(POSEMB_GRID, out_len, nh / POSEMB_GRID)
    weights_w = _resize_weights(POSEMB_GRID, out_len, nw / POSEMB_GRID)
    return np.einsum("ha,wb,hwc->abc", weights_h, weights_w, posemb).astype(np.float32)


class _Layer:
    """One transformer encoder block from the layer-stacked checkpoint."""

    def __init__(self, params: dict, idx: int, prefix: str, device: str) -> None:
        def take(name: str) -> torch.Tensor:
            return torch.tensor(
                np.asarray(params[f"{prefix}/{name}"])[idx],
                dtype=torch.float32, device=device)

        attn = "MultiHeadDotProductAttention_0"
        mlp = "MlpBlock_0"
        self.ln0_scale, self.ln0_bias = take("LayerNorm_0/scale"), take("LayerNorm_0/bias")
        self.ln1_scale, self.ln1_bias = take("LayerNorm_1/scale"), take("LayerNorm_1/bias")
        self.q_kernel, self.q_bias = take(f"{attn}/query/kernel"), take(f"{attn}/query/bias")
        self.k_kernel, self.k_bias = take(f"{attn}/key/kernel"), take(f"{attn}/key/bias")
        self.v_kernel, self.v_bias = take(f"{attn}/value/kernel"), take(f"{attn}/value/bias")
        self.o_kernel = take(f"{attn}/out/kernel").reshape(NUM_HEADS * HEAD_DIM, -1)
        self.o_bias = take(f"{attn}/out/bias")
        self.fc0_kernel, self.fc0_bias = take(f"{mlp}/Dense_0/kernel"), take(f"{mlp}/Dense_0/bias")
        self.fc1_kernel, self.fc1_bias = take(f"{mlp}/Dense_1/kernel"), take(f"{mlp}/Dense_1/bias")


def _layer_norm(x: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(x, (x.shape[-1],), weight=scale, bias=bias, eps=LN_EPS)


def _mha(layer: _Layer, x: torch.Tensor, kv: torch.Tensor,
         mask: torch.Tensor | None = None) -> torch.Tensor:
    n, q_len, _ = x.shape
    q = torch.einsum("nqd,dhc->nqhc", x, layer.q_kernel) + layer.q_bias
    k = torch.einsum("nsd,dhc->nshc", kv, layer.k_kernel) + layer.k_bias
    v = torch.einsum("nsd,dhc->nshc", kv, layer.v_kernel) + layer.v_bias
    q = q / math.sqrt(HEAD_DIM)
    logits = torch.einsum("nqhc,nshc->nhqs", q, k)
    if mask is not None:
        logits = torch.where(mask, logits, torch.finfo(logits.dtype).min)
    attn = torch.softmax(logits, dim=-1)
    out = torch.einsum("nhqs,nshc->nqhc", attn, v)
    out = out.reshape(n, q_len, -1) @ layer.o_kernel + layer.o_bias
    return out


def _mlp(layer: _Layer, y: torch.Tensor) -> torch.Tensor:
    y = F.gelu(y @ layer.fc0_kernel + layer.fc0_bias, approximate="tanh")
    return y @ layer.fc1_kernel + layer.fc1_bias


def _block(layer: _Layer, x: torch.Tensor,
           mask: torch.Tensor | None = None) -> torch.Tensor:
    y = _layer_norm(x, layer.ln0_scale, layer.ln0_bias)
    x = x + _mha(layer, y, y, mask=mask)
    y = _layer_norm(x, layer.ln1_scale, layer.ln1_bias)
    return x + _mlp(layer, y)


class _Tower:
    """The 12-layer pre-LN transformer shared by both towers."""

    def __init__(self, params: dict, prefix: str, device: str, depth: int = 12) -> None:
        self.layers = [_Layer(params, idx, f"{prefix}/encoderblock", device)
                       for idx in range(depth)]
        self.norm_scale = torch.tensor(
            np.asarray(params[f"{prefix}/encoder_norm/scale"]),
            dtype=torch.float32, device=device)
        self.norm_bias = torch.tensor(
            np.asarray(params[f"{prefix}/encoder_norm/bias"]),
            dtype=torch.float32, device=device)

    def encode(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        for layer in self.layers:
            x = _block(layer, x, mask=mask)
        return _layer_norm(x, self.norm_scale, self.norm_bias)


class _MapHead:
    """Multihead attention pooling head of the image tower."""

    def __init__(self, params: dict, device: str) -> None:
        prefix = "params/img/MAPHead_0"

        def take(name: str) -> torch.Tensor:
            return torch.tensor(
                np.asarray(params[f"{prefix}/{name}"]),
                dtype=torch.float32, device=device)

        attn = "MultiHeadDotProductAttention_0"
        mlp = "MlpBlock_0"
        self.probe = take("probe")
        self.ln_scale = take("LayerNorm_0/scale")
        self.ln_bias = take("LayerNorm_0/bias")
        self.q_kernel, self.q_bias = take(f"{attn}/query/kernel"), take(f"{attn}/query/bias")
        self.k_kernel, self.k_bias = take(f"{attn}/key/kernel"), take(f"{attn}/key/bias")
        self.v_kernel, self.v_bias = take(f"{attn}/value/kernel"), take(f"{attn}/value/bias")
        self.o_kernel = take(f"{attn}/out/kernel").reshape(NUM_HEADS * HEAD_DIM, -1)
        self.o_bias = take(f"{attn}/out/bias")
        self.fc0_kernel, self.fc0_bias = take(f"{mlp}/Dense_0/kernel"), take(f"{mlp}/Dense_0/bias")
        self.fc1_kernel, self.fc1_bias = take(f"{mlp}/Dense_1/kernel"), take(f"{mlp}/Dense_1/bias")

    def __call__(self, x: torch.Tensor, pool_mask: torch.Tensor) -> torch.Tensor:
        probe = self.probe.expand(x.shape[0], -1, -1)
        mask = pool_mask.reshape(x.shape[0], 1, 1, -1).bool()
        x = _mha(self, probe, x, mask=mask)
        y = _layer_norm(x, self.ln_scale, self.ln_bias)
        return (x + _mlp(self, y))[:, 0]


class Siglip2:
    """SigLIP2 B/16 NaFlex two-tower encoder (torch reimplementation)."""

    def __init__(self, weights_path: str | Path, tokenizer_path: str | Path,
                 device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        archive = np.load(str(weights_path))
        params = {name[:-4] if name.endswith(".npy") else name: archive[name]
                  for name in archive.files}
        self.tokenizer = Siglip2Tokenizer(tokenizer_path)
        self.txt_embed = torch.tensor(
            params["params/txt/Embed_0/embedding"],
            dtype=torch.float32, device=self.device)
        self.txt_posemb = torch.tensor(
            params["params/txt/pos_embedding"],
            dtype=torch.float32, device=self.device)
        self.txt_head_kernel = torch.tensor(
            params["params/txt/head/kernel"],
            dtype=torch.float32, device=self.device)
        self.txt_head_bias = torch.tensor(
            params["params/txt/head/bias"],
            dtype=torch.float32, device=self.device)
        self.txt_tower = _Tower(params, "params/txt/Encoder_0", self.device)
        self.img_embed_kernel = torch.tensor(
            params["params/img/embedding/kernel"],
            dtype=torch.float32, device=self.device)
        self.img_embed_bias = torch.tensor(
            params["params/img/embedding/bias"],
            dtype=torch.float32, device=self.device)
        self.img_posemb = np.asarray(params["params/img/pos_embedding"],
                                     dtype=np.float32)
        self.img_tower = _Tower(params, "params/img/Transformer", self.device)
        self.map_head = _MapHead(params, self.device)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        ids = np.stack([self.tokenizer.encode(text) for text in texts])
        tokens = torch.tensor(ids, device=self.device)
        with torch.no_grad():
            x = self.txt_embed[tokens] + self.txt_posemb
            x = self.txt_tower.encode(x)
            x = x[:, -1, :] @ self.txt_head_kernel + self.txt_head_bias
            x = x / (torch.linalg.norm(x, dim=-1, keepdim=True) + NORM_EPS)
        return x.cpu().numpy().astype(np.float32)

    def encode_images(self, images: list) -> np.ndarray:
        outputs = []
        with torch.no_grad():
            for image in images:
                patches, patch_types, y_coords, x_coords, nh, nw = preprocess_image(image)
                n_patches = int(patch_types.sum())
                posemb = resize_posemb(self.img_posemb, nh, nw)
                pos = np.zeros((MAX_SEQUENCE_LEN, posemb.shape[-1]), dtype=np.float32)
                ys, xs = y_coords[:n_patches], x_coords[:n_patches]
                valid = (ys < POSEMB_MAX) & (xs < POSEMB_MAX)
                pos[:n_patches][valid] = posemb[ys[valid], xs[valid]]
                tokens = torch.tensor(patches, device=self.device).unsqueeze(0)
                tokens = tokens @ self.img_embed_kernel + self.img_embed_bias
                tokens = tokens + torch.tensor(pos, device=self.device).unsqueeze(0)
                sa_mask = torch.tensor(patch_types, dtype=torch.bool, device=self.device)
                sa_mask = (sa_mask.unsqueeze(0) & sa_mask.unsqueeze(1)).reshape(
                    1, 1, len(patch_types), len(patch_types))
                x = self.img_tower.encode(tokens, mask=sa_mask)
                pool_mask = torch.tensor(patch_types, device=self.device)
                outputs.append(self.map_head(x, pool_mask))
            stacked = torch.stack(outputs)
            stacked = stacked / (torch.linalg.norm(stacked, dim=-1, keepdim=True) + NORM_EPS)
        return stacked.cpu().numpy().astype(np.float32)


class Siglip2TextEncoder:
    """TextEncoder protocol wrapper around the shared Siglip2 core."""

    def __init__(self, core: Siglip2) -> None:
        self._core = core

    def encode(self, texts: list[str]) -> np.ndarray:
        return self._core.encode_texts(texts)


class Siglip2ImageEncoder:
    """ImageEncoder protocol wrapper around the shared Siglip2 core."""

    def __init__(self, core: Siglip2) -> None:
        self._core = core

    def encode(self, images: list) -> np.ndarray:
        return self._core.encode_images(images)
