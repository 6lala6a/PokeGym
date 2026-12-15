"""Load multimodal samples, encode them during graph construction, and score rollouts.
"""

from __future__ import annotations

import importlib
import json
import os
import re
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from PIL import Image
from torch_geometric.data import Data

from .graph import EDGE_TYPES, build_cross_modal_graph

CONFIG_STEMS = ("strategies", "macro_actions", "visual_enhancements")
FRAME_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

BASE_FIELDS = {"task_name", "config_idx", "score"}
VECTOR_FIELDS = {"E_L", "E_v_list", "E_a_list"}
TEXT_FIELDS = {"L_text", "A_texts"}


def load_embedding_cache(path: str | Path) -> list[dict[str, Any]]:
    """Load a trusted local PyTorch cache file.

    The cache is a list of mappings with task_name, config_idx, score, and
    optionally source, plus either precomputed vectors (E_L, E_v_list,
    E_a_list) or raw inputs (L_text, A_texts, V_frames).
    """
    samples = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(samples, list):
        raise TypeError("Embedding cache must contain a list of sample mappings")
    valid = []
    for i, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise TypeError(f"Sample {i} is not a mapping")
        missing = BASE_FIELDS.difference(sample)
        if missing:
            raise ValueError(f"Sample {i} is missing fields: {sorted(missing)}")
        if not VECTOR_FIELDS.issubset(sample):
            if not TEXT_FIELDS.issubset(sample) or not sample.get("V_frames"):
                raise ValueError(
                    f"Sample {i} needs either {sorted(VECTOR_FIELDS)}, or "
                    f"{sorted(TEXT_FIELDS)} with non-empty V_frames")
        valid.append(sample)
    if not valid:
        raise ValueError("Embedding cache contains no samples")
    return valid


def graphs_from_samples(
    samples: list[dict[str, Any]],
    edge_types=EDGE_TYPES,
    add_self_loops: bool = False,
    text_encoder: "TextEncoder | None" = None,
    image_encoder: "ImageEncoder | None" = None,
) -> list[Data]:
    graphs = []
    for sample in samples:
        language, visual, actions = _node_vectors(sample, text_encoder, image_encoder)
        graph = build_cross_modal_graph(
            language, visual, actions,
            score=float(sample["score"]), edge_types=edge_types,
            add_self_loops=add_self_loops,
        )
        graph.task_name = str(sample["task_name"])
        graph.config_idx = int(sample["config_idx"])
        graph.source = str(sample.get("source", "unknown"))
        graphs.append(graph)
    return graphs


def _node_vectors(sample, text_encoder, image_encoder):
    """Resolve one sample to (language, visual, actions) vectors, encoding raw
    text and frames on the fly when the sample does not carry E_* vectors."""
    if "E_L" in sample:
        return sample["E_L"], sample["E_v_list"], sample["E_a_list"]
    if text_encoder is None:
        raise ValueError(
            "Sample contains raw inputs (L_text/A_texts/V_frames); pass "
            "--encoder to encode the text during graph construction")
    if image_encoder is None:
        raise ValueError(
            "Sample carries V_frames; pass --image-encoder to encode them "
            "during graph construction")
    vectors = text_encoder.encode([sample["L_text"], *sample["A_texts"]])
    language = vectors[0]
    actions = list(vectors[1:])
    images = [item if isinstance(item, np.ndarray) else Path(item)
              for item in sample["V_frames"]]
    visual = [np.asarray(vector, dtype=np.float32).reshape(-1)
              for vector in image_encoder.encode(images)]
    if len(visual) != len(sample["V_frames"]):
        raise ValueError(
            f"Image encoder returned {len(visual)} vectors for "
            f"{len(sample['V_frames'])} frames")
    return language, visual, actions


class TextEncoder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray:
        """Return one row per text, all rows with the same dimension."""


class ApiTextEncoder:
    """Embed texts through an OpenAI-compatible embeddings endpoint."""

    def __init__(self, model: str) -> None:
        api_key = os.environ.get("GRAPH_EVO_API_KEY")
        base_url = os.environ.get("GRAPH_EVO_BASE_URL")
        if not api_key or not base_url:
            raise RuntimeError("Set GRAPH_EVO_API_KEY and GRAPH_EVO_BASE_URL for the API encoder")
        from openai import OpenAI
        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self._model = model

    def encode(self, texts: list[str]) -> np.ndarray:
        response = self._client.embeddings.create(
            model=self._model, input=[text if text.strip() else " " for text in texts])
        vectors = [np.asarray(item.embedding, dtype=np.float32) for item in response.data]
        return np.stack(vectors)


class ImageEncoder(Protocol):
    def encode(self, images: list) -> np.ndarray:
        """Return one row per image; items are file Paths or HWC uint8 arrays."""


def import_image_encoder(spec: str) -> ImageEncoder:
    """Import a pluggable image encoder from 'module:attribute'.

    The attribute may be a class (instantiated without arguments) or a factory.
    The resulting object must provide encode(list[Path]) -> np.ndarray.
    """
    module_name, _, attr = spec.partition(":")
    if not module_name or not attr:
        raise ValueError("--image-encoder must be given as 'module:attribute'")
    target = getattr(importlib.import_module(module_name), attr)
    encoder = target() if isinstance(target, type) else target
    if not callable(getattr(encoder, "encode", None)):
        raise TypeError(f"Image encoder {spec!r} must provide an encode() method")
    return encoder


def build_text_encoder(name: str, model: str | None = None) -> TextEncoder:
    """Factory for the train/predict --encoder option."""
    if name == "api":
        model = model or os.environ.get("GRAPH_EVO_EMBED_MODEL")
        if not model:
            raise ValueError("Set --model or GRAPH_EVO_EMBED_MODEL for the API encoder")
        return ApiTextEncoder(model)
    raise ValueError(f"Unknown encoder: {name}")


def resolve_siglip2_paths(weights: str | None, tokenizer: str | None) -> tuple[str, str]:
    """Resolve SigLIP2 checkpoint/tokenizer paths from CLI args, environment,
    or the documented defaults."""
    weights = (weights or os.environ.get("SIGLIP2_WEIGHTS")
               or "siglip2_b16_naflex.npz")
    tokenizer = (tokenizer or os.environ.get("SIGLIP2_TOKENIZER")
                 or "siglip_tokenizer.json")
    for label, path in (("weights", weights), ("tokenizer", tokenizer)):
        if not Path(path).is_file():
            raise FileNotFoundError(
                f"SigLIP2 {label} not found: {path}. Download the official "
                "big_vision checkpoint and tokenizer (see docs) and pass "
                f"--siglip2-{label} or set SIGLIP2_{label.upper()}.")
    return weights, tokenizer


def build_encoders(args) -> tuple["TextEncoder | None", "ImageEncoder | None"]:
    """Build the text/image encoders for train/predict from CLI args.

    --encoder api uses an OpenAI-compatible endpoint; --encoder siglip2 and
    --image-encoder siglip2 share one locally loaded Siglip2 core. Any other
    --image-encoder value is imported as 'module:attribute'.
    """
    text_encoder = image_encoder = None
    core = None
    if getattr(args, "encoder", None) == "siglip2" or getattr(args, "image_encoder", None) == "siglip2":
        from .siglip2 import Siglip2, Siglip2ImageEncoder, Siglip2TextEncoder
        weights, tokenizer = resolve_siglip2_paths(
            getattr(args, "siglip2_weights", None), getattr(args, "siglip2_tokenizer", None))
        core = Siglip2(weights, tokenizer, device=getattr(args, "device", None))
        if args.encoder == "siglip2":
            text_encoder = Siglip2TextEncoder(core)
        if args.image_encoder == "siglip2":
            image_encoder = Siglip2ImageEncoder(core)
    if getattr(args, "encoder", None) and text_encoder is None:
        text_encoder = build_text_encoder(args.encoder, model=args.model)
    if getattr(args, "image_encoder", None) and image_encoder is None:
        image_encoder = import_image_encoder(args.image_encoder)
    return text_encoder, image_encoder


def add_encoder_arguments(parser) -> None:
    """Attach the encoding options used when caches store raw text."""
    parser.add_argument("--encoder", choices=("api", "siglip2"), default=None,
                        help="Encode raw-text samples during graph construction: "
                             "an OpenAI-compatible embeddings endpoint, or the local "
                             "SigLIP2 text tower (paper section 4.2)")
    parser.add_argument("--model", default=None,
                        help="Embedding model ID for --encoder api "
                             "(defaults to GRAPH_EVO_EMBED_MODEL)")
    parser.add_argument("--siglip2-weights", default=None,
                        help="SigLIP2 B/16 NaFlex checkpoint .npz "
                             "(defaults to SIGLIP2_WEIGHTS or ./siglip2_b16_naflex.npz)")
    parser.add_argument("--siglip2-tokenizer", default=None,
                        help="SigLIP2 Gemma tokenizer JSON "
                             "(defaults to SIGLIP2_TOKENIZER or ./siglip_tokenizer.json)")
    parser.add_argument("--image-encoder", default=None,
                        help="Visual-node encoder for samples carrying V_frames: "
                             "'siglip2' for the local SigLIP2 image tower, or a "
                             "pluggable 'module:attribute' providing encode(list)")


def find_config_indices(config_dir: Path) -> list[int]:
    """Indices whose configuration files are complete.

    strategies and macro_actions are always required; visual_enhancements is
    optional and only tunes the frame enhancements when present.
    """
    config_dir = Path(config_dir)
    indices = []
    for path in sorted(config_dir.glob("strategies_*.txt")):
        match = re.fullmatch(r"strategies_(\d+)\.txt", path.name)
        if not match:
            continue
        idx = int(match.group(1))
        if not (config_dir / f"macro_actions_{idx}.txt").is_file():
            raise FileNotFoundError(
                f"Configuration {idx} in {config_dir} is incomplete; missing macro_actions.")
        indices.append(idx)
    if not indices:
        raise FileNotFoundError(f"No complete configurations found in {config_dir}")
    return indices


def read_strategy_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig").strip()


def parse_enhancement_op(line: str) -> tuple[str, dict] | None:
    """'- Sharpen(intensity=0.5)' -> ('Sharpen', {'intensity': 0.5}), else None."""
    match = re.fullmatch(r"-\s*([A-Za-z][A-Za-z0-9]*)\((.*)\)", line.strip())
    if not match:
        return None
    parameters = {}
    for item in match.group(2).split(","):
        if not item.strip():
            continue
        key, _, value = item.partition("=")
        value = value.strip()
        parameters[key.strip()] = int(value) if re.fullmatch(r"-?\d+", value) else float(value)
    return match.group(1), parameters


def parse_visual_blocks(path: Path) -> list[dict[str, Any]]:
    """Parse visual_enhancements_{idx}.txt into [{view, text, ops}] blocks."""
    blocks: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        header = re.fullmatch(r"\[(.+)\]", line)
        if header:
            current = {"view": header.group(1).strip(), "ops": [], "op_texts": []}
            blocks.append(current)
        elif current is not None:
            operation = parse_enhancement_op(line)
            if operation is not None:
                current["ops"].append(operation)
            current["op_texts"].append(line.lstrip("- ").strip())
    result = []
    for block in blocks:
        ops_text = block["op_texts"]
        if not ops_text or ops_text == ["(no enhancement)"]:
            text = f"{block['view']}: no enhancement"
        else:
            text = f"{block['view']}: " + "; ".join(ops_text)
        result.append({"view": block["view"], "text": text, "ops": block["ops"]})
    return result


def parse_macro_blocks(path: Path) -> list[dict[str, str]]:
    """Parse macro_actions_{idx}.txt into [{name, description, code}] blocks."""
    text = path.read_text(encoding="utf-8-sig")
    matches = list(re.finditer(r"^\[(\d+)\]\s*(.+)$", text, flags=re.M))
    blocks = []
    for i, match in enumerate(matches):
        body = text[match.end():matches[i + 1].start() if i + 1 < len(matches) else len(text)]
        description = ""
        desc_match = re.search(r"^Description:\s*(.*)$", body, flags=re.M)
        if desc_match:
            description = desc_match.group(1).strip()
        code = ""
        code_match = re.search(r"^Code:\s*\n(.*)$", body, flags=re.M | re.S)
        if code_match:
            code = code_match.group(1).strip()
        blocks.append({"name": match.group(2).strip(), "description": description, "code": code})
    return blocks


def macro_step_names(code: str) -> list[str]:
    """Ordered executable steps of a macro; Task.Delay counts as wait."""
    steps = []
    for match in re.finditer(r"await\s+(Action_[A-Za-z0-9_]+|Task\.Delay)\s*\(", code):
        steps.append("wait" if match.group(1) == "Task.Delay" else match.group(1))
    return steps


def macro_text(block: dict[str, str]) -> str:
    """Text encoded for a macro: its description only.
    """
    return block["description"]


# ---- visual enhancement ops ----

_RESEARCH_SUFFIX_SLUGS = {
    "last": "previous_screen",
    "front": "current_screen_front",
    "left": "left_view",
    "right": "right_view",
}


def _slug(text: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", text.lower())).strip("_")


def _center_crop(img, params):
    scale = float(params["scale"])
    w, h = img.size
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    x = max(0, (w - new_w) // 2)
    y = max(0, (h - new_h) // 2)
    new_w = min(new_w, w - x)
    new_h = min(new_h, h - y)
    return img.crop((x, y, x + new_w, y + new_h))


def _crop(img, params):
    w, h = img.size
    x = min(max(int(float(params["x"]) * w), 0), w - 1)
    y = min(max(int(float(params["y"]) * h), 0), h - 1)
    crop_w = min(max(1, int(float(params["width"]) * w)), w - x)
    crop_h = min(max(1, int(float(params["height"]) * h)), h - y)
    return img.crop((x, y, x + crop_w, y + crop_h))


def _brightness(arr, params):
    arr[..., :3] = np.clip(arr[..., :3] * float(params["factor"]), 0, 255)
    return arr


def _contrast(arr, params):
    factor = float(params["factor"])
    offset = 0.5 * (1.0 - factor) * 255.0
    arr[..., :3] = np.clip(arr[..., :3] * factor + offset, 0, 255)
    return arr


def _saturation(arr, params):
    factor = float(params["factor"])
    red, green, blue = (arr[..., i].astype(np.float32) for i in range(3))
    luminance = red * 0.3086 + green * 0.6094 + blue * 0.0820
    inverse = 1.0 - factor
    for channel, original in enumerate((red, green, blue)):
        arr[..., channel] = np.clip(luminance * inverse + original * factor, 0, 255)
    return arr


def _gamma(arr, params):
    gamma = float(params["gamma"])
    arr[..., :3] = np.clip(np.power(arr[..., :3] / 255.0, 1.0 / gamma) * 255.0, 0, 255)
    return arr


def _median_blur(arr, params):
    kernel = int(params["kernel_size"])
    if kernel < 1 or kernel % 2 == 0:
        raise ValueError(f"MedianBlur kernel_size must be a positive odd int, got {kernel}")
    radius = kernel // 2
    rgb = arr[..., :3].astype(np.uint8)
    padded = np.pad(rgb, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kernel, kernel), axis=(0, 1))
    windows = np.moveaxis(windows, 2, -1)
    arr[..., :3] = np.median(windows.reshape(*windows.shape[:2], -1, 3), axis=2)
    return arr


def _sharpen(arr, params):
    intensity = float(params["intensity"])
    center = 1.0 + 4.0 * intensity
    rgb = arr[..., :3].astype(np.float32)
    padded = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
    sharpened = (center * padded[1:-1, 1:-1]
                 - intensity * padded[:-2, 1:-1]
                 - intensity * padded[2:, 1:-1]
                 - intensity * padded[1:-1, :-2]
                 - intensity * padded[1:-1, 2:])
    arr[..., :3] = np.clip(sharpened, 0, 255)
    if arr.shape[-1] == 4:
        arr[..., 3] = 255
    return arr


def _apply_op(img, operation, params):
    name = operation.lower()
    if name == "centercrop":
        return _center_crop(img, params)
    if name == "crop":
        return _crop(img, params)
    had_alpha = img.mode == "RGBA"
    if not had_alpha:
        img = img.convert("RGBA")
    arr = np.array(img, dtype=np.float32)
    if name == "brightness":
        arr = _brightness(arr, params)
    elif name == "contrast":
        arr = _contrast(arr, params)
    elif name == "saturation":
        arr = _saturation(arr, params)
    elif name == "gammacorrection":
        arr = _gamma(arr, params)
    elif name == "medianblur":
        arr = _median_blur(arr, params)
    elif name == "sharpen":
        arr = _sharpen(arr, params)
    else:
        raise ValueError(f"Unsupported enhancement operation: {operation}")
    out = Image.fromarray(arr.astype(np.uint8), "RGBA")
    return out if had_alpha else out.convert("RGB")


def apply_enhancements(image_path, ops) -> np.ndarray:
    """Apply a view's parsed ops to its frame; return an HWC uint8 RGB array."""
    img = Image.open(image_path)
    for operation, params in ops:
        img = _apply_op(img, operation, params)
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def match_frames_to_views(frames_dir, config_idx: int, views: list[str]) -> list[Path]:
    """Align per-view frames to visual-config views by normalized filename.

    A frame matches a view when its filename stem equals the normalized view
    name; the research suffixes last/front/left/right are also accepted.
    """
    by_slug = {}
    for path in find_frames(frames_dir, config_idx):
        slug = _RESEARCH_SUFFIX_SLUGS.get(path.stem.lower(), _slug(path.stem))
        if slug in by_slug:
            raise ValueError(f"Duplicate frame slug {slug!r} in {path.parent}")
        by_slug[slug] = path
    matched, used = [], set()
    for view in views:
        slug = _slug(view)
        if slug not in by_slug:
            raise FileNotFoundError(
                f"No frame for view {view!r} of configuration {config_idx} under "
                f"{Path(frames_dir) / str(config_idx)}; frame filenames must match "
                "the view name (or the research suffixes last/front/left/right)")
        matched.append(by_slug[slug])
        used.add(slug)
    extra = sorted(set(by_slug) - used)
    if extra:
        raise ValueError(
            f"Frames without a matching view in configuration {config_idx}: {extra}")
    return matched


def find_frames(frames_dir: str | Path, config_idx: int) -> list[Path]:
    """Per-view frame images of one configuration; the filename stem labels the view."""
    folder = Path(frames_dir) / str(config_idx)
    frames = sorted(path for path in folder.glob("*")
                    if path.suffix.lower() in FRAME_SUFFIXES) if folder.is_dir() else []
    if not frames:
        raise FileNotFoundError(
            f"No frames for configuration {config_idx} under {folder}; "
            f"expected per-view images with one of {FRAME_SUFFIXES}")
    return frames


def sample_from_config(
    task_name: str,
    config_dir: str | Path,
    config_idx: int,
    source: str = "unknown",
    history_dir: str | Path | None = None,
    frames_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build one raw-text sample from an evolved configuration directory.

    The sample stores text (L_text, A_texts) instead of vectors;
    graphs_from_samples encodes it during graph construction. frames_dir is
    required: its per-view frame images supply the visual modality. When
    visual_enhancements_{idx}.txt is present, its parsed ops are applied to
    the matched frames and the enhanced arrays are stored in V_frames; 
    when it is absent, frames are stored unenhanced. With history_dir, 
    agent_history_{idx}.json supplies the score label.
    """
    config_dir = Path(config_dir)
    if frames_dir is None:
        raise ValueError("frames_dir is required: visual nodes come from frame images")
    strategies = read_strategy_text(config_dir / f"strategies_{config_idx}.txt")
    macro_blocks = parse_macro_blocks(config_dir / f"macro_actions_{config_idx}.txt")
    visual_path = config_dir / f"visual_enhancements_{config_idx}.txt"
    sample: dict[str, Any] = {
        "task_name": task_name,
        "config_idx": config_idx,
        "source": source,
        "L_text": strategies,
        "A_texts": [block["description"] for block in macro_blocks if block["description"]],
        "score": 0.0,
    }
    if visual_path.is_file():
        visual_blocks = parse_visual_blocks(visual_path)
        frame_paths = match_frames_to_views(frames_dir, config_idx,
                                            [block["view"] for block in visual_blocks])
        sample["V_frames"] = [apply_enhancements(path, block["ops"])
                              for path, block in zip(frame_paths, visual_blocks)]
    else:
        sample["V_frames"] = [apply_enhancements(path, [])
                              for path in find_frames(frames_dir, config_idx)]
    if history_dir is not None:
        history_path = Path(history_dir) / f"agent_history_{config_idx}.json"
        if not history_path.is_file():
            raise FileNotFoundError(
                f"No rollout history for configuration {config_idx}: {history_path}")
        macros = {block["name"]: macro_step_names(block["code"]) for block in macro_blocks}
        sample["score"] = float(score_history_file(history_path, macro_actions=macros)["score"])
    return sample


def samples_from_config_dir(
    task_name: str,
    config_dir: str | Path,
    source: str = "unknown",
    history_dir: str | Path | None = None,
    frames_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """One raw-text sample per complete configuration index in config_dir."""
    return [
        sample_from_config(task_name, config_dir, idx, source=source,
                           history_dir=history_dir, frames_dir=frames_dir)
        for idx in find_config_indices(config_dir)
    ]


NON_MOVE_ACTIONS = {"rotateleft", "rotateright", "pressa", "idle", "wait"}


def is_move_action(action, macro_actions=None, _visiting=None) -> bool:
    """A macro moves if at least one of its constituent steps moves."""
    if isinstance(action, dict):
        action = action.get("type", "")
    normalized = str(action or "").strip().lower()
    if normalized.startswith("action_"):
        normalized = normalized[7:]
    if not normalized:
        return False
    macros = {str(name).lower().removeprefix("action_"): steps
              for name, steps in (macro_actions or {}).items()}
    if normalized in macros:
        visiting = set() if _visiting is None else _visiting
        if normalized in visiting:
            raise ValueError(f"Recursive macro: {normalized}")
        visiting.add(normalized)
        try:
            return any(is_move_action(step, macros, visiting) for step in macros[normalized])
        finally:
            visiting.remove(normalized)
    return normalized not in NON_MOVE_ACTIONS


def _step_has_movement(step: dict, macro_actions=None) -> bool:
    """Movement classification of one history step (matches the runtime)."""
    actions = step.get("actions", [])
    if isinstance(actions, (str, dict)):
        actions = [actions]
    has_movement = step.get("HasMovement")
    if has_movement is None:
        return any(is_move_action(action, macro_actions) for action in actions)
    if not isinstance(has_movement, bool):
        raise ValueError("HasMovement must be a boolean")
    return has_movement


def score_history(history: list[dict], macro_actions=None) -> dict[str, float | int]:
    """Compute the project rollout score, success, recovery rate and invalid-move rate.

    Rates are fractions in [0, 1]. An invalid move is a movement step whose
    invalid-move counter increases. A recovery requires the next step to be a
    movement step that does not increase the counter (i.e. it actually
    produces displacement or a map change).
    """
    if not history:
        raise ValueError("History is empty")
    success = int(any(step.get("TaskSuccess", 0) == 1 for step in history))
    movement_steps = invalid_moves = recoveries = 0
    for i, step in enumerate(history):
        if not _step_has_movement(step, macro_actions):
            continue
        movement_steps += 1
        previous_invalid = history[i - 1].get("invalidActionCount", 0) if i else 0
        current_invalid = step.get("invalidActionCount", 0)
        if current_invalid > previous_invalid:
            invalid_moves += 1
            if i + 1 < len(history):
                next_movement = _step_has_movement(history[i + 1], macro_actions)
                next_invalid = history[i + 1].get("invalidActionCount", 0)
                recoveries += int(next_movement and next_invalid <= current_invalid)
    invalid_rate = invalid_moves / movement_steps if movement_steps else 0.0
    recovery_rate = recoveries / invalid_moves if invalid_moves else 0.0
    score = 0.5 * success + 0.5 * (0.5 * recovery_rate + 0.5 * (1.0 - invalid_rate))
    return {
        "score": float(score),
        "success": success,
        "recovery_rate": float(recovery_rate),
        "invalid_move_rate": float(invalid_rate),
    }


def score_history_file(path: str | Path, macro_actions=None) -> dict[str, float | int]:
    with Path(path).open("r", encoding="utf-8-sig") as f:
        history = json.load(f)
    return score_history(history, macro_actions=macro_actions)
