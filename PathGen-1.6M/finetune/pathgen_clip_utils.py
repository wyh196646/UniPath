from __future__ import annotations

import hashlib
import logging
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Optional, TypeVar

import torch
from transformers import AutoTokenizer, CLIPModel, CLIPTextModel, CLIPVisionModel, PreTrainedTokenizerBase


DEFAULT_PATHGEN_CLIP_MODEL = "jamessyx/pathgenclip-vit-large-patch14-hf"
DEFAULT_CLIP_TOKENIZER = "jamessyx/pathgenclip-vit-large-patch14-hf"
log = logging.getLogger(__name__)

T = TypeVar("T")


@contextmanager
def _hf_load_lock(model_name_or_path: str):
    """Serialize HF cache access across torchrun ranks when filelock is available."""
    if os.environ.get("UNIPATH_HF_FILE_LOCK", "1") == "0":
        yield
        return

    try:
        from filelock import FileLock
    except Exception:
        yield
        return

    key = hashlib.sha1(str(model_name_or_path).encode("utf-8")).hexdigest()[:16]
    lock_path = os.path.join(tempfile.gettempdir(), f"unipath_hf_{key}.lock")
    with FileLock(lock_path, timeout=1800):
        yield


def _from_pretrained_locked(loader: Callable[..., T], model_name_or_path: str, **kwargs) -> T:
    with _hf_load_lock(model_name_or_path):
        return loader(model_name_or_path, **kwargs)


def load_pathgen_tokenizer(
    model_name_or_path: str = DEFAULT_PATHGEN_CLIP_MODEL,
    fallback_name_or_path: str = DEFAULT_CLIP_TOKENIZER,
) -> PreTrainedTokenizerBase:
    """
    Load the CLIP tokenizer for PathGenCLIP.

    The official PathGenCLIP HF repo stores tokenizer.json but does not provide
    merges.txt, so the slow CLIPTokenizer crashes with merges_file=None. Let
    AutoTokenizer pick the fast tokenizer first, then fall back to the original
    OpenAI CLIP tokenizer because ViT-L/14 CLIP uses the same text vocabulary.
    """
    try:
        return _from_pretrained_locked(AutoTokenizer.from_pretrained, model_name_or_path)
    except Exception as exc:
        if not fallback_name_or_path:
            raise
        log.warning(
            "Failed to load tokenizer from %s (%s: %s). Falling back to %s.",
            model_name_or_path,
            exc.__class__.__name__,
            exc,
            fallback_name_or_path,
        )
        return _from_pretrained_locked(AutoTokenizer.from_pretrained, fallback_name_or_path)


def load_pathgen_text_encoder(
    model_name_or_path: str = DEFAULT_PATHGEN_CLIP_MODEL,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> CLIPTextModel:
    model = _from_pretrained_locked(CLIPTextModel.from_pretrained, model_name_or_path)
    if device is not None:
        kwargs = {"device": device}
        if dtype is not None:
            kwargs["dtype"] = dtype
        model = model.to(**kwargs)
    return model


def load_pathgen_vision_encoder(
    model_name_or_path: str = DEFAULT_PATHGEN_CLIP_MODEL,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> CLIPVisionModel:
    model = _from_pretrained_locked(CLIPVisionModel.from_pretrained, model_name_or_path)
    if device is not None:
        kwargs = {"device": device}
        if dtype is not None:
            kwargs["dtype"] = dtype
        model = model.to(**kwargs)
    return model


def load_pathgen_clip_model(
    model_name_or_path: str = DEFAULT_PATHGEN_CLIP_MODEL,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> CLIPModel:
    model = _from_pretrained_locked(CLIPModel.from_pretrained, model_name_or_path)
    if device is not None:
        kwargs = {"device": device}
        if dtype is not None:
            kwargs["dtype"] = dtype
        model = model.to(**kwargs)
    return model


def resolve_finetuned_clip_paths(checkpoint_dir: str | Path | None, fallback_model: str) -> dict[str, str]:
    """Return checkpoint-local PathGen-CLIP component paths when available."""
    if checkpoint_dir is None:
        return {
            "vision": fallback_model,
            "text": fallback_model,
            "tokenizer": fallback_model,
        }

    base = Path(checkpoint_dir)
    vision = base / "clip_vision_encoder"
    text = base / "clip_text_encoder"
    tokenizer = base / "clip_tokenizer"
    return {
        "vision": str(vision) if vision.is_dir() else fallback_model,
        "text": str(text) if text.is_dir() else fallback_model,
        "tokenizer": str(tokenizer) if tokenizer.is_dir() else fallback_model,
    }
