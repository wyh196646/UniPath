from __future__ import annotations

import logging
import json
import os
from pathlib import Path
import shutil
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler


log = logging.getLogger(__name__)


def _legacy_scene_object_keys(config: dict) -> list[str]:
    legacy_keys: list[str] = []
    for key in config:
        lower = str(key).lower()
        if "scene" in lower or "object" in lower:
            legacy_keys.append(str(key))
    for token in config.get("visual_special_tokens", []) or []:
        lower = str(token).lower()
        if lower in {"scene", "object"}:
            legacy_keys.append(f"visual_special_tokens:{token}")
    return sorted(set(legacy_keys))


def validate_unipath_model_config(config: dict, source: str | Path) -> None:
    """
    Reject legacy UniEmo/old-UniPath configs that still contain scene/object
    expert-query branches.
    """
    legacy_keys = _legacy_scene_object_keys(config)
    if legacy_keys:
        raise RuntimeError(
            f"{source} is a legacy scene/object checkpoint config "
            f"({', '.join(legacy_keys)}). The current UniPath model only uses "
            "LoRA-based PathGen-CLIP / diffusion checkpoints. "
            "Please rerun Stage-1 training to create a fresh checkpoint with model.pt."
        )

    tokens = set(config.get("visual_special_tokens", []) or [])
    if tokens:
        raise RuntimeError(
            f"{source} has unsupported visual_special_tokens={sorted(tokens)}. "
            "The current UniPath flow uses LoRA adapters and does not inject visual special tokens."
        )

    if bool(config.get("category_classifier", False)):
        raise RuntimeError(
            f"{source} is a legacy category-classifier checkpoint. "
            "The current UniPath flow removed category tokens and cancer-category CE loss. "
            "Please retrain Stage-1 with the current code."
        )


def load_unipath_model_config(
    checkpoint_dir: str | Path,
    *,
    require_model: bool = True,
    require_unet: bool = False,
    allow_missing: bool = False,
) -> dict:
    """
    Load and validate a current-format UniPath checkpoint config.

    Intermediate training checkpoints may not have model_config.json, so callers
    can pass allow_missing=True when they only need to resume optimizer state.
    """
    checkpoint_dir = Path(checkpoint_dir)
    cfg_path = checkpoint_dir / "model_config.json"
    if not cfg_path.is_file():
        legacy_path = checkpoint_dir / "understanding_model.pt"
        if legacy_path.is_file():
            raise RuntimeError(
                f"{checkpoint_dir} contains legacy understanding_model.pt and no current "
                "model_config.json. It cannot be used by the current UniPath flow; "
                "please train a fresh Stage-1 checkpoint that saves model.pt."
            )
        if allow_missing:
            return {}
        raise FileNotFoundError(
            f"Missing model_config.json in {checkpoint_dir}. "
            "Expected a current UniPath final checkpoint."
        )

    with open(cfg_path, encoding="utf-8") as f:
        config = json.load(f)
    validate_unipath_model_config(config, cfg_path)

    lora_only_checkpoint = (
        config.get("architecture") == "stable_diffusion_unet_lora"
        and (checkpoint_dir / "pytorch_lora_weights.safetensors").is_file()
    )
    if require_model and not lora_only_checkpoint and not (checkpoint_dir / "model.pt").is_file():
        legacy_path = checkpoint_dir / "understanding_model.pt"
        if legacy_path.is_file():
            raise RuntimeError(
                f"{checkpoint_dir} contains legacy understanding_model.pt instead of model.pt. "
                "It was trained with the old scene/object objective and cannot be reused. "
                "Please train a new Stage-1 checkpoint."
            )
        raise FileNotFoundError(f"Missing model.pt in {checkpoint_dir}.")

    if require_unet and not (
        (checkpoint_dir / "unet").is_dir()
        or (checkpoint_dir / "pytorch_lora_weights.safetensors").is_file()
    ):
        raise FileNotFoundError(
            f"Missing diffusion weights in {checkpoint_dir}. Expected unet/ or pytorch_lora_weights.safetensors."
        )

    return config


def bytes_to_gib(num_bytes: int) -> float:
    return num_bytes / (1024 ** 3)


def ensure_min_free_space(path: str | Path, min_free_bytes: int) -> None:
    if min_free_bytes <= 0:
        return
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(target)
    if usage.free < min_free_bytes:
        raise RuntimeError(
            f"Not enough free space under {target}: "
            f"{bytes_to_gib(usage.free):.2f} GiB available, "
            f"{bytes_to_gib(min_free_bytes):.2f} GiB required. "
            "Use an output_dir on a filesystem with more space, e.g. under /data."
        )


def _checkpoint_step(path: Path) -> int:
    name = path.name
    if not name.startswith("checkpoint-"):
        return -1
    try:
        return int(name.split("-", 1)[1])
    except ValueError:
        return -1


def _prune_checkpoints(output_dir: str | Path, save_total_limit: Optional[int]) -> None:
    if save_total_limit is None or save_total_limit <= 0:
        return
    output_path = Path(output_dir)
    checkpoints = [
        path
        for path in output_path.glob("checkpoint-*")
        if path.is_dir() and _checkpoint_step(path) >= 0
    ]
    checkpoints.sort(key=_checkpoint_step)
    for old_ckpt in checkpoints[:-save_total_limit]:
        shutil.rmtree(old_ckpt, ignore_errors=True)


def _prepare_checkpoint_dir(output_dir: str | Path, step: int) -> tuple[Path, Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_path / f"checkpoint-{step}"
    tmp_dir = output_path / f".checkpoint-{step}.tmp-{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    return ckpt_dir, tmp_dir


def _commit_checkpoint_dir(tmp_dir: Path, ckpt_dir: Path) -> None:
    backup_dir: Optional[Path] = None
    if ckpt_dir.exists():
        backup_dir = ckpt_dir.with_name(f".{ckpt_dir.name}.old-{os.getpid()}")
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        ckpt_dir.rename(backup_dir)
    try:
        tmp_dir.rename(ckpt_dir)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not ckpt_dir.exists():
            backup_dir.rename(ckpt_dir)
        raise
    if backup_dir is not None:
        shutil.rmtree(backup_dir, ignore_errors=True)


def get_dtype(precision: str) -> torch.dtype:
    return {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision, torch.float32)


def get_amp_settings(precision: str, device: torch.device) -> tuple[bool, torch.dtype]:
    use_amp = precision in ("fp16", "bf16") and device.type in ("cuda", "cpu")
    amp_dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return use_amp, amp_dtype


def setup_distributed() -> tuple[bool, int, int, int]:
    """Initialise single-node DDP from torchrun environment variables."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1

    if distributed:
        if not torch.cuda.is_available():
            raise RuntimeError("DDP requires CUDA devices when WORLD_SIZE > 1.")
        backend = os.environ.get("UNIPATH_DISTRIBUTED_BACKEND", "nccl").lower()
        if backend == "nccl" and "NCCL_NVLS_ENABLE" not in os.environ:
            # Some H20/NCCL 2.21 setups fail in transport/nvls.cc during
            # the first collective. Keep this overridable for tuned clusters.
            os.environ["NCCL_NVLS_ENABLE"] = "0"
            if rank == 0:
                log.info("Defaulting NCCL_NVLS_ENABLE=0 for UniPath DDP.")
        device_count = torch.cuda.device_count()
        if local_rank >= device_count:
            raise RuntimeError(
                f"LOCAL_RANK={local_rank} but only {device_count} CUDA device(s) are visible. "
                "Reduce --nproc_per_node or set CUDA_VISIBLE_DEVICES correctly."
            )
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=backend, init_method="env://")

    return distributed, rank, local_rank, world_size


def cleanup_distributed(distributed: bool) -> None:
    if distributed and dist.is_initialized():
        try:
            dist.destroy_process_group()
        except Exception as exc:
            log.warning("Ignoring distributed cleanup failure after an earlier distributed error: %s", exc)


def barrier_if_distributed(distributed: bool, local_rank: int) -> None:
    if distributed and dist.is_available() and dist.is_initialized():
        backend = dist.get_backend()
        if backend == "nccl" and os.environ.get("UNIPATH_ENABLE_NCCL_BARRIER", "0") != "1":
            return
        if backend == "nccl" and torch.cuda.is_available():
            dist.barrier(device_ids=[torch.cuda.current_device()])
        else:
            dist.barrier()


def reduce_mean(value: torch.Tensor, world_size: int) -> torch.Tensor:
    """Average scalar tensors across ranks for consistent logging."""
    if world_size <= 1:
        return value
    value = value.detach().clone()
    dist.all_reduce(value, op=dist.ReduceOp.SUM)
    value /= world_size
    return value


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


def build_training_loader(args, dataset, distributed: bool, rank: int, world_size: int):
    loader_kwargs = dict(
        dataset=dataset,
        batch_size=args.batch_size,
        shuffle=(not distributed),
        sampler=DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
        if distributed else None,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(args.num_workers > 0),
        drop_last=True,
        timeout=max(0, int(args.dataloader_timeout)),
    )
    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = max(1, int(args.prefetch_factor))
    return DataLoader(**loader_kwargs)


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint helpers
# ─────────────────────────────────────────────────────────────────────────────

def save_stage1_checkpoint(
    output_dir: str,
    step: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    extra_meta: Optional[dict] = None,
    model_config: Optional[dict] = None,
    save_total_limit: Optional[int] = None,
    min_free_bytes: int = 0,
):
    """
    Save a stage-1 checkpoint.

    The UniPathModel owns the ViT and text encoder, so a single model.pt
    captures the full model state. No separate CLIP component directories
    are needed.
    """
    ensure_min_free_space(output_dir, min_free_bytes)
    ckpt_dir, tmp_dir = _prepare_checkpoint_dir(output_dir, step)
    try:
        torch.save(model.state_dict(), tmp_dir / "model.pt")
        torch.save({
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler else None,
            "step": step,
            **(extra_meta or {}),
        }, tmp_dir / "optim_state.pt")
        with open(tmp_dir / "trainer_state.json", "w", encoding="utf-8") as f:
            json.dump({"step": step, **(extra_meta or {})}, f, indent=2)
        if model_config is not None:
            with open(tmp_dir / "model_config.json", "w", encoding="utf-8") as f:
                json.dump(model_config, f, indent=2)
        _commit_checkpoint_dir(tmp_dir, ckpt_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    _prune_checkpoints(output_dir, save_total_limit)
    log.info("Checkpoint saved -> %s", ckpt_dir)


def save_stage2_checkpoint(
    output_dir: str,
    step: int,
    model: nn.Module,
    unet: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    save_total_limit: Optional[int] = None,
    min_free_bytes: int = 0,
):
    """
    Save a stage-2 checkpoint (UniPathModel + fine-tuned UNet).

    model.pt contains the full UniPathModel state (frozen CLIP weights,
    interactive adapter, and condition projection heads). The UNet cross-attention
    parameters are saved via HuggingFace save_pretrained.
    """
    ensure_min_free_space(output_dir, min_free_bytes)
    ckpt_dir, tmp_dir = _prepare_checkpoint_dir(output_dir, step)
    try:
        torch.save(model.state_dict(), tmp_dir / "model.pt")
        unet.save_pretrained(tmp_dir / "unet")
        torch.save({
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler else None,
            "step": step,
        }, tmp_dir / "optim_state.pt")
        with open(tmp_dir / "trainer_state.json", "w", encoding="utf-8") as f:
            json.dump({"step": step}, f, indent=2)
        _commit_checkpoint_dir(tmp_dir, ckpt_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    _prune_checkpoints(output_dir, save_total_limit)
    log.info("Checkpoint saved -> %s", ckpt_dir)
