#!/usr/bin/env python3
"""Stage-1 CLIP LoRA training with semantic matching only."""

from __future__ import annotations

import argparse
import atexit
import json
import logging
import math
import os
import shutil
import sys
import time
from pathlib import Path

import torch
from diffusers.optimization import get_cosine_schedule_with_warmup
from torch.nn.parallel import DistributedDataParallel as DDP
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from models.unipath_model import DEFAULT_CLIP_LORA_TARGETS, UniPathModel, semantic_matching_loss
from pathgen_clip_utils import DEFAULT_PATHGEN_CLIP_MODEL
from training_utils import (
    barrier_if_distributed,
    build_training_loader,
    cleanup_distributed,
    ensure_min_free_space,
    get_amp_settings,
    get_dtype,
    reduce_mean,
    save_stage1_checkpoint,
    setup_distributed,
    unwrap_model,
)
from unipath_data import PathologyUnderstandingDataset


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def _checkpoint_step(path: Path) -> int:
    if not path.name.startswith("checkpoint-"):
        return -1
    try:
        return int(path.name.split("-", 1)[1])
    except ValueError:
        return -1


def _is_complete_stage1_checkpoint(path: Path) -> bool:
    return path.is_dir() and (path / "model.pt").is_file() and (path / "optim_state.pt").is_file()


def resolve_resume_checkpoint(value, output_dir):
    if value is None or str(value).lower() in {"", "none", "false"}:
        return None
    if str(value).lower() == "latest":
        candidates = [
            p for p in Path(output_dir).glob("checkpoint-*")
            if _checkpoint_step(p) >= 0 and _is_complete_stage1_checkpoint(p)
        ]
        if not candidates:
            raise RuntimeError(f"No complete stage-1 checkpoints under {output_dir}")
        return max(candidates, key=_checkpoint_step)
    ckpt = Path(value)
    if not _is_complete_stage1_checkpoint(ckpt):
        raise RuntimeError(f"Incomplete checkpoint: {ckpt}. Expected model.pt and optim_state.pt.")
    return ckpt


def build_stage1_model_config(model: UniPathModel, clip_model_name: str, args) -> dict:
    return {
        "architecture": "clip_lora_semantic_matching",
        "clip_model": clip_model_name,
        "clip_image_size": model.image_size(),
        "vit_dim": model.vit_dim,
        "text_dim": model.text_dim,
        "projection_dim": model.projection_dim,
        "category_classifier": False,
        "clip_base_frozen": True,
        "clip_lora": {
            "rank": int(args.lora_rank),
            "alpha": int(args.lora_alpha),
            "dropout": float(args.lora_dropout),
            "target_modules": list(args.lora_target_modules),
        },
        "stage1_loss": "semantic_matching",
    }


def parse_args():
    p = argparse.ArgumentParser(description="UniPath Stage-1: CLIP LoRA semantic matching",
                                allow_abbrev=False)
    p.add_argument("--json_path", required=True)
    p.add_argument("--image_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--init_checkpoint_dir", default=None)
    p.add_argument("--clip_model", default=DEFAULT_PATHGEN_CLIP_MODEL)

    p.add_argument("--epochs", default=10, type=int)
    p.add_argument("--batch_size", default=64, type=int)
    p.add_argument("--learning_rate", default=1e-4, type=float)
    p.add_argument("--weight_decay", default=1e-2, type=float)
    p.add_argument("--warmup_ratio", default=0.05, type=float)
    p.add_argument("--max_grad_norm", default=1.0, type=float)
    p.add_argument("--num_workers", default=8, type=int)
    p.add_argument("--dataloader_timeout", default=600, type=int)
    p.add_argument("--prefetch_factor", default=2, type=int)
    p.add_argument("--gradient_accumulation_steps", default=1, type=int)
    p.add_argument("--save_every_steps", default=2000, type=int)
    p.add_argument("--save_total_limit", default=2, type=int)
    p.add_argument("--min_free_checkpoint_gb", default=20.0, type=float)
    p.add_argument("--resume_from_checkpoint", default=None)
    p.add_argument("--mixed_precision", default="bf16", choices=["no", "fp16", "bf16"])
    p.add_argument("--train_data_ratio", default=1.0, type=float)

    p.add_argument("--lora_rank", default=32, type=int)
    p.add_argument("--lora_alpha", default=64, type=int)
    p.add_argument("--lora_dropout", default=0.05, type=float)
    p.add_argument("--lora_target_modules", nargs="+", default=list(DEFAULT_CLIP_LORA_TARGETS))

    p.add_argument("--temperature", default=0.07, type=float)
    p.add_argument("--target_temperature", default=0.07, type=float)
    p.add_argument("--seed", default=42, type=int)

    # Deprecated no-op flags kept so old launch commands fail less noisily.
    p.add_argument("--dropout", default=0.0, type=float, help=argparse.SUPPRESS)
    p.add_argument("--lambda_match", default=1.0, type=float, help=argparse.SUPPRESS)
    p.add_argument("--lambda_anchor", default=0.0, type=float, help=argparse.SUPPRESS)
    p.add_argument("--lambda_base_match", default=0.0, type=float, help=argparse.SUPPRESS)
    p.add_argument("--train_clip", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--clip_train_vision_layers", default=0, type=int, help=argparse.SUPPRESS)
    p.add_argument("--clip_learning_rate", default=0.0, type=float, help=argparse.SUPPRESS)
    p.add_argument("--clip_projection_learning_rate", default=0.0, type=float, help=argparse.SUPPRESS)
    return p.parse_args()


def load_model_state_if_present(model: UniPathModel, checkpoint_dir: Path | None) -> None:
    if checkpoint_dir is None:
        return
    state_path = checkpoint_dir / "model.pt"
    if not state_path.is_file():
        return
    state = torch.load(state_path, map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        log.warning("Missing keys (first 10): %s", missing[:10])
    if unexpected:
        log.warning("Unexpected keys (first 10): %s", unexpected[:10])
    log.info("Loaded model weights from %s", state_path)


def main():
    args = parse_args()
    distributed, rank, local_rank, world_size = setup_distributed()
    if distributed:
        atexit.register(cleanup_distributed, True)

    is_main = rank == 0
    if not is_main:
        log.setLevel(logging.WARNING)

    torch.manual_seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + rank)

    if is_main:
        os.makedirs(args.output_dir, exist_ok=True)
    barrier_if_distributed(distributed, local_rank)

    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    min_free_bytes = int(max(0.0, args.min_free_checkpoint_gb) * (1024 ** 3))
    ensure_min_free_space(args.output_dir, min_free_bytes)

    resume_ckpt = resolve_resume_checkpoint(args.resume_from_checkpoint, args.output_dir)
    init_checkpoint_dir = Path(args.init_checkpoint_dir) if args.init_checkpoint_dir else None
    cfg_src = resume_ckpt if resume_ckpt is not None else init_checkpoint_dir

    init_cfg = {}
    if cfg_src is not None and (cfg_src / "model_config.json").is_file():
        with open(cfg_src / "model_config.json", encoding="utf-8") as f:
            init_cfg = json.load(f)

    clip_model_name = init_cfg.get("clip_model", args.clip_model)
    lora_cfg = init_cfg.get("clip_lora", {})
    args.lora_rank = int(lora_cfg.get("rank", args.lora_rank))
    args.lora_alpha = int(lora_cfg.get("alpha", args.lora_alpha))
    args.lora_dropout = float(lora_cfg.get("dropout", args.lora_dropout))
    args.lora_target_modules = list(lora_cfg.get("target_modules", args.lora_target_modules))

    model = UniPathModel(
        clip_model_name=clip_model_name,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target_modules=args.lora_target_modules,
    ).to(device)
    load_model_state_if_present(model, cfg_src)

    clip_image_size = model.image_size()
    dataset = PathologyUnderstandingDataset(
        json_path=args.json_path,
        image_dir=args.image_dir,
        category_map=None,
        augment=True,
        clip_image_size=clip_image_size,
        train_data_ratio=args.train_data_ratio,
        seed=args.seed,
    )
    dataset.transform = transforms.Compose([
        transforms.Resize(clip_image_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(clip_image_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.48145466, 0.4578275, 0.40821073],
                             [0.26862954, 0.26130258, 0.27577711]),
    ])
    if len(dataset) == 0:
        raise RuntimeError("No valid samples. Check --json_path and --image_dir.")

    loader = build_training_loader(args, dataset, distributed, rank, world_size)
    if len(loader) == 0:
        raise RuntimeError("DataLoader has 0 batches.")
    if is_main:
        log.info("Samples: %d/%d | batches/epoch/rank=%d | LoRA rank=%d alpha=%d",
                 len(dataset), getattr(dataset, "total_records", len(dataset)),
                 len(loader), args.lora_rank, args.lora_alpha)

    if distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                    find_unused_parameters=False, broadcast_buffers=False)

    trainable_params = [p for p in unwrap_model(model).parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable LoRA parameters found.")
    if is_main:
        log.info("Trainable LoRA params: %.2fM", sum(p.numel() for p in trainable_params) / 1e6)

    optimizer = torch.optim.AdamW(trainable_params, lr=args.learning_rate,
                                  weight_decay=args.weight_decay, betas=(0.9, 0.95))
    steps_per_epoch = math.ceil(len(loader) / args.gradient_accumulation_steps)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(args.mixed_precision == "fp16" and device.type == "cuda"),
    )

    global_step = 0
    if resume_ckpt is not None:
        opt_path = resume_ckpt / "optim_state.pt"
        if opt_path.is_file():
            st = torch.load(opt_path, map_location="cpu")
            try:
                optimizer.load_state_dict(st["optimizer"])
                if st.get("scheduler"):
                    scheduler.load_state_dict(st["scheduler"])
            except ValueError as exc:
                log.warning("Optimizer restore failed (%s); fresh optimizer.", exc)
            global_step = int(st.get("step", 0))
            for sv in optimizer.state.values():
                for key, value in list(sv.items()):
                    if torch.is_tensor(value):
                        sv[key] = value.to(device)

    resume_epoch = global_step // steps_per_epoch
    resume_batches_to_skip = (global_step % steps_per_epoch) * args.gradient_accumulation_steps
    if global_step >= total_steps:
        raise RuntimeError(f"Step {global_step} >= total_steps {total_steps}.")

    for epoch in range(resume_epoch, args.epochs):
        if distributed:
            loader.sampler.set_epoch(epoch)
        model.train()
        pbar = tqdm(loader, desc=f"E{epoch + 1}/{args.epochs}") if is_main else loader
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(pbar):
            if epoch == resume_epoch and step_idx < resume_batches_to_skip:
                continue

            pixel_values = batch["pixel_values"].to(device)
            cap_texts = batch["caption"]

            use_amp, amp_dtype = get_amp_settings(args.mixed_precision, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(pixel_values, caption_texts=cap_texts)
                loss_match = semantic_matching_loss(
                    out["image_embeds"],
                    out["matching_text_embeds"],
                    temperature=args.temperature,
                    target_temperature=args.target_temperature,
                    target_features=out["matching_text_embeds"],
                )
                loss = loss_match / args.gradient_accumulation_steps

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step_idx + 1) % args.gradient_accumulation_steps == 0:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                log_loss = reduce_mean(loss_match.detach(), world_size)
                if is_main:
                    pbar.set_postfix(loss=f"{log_loss.item():.4f}",
                                     lr=f"{scheduler.get_last_lr()[0]:.2e}",
                                     t=f"{time.time():.0f}")

                if is_main and global_step % args.save_every_steps == 0:
                    m = unwrap_model(model)
                    save_stage1_checkpoint(
                        output_dir=args.output_dir,
                        step=global_step,
                        model=m,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        save_total_limit=args.save_total_limit,
                        min_free_bytes=min_free_bytes,
                        model_config=build_stage1_model_config(m, clip_model_name, args),
                    )

    barrier_if_distributed(distributed, local_rank)
    if is_main:
        ensure_min_free_space(args.output_dir, min_free_bytes)
        final_dir = Path(args.output_dir) / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        m = unwrap_model(model)
        torch.save(m.state_dict(), final_dir / "model.pt")
        m.save_lora(str(final_dir / "clip_lora"))
        with open(final_dir / "model_config.json", "w", encoding="utf-8") as f:
            json.dump(build_stage1_model_config(m, clip_model_name, args), f, indent=2)

        if init_checkpoint_dir is not None:
            for name in ("pytorch_lora_weights.safetensors", "unet_lora_state.pt"):
                src = init_checkpoint_dir / name
                if src.is_file():
                    shutil.copy2(src, final_dir / name)

        log.info("Stage-1 CLIP LoRA done. Final checkpoint: %s", final_dir)

    cleanup_distributed(distributed)


if __name__ == "__main__":
    main()
