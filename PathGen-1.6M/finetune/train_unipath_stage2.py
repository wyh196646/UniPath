#!/usr/bin/env python3
"""Stage-2/3 Stable Diffusion UNet LoRA training."""

from __future__ import annotations

import argparse
import atexit
import json
import logging
import math
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from diffusers.optimization import get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from training_utils import (
    barrier_if_distributed,
    build_training_loader,
    cleanup_distributed,
    ensure_min_free_space,
    get_amp_settings,
    get_dtype,
    reduce_mean,
    setup_distributed,
    unwrap_model,
)
from unipath_data import PathologyJointDataset


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


UNET_LORA_TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]


def _checkpoint_step(path: Path) -> int:
    if not path.name.startswith("checkpoint-"):
        return -1
    try:
        return int(path.name.split("-", 1)[1])
    except ValueError:
        return -1


def _is_complete_lora_checkpoint(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "optim_state.pt").is_file()
        and (path / "unet_lora_state.pt").is_file()
    )


def resolve_resume_checkpoint(value, output_dir):
    if value is None or str(value).lower() in {"", "none", "false"}:
        return None
    if str(value).lower() == "latest":
        candidates = [
            p for p in Path(output_dir).glob("checkpoint-*")
            if _checkpoint_step(p) >= 0 and _is_complete_lora_checkpoint(p)
        ]
        if not candidates:
            raise RuntimeError(f"No complete LoRA checkpoints under {output_dir}")
        return max(candidates, key=_checkpoint_step)
    ckpt = Path(value)
    if not _is_complete_lora_checkpoint(ckpt):
        raise RuntimeError(f"Incomplete checkpoint: {ckpt}. Expected optim_state.pt and unet_lora_state.pt.")
    return ckpt


def parse_args():
    p = argparse.ArgumentParser(description="UniPath Stage-2/3: Stable Diffusion LoRA",
                                allow_abbrev=False)
    p.add_argument("--json_path", required=True)
    p.add_argument("--image_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--base_model", default="runwayml/stable-diffusion-v1-5")
    p.add_argument("--stage1_dir", default=None, help="Deprecated; kept for script compatibility.")
    p.add_argument("--init_lora_dir", default=None,
                   help="Optional previous final/checkpoint directory containing unet_lora_state.pt.")

    p.add_argument("--vae_resolution", default=512, type=int)
    p.add_argument("--epochs", default=5, type=int)
    p.add_argument("--batch_size", default=16, type=int)
    p.add_argument("--learning_rate", default=1e-4, type=float)
    p.add_argument("--weight_decay", default=1e-2, type=float)
    p.add_argument("--warmup_ratio", default=0.05, type=float)
    p.add_argument("--max_grad_norm", default=1.0, type=float)
    p.add_argument("--num_workers", default=8, type=int)
    p.add_argument("--dataloader_timeout", default=600, type=int)
    p.add_argument("--prefetch_factor", default=2, type=int)
    p.add_argument("--gradient_accumulation_steps", default=2, type=int)
    p.add_argument("--save_every_steps", default=1000, type=int)
    p.add_argument("--save_total_limit", default=2, type=int)
    p.add_argument("--min_free_checkpoint_gb", default=5.0, type=float)
    p.add_argument("--resume_from_checkpoint", default=None)
    p.add_argument("--mixed_precision", default="bf16", choices=["no", "fp16", "bf16"])
    p.add_argument("--train_data_ratio", default=1.0, type=float)

    p.add_argument("--lora_rank", default=64, type=int)
    p.add_argument("--lora_alpha", default=64, type=int)
    p.add_argument("--lora_dropout", default=0.05, type=float)
    p.add_argument("--prediction_type", default=None, choices=["epsilon", "v_prediction"])
    p.add_argument("--seed", default=42, type=int)

    # Deprecated no-op flags from the previous custom-condition trainer.
    p.add_argument("--unet_learning_rate", default=None, type=float, help=argparse.SUPPRESS)
    p.add_argument("--unet_train_scope", default="lora", help=argparse.SUPPRESS)
    p.add_argument("--cond_dropout_prob", default=0.0, type=float, help=argparse.SUPPRESS)
    p.add_argument("--lambda_u", default=0.0, type=float, help=argparse.SUPPRESS)
    p.add_argument("--lambda_cond_align", default=0.0, type=float, help=argparse.SUPPRESS)
    p.add_argument("--lambda_diff", default=1.0, type=float, help=argparse.SUPPRESS)
    p.add_argument("--lambda_match", default=0.0, type=float, help=argparse.SUPPRESS)
    p.add_argument("--lambda_anchor", default=0.0, type=float, help=argparse.SUPPRESS)
    p.add_argument("--temperature", default=0.07, type=float, help=argparse.SUPPRESS)
    p.add_argument("--target_temperature", default=0.07, type=float, help=argparse.SUPPRESS)
    return p.parse_args()


def load_lora_state(unet: UNet2DConditionModel, path: Path | None) -> None:
    if path is None:
        return
    state_path = path / "unet_lora_state.pt"
    if not state_path.is_file():
        return
    state = torch.load(state_path, map_location="cpu")
    set_peft_model_state_dict(unet, state)
    log.info("Loaded UNet LoRA weights from %s", state_path)


def lora_state_dict(unet: UNet2DConditionModel) -> dict:
    return get_peft_model_state_dict(unwrap_model(unet))


def save_lora_checkpoint(
    output_dir: str | Path,
    step: int,
    unet: UNet2DConditionModel,
    optimizer: torch.optim.Optimizer,
    scheduler,
    config: dict,
    save_total_limit: int,
    min_free_bytes: int,
) -> None:
    from training_utils import _commit_checkpoint_dir, _prepare_checkpoint_dir, _prune_checkpoints

    ensure_min_free_space(output_dir, min_free_bytes)
    ckpt_dir, tmp_dir = _prepare_checkpoint_dir(output_dir, step)
    try:
        state = lora_state_dict(unet)
        torch.save(state, tmp_dir / "unet_lora_state.pt")
        StableDiffusionPipeline.save_lora_weights(tmp_dir, unet_lora_layers=state)
        torch.save({
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler else None,
            "step": step,
        }, tmp_dir / "optim_state.pt")
        with open(tmp_dir / "trainer_state.json", "w", encoding="utf-8") as f:
            json.dump({"step": step}, f, indent=2)
        with open(tmp_dir / "model_config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
        _commit_checkpoint_dir(tmp_dir, ckpt_dir)
    except Exception:
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    _prune_checkpoints(output_dir, save_total_limit)
    log.info("Checkpoint saved -> %s", ckpt_dir)


def build_config(args) -> dict:
    return {
        "architecture": "stable_diffusion_unet_lora",
        "base_model": args.base_model,
        "category_classifier": False,
        "unet_lora": {
            "rank": int(args.lora_rank),
            "alpha": int(args.lora_alpha),
            "dropout": float(args.lora_dropout),
            "target_modules": list(UNET_LORA_TARGETS),
        },
        "stage_loss": "diffusion_mse",
    }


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
    weight_dtype = get_dtype(args.mixed_precision)
    min_free_bytes = int(max(0.0, args.min_free_checkpoint_gb) * (1024 ** 3))
    ensure_min_free_space(args.output_dir, min_free_bytes)

    resume_ckpt = resolve_resume_checkpoint(args.resume_from_checkpoint, args.output_dir)
    init_lora_dir = resume_ckpt or (Path(args.init_lora_dir) if args.init_lora_dir else None)

    dataset = PathologyJointDataset(
        json_path=args.json_path,
        image_dir=args.image_dir,
        category_map=None,
        clip_image_size=224,
        vae_resolution=args.vae_resolution,
        augment=True,
        train_data_ratio=args.train_data_ratio,
        seed=args.seed,
    )
    if len(dataset) == 0:
        raise RuntimeError("No valid samples found.")
    loader = build_training_loader(args, dataset, distributed, rank, world_size)
    if len(loader) == 0:
        raise RuntimeError("DataLoader has 0 batches.")
    if is_main:
        log.info("Samples: %d/%d | batches/epoch/rank=%d",
                 len(dataset), getattr(dataset, "total_records", len(dataset)), len(loader))

    noise_scheduler = DDPMScheduler.from_pretrained(args.base_model, subfolder="scheduler")
    if args.prediction_type is not None:
        noise_scheduler.register_to_config(prediction_type=args.prediction_type)
    tokenizer = CLIPTokenizer.from_pretrained(args.base_model, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.base_model, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(args.base_model, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(args.base_model, subfolder="unet")

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)
    unet.add_adapter(
        LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            init_lora_weights="gaussian",
            target_modules=UNET_LORA_TARGETS,
        )
    )
    load_lora_state(unet, init_lora_dir)

    vae.to(device, dtype=weight_dtype)
    text_encoder.to(device, dtype=weight_dtype)
    unet.to(device, dtype=weight_dtype)

    if distributed:
        unet = DDP(unet, device_ids=[local_rank], output_device=local_rank,
                   find_unused_parameters=False)

    trainable_params = [p for p in unwrap_model(unet).parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable UNet LoRA parameters found.")
    if is_main:
        log.info("UNet LoRA trainable params: %.2fM", sum(p.numel() for p in trainable_params) / 1e6)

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

    cfg = build_config(args)
    for epoch in range(resume_epoch, args.epochs):
        if distributed:
            loader.sampler.set_epoch(epoch)
        unwrap_model(unet).train()
        pbar = tqdm(loader, desc=f"E{epoch + 1}/{args.epochs}") if is_main else loader
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(pbar):
            if epoch == resume_epoch and step_idx < resume_batches_to_skip:
                continue

            pixel_values = batch["pixel_values_vae"].to(device, dtype=weight_dtype)
            captions = list(batch["caption"])

            with torch.no_grad():
                latents = vae.encode(pixel_values).latent_dist.sample()
                latents = latents * vae.config.scaling_factor

                tokens = tokenizer(
                    captions,
                    max_length=tokenizer.model_max_length,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                )
                encoder_hidden_states = text_encoder(
                    input_ids=tokens.input_ids.to(device),
                    attention_mask=tokens.attention_mask.to(device),
                )[0]

            bsz = latents.shape[0]
            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0,
                noise_scheduler.config.num_train_timesteps,
                (bsz,),
                device=device,
                dtype=torch.long,
            )
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            prediction_type = noise_scheduler.config.prediction_type
            target = (
                noise
                if prediction_type == "epsilon"
                else noise_scheduler.get_velocity(latents, noise, timesteps)
            )

            use_amp, amp_dtype = get_amp_settings(args.mixed_precision, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                noise_pred = unet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                ).sample
                loss_diff = F.mse_loss(noise_pred.float(), target.float(), reduction="mean")
                loss = loss_diff / args.gradient_accumulation_steps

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

                log_loss = reduce_mean(loss_diff.detach(), world_size)
                if is_main:
                    pbar.set_postfix(loss=f"{log_loss.item():.4f}",
                                     lr=f"{scheduler.get_last_lr()[0]:.2e}")

                if is_main and global_step % args.save_every_steps == 0:
                    save_lora_checkpoint(
                        output_dir=args.output_dir,
                        step=global_step,
                        unet=unwrap_model(unet),
                        optimizer=optimizer,
                        scheduler=scheduler,
                        config=cfg,
                        save_total_limit=args.save_total_limit,
                        min_free_bytes=min_free_bytes,
                    )

    barrier_if_distributed(distributed, local_rank)
    if is_main:
        ensure_min_free_space(args.output_dir, min_free_bytes)
        final_dir = Path(args.output_dir) / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        state = lora_state_dict(unwrap_model(unet))
        torch.save(state, final_dir / "unet_lora_state.pt")
        StableDiffusionPipeline.save_lora_weights(final_dir, unet_lora_layers=state)
        with open(final_dir / "model_config.json", "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        log.info("Stage diffusion LoRA done. Final checkpoint: %s", final_dir)

    cleanup_distributed(distributed)


if __name__ == "__main__":
    main()
