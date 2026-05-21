#!/usr/bin/env python3
"""Generate pathology patches from a Stable Diffusion LoRA checkpoint."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List

import torch
from diffusers import StableDiffusionPipeline, UniPCMultistepScheduler
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sample with a UniPath diffusion LoRA checkpoint",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint_dir", required=True,
                        help="Directory containing pytorch_lora_weights.safetensors.")
    parser.add_argument("--base_model", default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--weight_name", default="pytorch_lora_weights.safetensors")

    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prompts_json", default=None,
                       help="JSON list with {id, category, caption} entries.")
    group.add_argument("--caption", default=None)
    parser.add_argument("--category", default=None)

    parser.add_argument("--num_images", default=1, type=int)
    parser.add_argument("--num_steps", default=30, type=int)
    parser.add_argument("--guidance_scale", default=7.0, type=float)
    parser.add_argument("--height", default=512, type=int)
    parser.add_argument("--width", default=512, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--mixed_precision", default="fp16", choices=["no", "fp16", "bf16"])
    return parser.parse_args()


def load_requests(args) -> List[dict]:
    if args.prompts_json:
        with open(args.prompts_json, encoding="utf-8") as f:
            data = json.load(f)
        requests = []
        for idx, item in enumerate(data):
            caption = str(item.get("caption", "")).strip()
            if caption:
                requests.append({
                    "id": str(item.get("id", f"sample_{idx}")),
                    "category": str(item.get("category", "")).strip(),
                    "caption": caption,
                })
        if not requests:
            raise ValueError("No valid entries found in --prompts_json.")
        return requests
    if not args.caption:
        raise ValueError("Provide --caption or --prompts_json.")
    return [{"id": "single", "category": args.category or "", "caption": args.caption}]


def sanitize(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in text)[:120]


def dtype_for(args, device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    if args.mixed_precision == "bf16":
        return torch.bfloat16
    if args.mixed_precision == "fp16":
        return torch.float16
    return torch.float32


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    checkpoint_dir = Path(args.checkpoint_dir)
    if not (checkpoint_dir / args.weight_name).is_file():
        raise FileNotFoundError(f"Missing LoRA weights: {checkpoint_dir / args.weight_name}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = dtype_for(args, device)
    pipe = StableDiffusionPipeline.from_pretrained(args.base_model, torch_dtype=dtype)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.load_lora_weights(str(checkpoint_dir), weight_name=args.weight_name)
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=False)

    generator = torch.Generator(device=device.type).manual_seed(args.seed)
    for request in load_requests(args):
        images = pipe(
            prompt=request["caption"],
            num_images_per_prompt=args.num_images,
            num_inference_steps=args.num_steps,
            guidance_scale=args.guidance_scale,
            height=args.height,
            width=args.width,
            generator=generator,
        ).images

        for idx, image in enumerate(images):
            assert isinstance(image, Image.Image)
            label = sanitize(request["category"]) if request["category"] else "caption"
            out_path = Path(args.output_dir) / f"{sanitize(request['id'])}_{label}_{idx:03d}.png"
            image.save(out_path)
            print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
