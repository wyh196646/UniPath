#!/usr/bin/env python3
"""Build the explicit UniPath feedback dataset for Stage-3 training.

The script implements the UniEmo-style explicit feedback loop for pathology:

1. Generate candidate images from a Stage-2 UniPath checkpoint.
2. Score each candidate with PathGen-CLIP image/text cosine similarity.
3. Keep the top candidates and write:
   - all_candidates.json
   - filtered_generated.json
   - augmented_train.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import torch
import torch.nn.functional as F
from diffusers import StableDiffusionPipeline, UniPCMultistepScheduler
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).parent))
from pathgen_clip_utils import (
    DEFAULT_PATHGEN_CLIP_MODEL,
    load_pathgen_clip_model,
    load_pathgen_tokenizer,
)
from sample_unipath import sanitize
from training_utils import load_unipath_model_config
from unipath_data import category_to_description, extract_category_from_item


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


@dataclass
class GenerationRequest:
    id: str
    source_index: int
    category: str
    caption: str


@dataclass
class Candidate:
    id: str
    source_id: str
    source_index: int
    sample_index: int
    category: str
    caption: str
    image_path: str
    classifier_score: float = 0.0
    classifier_pred: str = ""
    classifier_pred_id: int = -1
    semantic_score: float = 0.0
    combined_score: float = 0.0


def parse_args():
    parser = argparse.ArgumentParser(description="Generate, score, and filter UniPath feedback samples.")
    parser.add_argument("--json_path", required=True, type=str, help="Original training JSON used as prompt source.")
    parser.add_argument("--image_dir", required=True, type=str, help="Original image root; kept for augmented training.")
    parser.add_argument("--corr_dir", required=True, type=str, help="Directory with category_map.json.")
    parser.add_argument("--checkpoint_dir", required=True, type=str, help="Stage-2 final checkpoint.")
    parser.add_argument("--base_model", default="runwayml/stable-diffusion-v1-5", type=str)
    parser.add_argument("--clip_model", default=None, type=str, help="PathGen-CLIP fallback model.")
    parser.add_argument("--semantic_clip_model", default=None, type=str, help="PathGen-CLIP model for Sem-C scoring.")
    parser.add_argument("--output_dir", required=True, type=str)

    parser.add_argument("--max_prompts", default=256, type=int, help="Maximum source prompts to generate from.")
    parser.add_argument("--prompts_per_category", default=0, type=int, help="Optional balanced prompt cap per category.")
    parser.add_argument("--num_images_per_prompt", default=1, type=int)
    parser.add_argument("--num_steps", default=30, type=int)
    parser.add_argument("--guidance_scale", default=7.0, type=float)
    parser.add_argument("--height", default=512, type=int)
    parser.add_argument("--width", default=512, type=int)
    parser.add_argument(
        "--negative_prompt",
        default=None,
        type=str,
        help="Deprecated and ignored; feedback generation uses zero unconditional UniPath condition.",
    )
    parser.add_argument("--seed", default=42, type=int)

    parser.add_argument("--eval_batch_size", default=16, type=int)
    parser.add_argument("--mixed_precision", default="fp16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--classifier_weight", default=0.5, type=float)
    parser.add_argument("--semantic_weight", default=0.5, type=float)
    parser.add_argument("--min_classifier_score", default=0.0, type=float,
                        help="Deprecated and ignored; classifier scoring has been removed.")
    parser.add_argument("--min_semantic_score", default=-1.0, type=float)
    parser.add_argument(
        "--allow_classifier_mismatch",
        action="store_true",
        help="Keep candidates even when the classifier top-1 prediction differs from the requested category.",
    )
    parser.add_argument("--keep_top_percent", default=30.0, type=float)
    parser.add_argument("--min_keep", default=0, type=int)
    parser.add_argument("--max_keep", default=0, type=int, help="0 means no explicit cap.")
    return parser.parse_args()


def get_dtype(value: str) -> torch.dtype:
    return {"fp16": torch.float16, "bf16": torch.bfloat16}.get(value, torch.float32)


def load_prompt_requests(
    json_path: Path,
    category_map: Dict[str, int],
    max_prompts: int,
    prompts_per_category: int,
    seed: int,
) -> tuple[list[dict], list[GenerationRequest]]:
    with open(json_path, encoding="utf-8") as f:
        raw_data = json.load(f)

    grouped: dict[str, list[GenerationRequest]] = {}
    for idx, item in enumerate(raw_data):
        caption = str(item.get("caption", "")).strip()
        if not caption:
            continue
        category = extract_category_from_item(item)
        if category not in category_map:
            continue
        request_id = str(item.get("id", item.get("key", f"src_{idx:08d}")))
        grouped.setdefault(category, []).append(
            GenerationRequest(
                id=request_id,
                source_index=idx,
                category=category,
                caption=caption,
            )
        )

    rng = random.Random(seed)
    requests: list[GenerationRequest] = []
    if prompts_per_category > 0:
        for category in sorted(grouped):
            bucket = grouped[category]
            rng.shuffle(bucket)
            requests.extend(bucket[:prompts_per_category])
    else:
        for bucket in grouped.values():
            requests.extend(bucket)
        rng.shuffle(requests)

    if max_prompts > 0:
        requests = requests[:max_prompts]
    return raw_data, requests


def iter_batches(items: list[Candidate], batch_size: int) -> Iterable[list[Candidate]]:
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


def clip_eval_transform(image_size: int):
    return transforms.Compose([
        transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.48145466, 0.4578275, 0.40821073],
            [0.26862954, 0.26130258, 0.27577711],
        ),
    ])


def open_images(candidates: list[Candidate]) -> list[Image.Image]:
    return [Image.open(candidate.image_path).convert("RGB") for candidate in candidates]


def generate_candidates(args, requests: list[GenerationRequest], category_map: Dict[str, int]) -> list[Candidate]:
    checkpoint_dir = Path(args.checkpoint_dir)
    image_out_dir = Path(args.output_dir) / "images"
    image_out_dir.mkdir(parents=True, exist_ok=True)

    load_unipath_model_config(checkpoint_dir, require_model=False, require_unet=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = get_dtype(args.mixed_precision) if device.type == "cuda" else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(args.base_model, torch_dtype=dtype)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.load_lora_weights(str(checkpoint_dir), weight_name="pytorch_lora_weights.safetensors")
    pipe = pipe.to(device)
    generator = torch.Generator(device=device.type).manual_seed(args.seed)

    candidates: list[Candidate] = []
    log.info("Generating %d prompt(s), %d image(s) per prompt.", len(requests), args.num_images_per_prompt)
    for req_idx, request in enumerate(requests):
        images = pipe(
            prompt=request.caption,
            num_images_per_prompt=args.num_images_per_prompt,
            num_inference_steps=args.num_steps,
            guidance_scale=args.guidance_scale,
            height=args.height,
            width=args.width,
            generator=generator,
        ).images

        for sample_idx, image in enumerate(images):
            candidate_id = f"fb_{req_idx:06d}_{sample_idx:03d}"
            filename = f"{candidate_id}_{sanitize(request.category)}.png"
            image_path = image_out_dir / filename
            image.save(image_path)
            candidates.append(
                Candidate(
                    id=candidate_id,
                    source_id=request.id,
                    source_index=request.source_index,
                    sample_index=sample_idx,
                    category=request.category,
                    caption=request.caption,
                    image_path=str(image_path.resolve()),
                )
            )

    del pipe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return candidates


def score_classifier(args, candidates: list[Candidate], category_map: Dict[str, int]) -> None:
    del args, category_map
    log.info("Classifier scoring removed; assigning neutral classifier scores.")
    for candidate in candidates:
        candidate.classifier_score = 1.0
        candidate.classifier_pred = candidate.category
        candidate.classifier_pred_id = -1


def score_semantic(args, candidates: list[Candidate]) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = get_dtype(args.mixed_precision) if device.type == "cuda" else torch.float32
    cfg_path = Path(args.checkpoint_dir) / "model_config.json"
    checkpoint_clip_model = DEFAULT_PATHGEN_CLIP_MODEL
    if cfg_path.is_file():
        with open(cfg_path, encoding="utf-8") as f:
            checkpoint_clip_model = json.load(f).get("clip_model", DEFAULT_PATHGEN_CLIP_MODEL)
    model_name = args.semantic_clip_model or args.clip_model or checkpoint_clip_model

    tokenizer = load_pathgen_tokenizer(model_name)
    clip_model = load_pathgen_clip_model(model_name, device=device, dtype=dtype).eval()
    clip_model.requires_grad_(False)
    image_size = int(getattr(clip_model.config.vision_config, "image_size", 224))
    transform = clip_eval_transform(image_size)

    log.info("Scoring PathGen-CLIP image/text alignment for %d candidate(s).", len(candidates))
    with torch.no_grad():
        for batch in iter_batches(candidates, args.eval_batch_size):
            images = open_images(batch)
            pixel_values = torch.stack([transform(image) for image in images]).to(device=device, dtype=dtype)
            texts = [
                f"{category_to_description(candidate.category)}. {candidate.caption}"
                for candidate in batch
            ]
            tokens = tokenizer(
                texts,
                max_length=tokenizer.model_max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            input_ids = tokens.input_ids.to(device)
            attention_mask = getattr(tokens, "attention_mask", None)
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)

            image_features = clip_model.get_image_features(pixel_values=pixel_values)
            text_features = clip_model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
            # transformers >= 4.47: get_image/text_features may return a
            # BaseModelOutputWithPooling instead of a plain tensor.
            if not isinstance(image_features, torch.Tensor):
                image_features = image_features.pooler_output if image_features.pooler_output is not None \
                    else image_features.last_hidden_state[:, 0]
            if not isinstance(text_features, torch.Tensor):
                text_features = text_features.pooler_output if text_features.pooler_output is not None \
                    else text_features.last_hidden_state[:, 0]
            image_features = F.normalize(image_features.float(), dim=-1)
            text_features = F.normalize(text_features.float(), dim=-1)
            scores = (image_features * text_features).sum(dim=-1)
            for candidate, score in zip(batch, scores):
                candidate.semantic_score = float(score.item())

    del clip_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def select_candidates(args, candidates: list[Candidate]) -> list[Candidate]:
    total_weight = max(args.classifier_weight + args.semantic_weight, 1e-8)
    cls_w = args.classifier_weight / total_weight
    sem_w = args.semantic_weight / total_weight
    for candidate in candidates:
        semantic_01 = (candidate.semantic_score + 1.0) * 0.5
        candidate.combined_score = cls_w * candidate.classifier_score + sem_w * semantic_01

    qualified = [
        candidate
        for candidate in candidates
        if candidate.classifier_score >= args.min_classifier_score
        and candidate.semantic_score >= args.min_semantic_score
        and (args.allow_classifier_mismatch or candidate.classifier_pred == candidate.category)
    ]
    qualified.sort(key=lambda item: item.combined_score, reverse=True)

    keep_n = math.ceil(len(candidates) * max(0.0, args.keep_top_percent) / 100.0)
    if args.min_keep > 0:
        keep_n = max(keep_n, args.min_keep)
    if args.max_keep > 0:
        keep_n = min(keep_n, args.max_keep)
    keep_n = min(keep_n, len(qualified))
    return qualified[:keep_n]


def generated_record(candidate: Candidate) -> dict:
    return {
        "id": candidate.id,
        "wsi_id": candidate.id,
        "position": [str(candidate.sample_index), "0"],
        "caption": candidate.caption,
        "category": candidate.category,
        "image_path": candidate.image_path,
        "source": "unipath_generated_feedback",
        "source_id": candidate.source_id,
        "source_index": candidate.source_index,
        "quality": {
            "classifier_score": candidate.classifier_score,
            "classifier_pred": candidate.classifier_pred,
            "classifier_pred_id": candidate.classifier_pred_id,
            "semantic_score": candidate.semantic_score,
            "combined_score": candidate.combined_score,
        },
    }


def write_outputs(args, raw_data: list[dict], candidates: list[Candidate], selected: list[Candidate]) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_candidates_path = out_dir / "all_candidates.json"
    filtered_path = out_dir / "filtered_generated.json"
    augmented_path = out_dir / "augmented_train.json"
    summary_path = out_dir / "feedback_summary.json"

    selected_records = [generated_record(candidate) for candidate in selected]
    with open(all_candidates_path, "w", encoding="utf-8") as f:
        json.dump([asdict(candidate) for candidate in candidates], f, indent=2, ensure_ascii=False)
    with open(filtered_path, "w", encoding="utf-8") as f:
        json.dump(selected_records, f, indent=2, ensure_ascii=False)
    with open(augmented_path, "w", encoding="utf-8") as f:
        json.dump(raw_data + selected_records, f, indent=2, ensure_ascii=False)

    summary = {
        "num_candidates": len(candidates),
        "num_selected": len(selected),
        "keep_top_percent": args.keep_top_percent,
        "min_classifier_score": args.min_classifier_score,
        "min_semantic_score": args.min_semantic_score,
        "allow_classifier_mismatch": args.allow_classifier_mismatch,
        "all_candidates": str(all_candidates_path),
        "filtered_generated": str(filtered_path),
        "augmented_train": str(augmented_path),
    }
    if candidates:
        summary["classifier_score_mean"] = sum(c.classifier_score for c in candidates) / len(candidates)
        summary["semantic_score_mean"] = sum(c.semantic_score for c in candidates) / len(candidates)
        summary["combined_score_mean"] = sum(c.combined_score for c in candidates) / len(candidates)
    if selected:
        summary["selected_classifier_score_mean"] = sum(c.classifier_score for c in selected) / len(selected)
        summary["selected_semantic_score_mean"] = sum(c.semantic_score for c in selected) / len(selected)
        summary["selected_combined_score_mean"] = sum(c.combined_score for c in selected) / len(selected)

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    log.info("Selected %d/%d candidate(s). Augmented JSON: %s", len(selected), len(candidates), augmented_path)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    corr_dir = Path(args.corr_dir)
    with open(corr_dir / "category_map.json", encoding="utf-8") as f:
        category_map: Dict[str, int] = json.load(f)

    raw_data, requests = load_prompt_requests(
        Path(args.json_path),
        category_map,
        max_prompts=args.max_prompts,
        prompts_per_category=args.prompts_per_category,
        seed=args.seed,
    )
    if not requests:
        raise RuntimeError("No valid generation prompts found.")

    candidates = generate_candidates(args, requests, category_map)
    if not candidates:
        raise RuntimeError("No candidate images were generated.")

    score_classifier(args, candidates, category_map)
    score_semantic(args, candidates)
    selected = select_candidates(args, candidates)

    if not selected:
        log.warning(
            "ALL %d candidate(s) were filtered out — augmented_train.json will contain "
            "only the original training data with no feedback benefit.\n"
            "Likely cause: semantic scores are below the filtering threshold or "
            "keep_top_percent is too strict. Category-classifier filtering is deprecated "
            "and currently assigns neutral scores.\n"
            "Remedies:\n"
            "  1. Lower --min_semantic_score.\n"
            "  2. Raise --keep_top_percent.\n"
            "  3. Generate more candidates per prompt.",
            len(candidates),
        )

    write_outputs(args, raw_data, candidates, selected)


if __name__ == "__main__":
    main()
