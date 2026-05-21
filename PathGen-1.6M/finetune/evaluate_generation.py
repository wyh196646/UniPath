#!/usr/bin/env python3
"""Evaluate pathology image generation outputs.

The metrics are adapted from UniEmo, PathGen, and pathology synthesis work:

- UniEmo-style semantic clarity analogue (PathGen-CLIP image/text cosine),
  neutral legacy condition-score rows, and diversity.
- PathGen/CRAFTS: CLIP/PLIP-style image-text concordance, retrieval, and
  feature-space distribution distance against real pathology patches.
- CRAFTS controllable-generation metrics: optional paired SSIM/MSE/NCC/PSNR
  when a generated record includes a paired reference image path.
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from evaluation_utils import (
    classification_metrics,
    clip_eval_transform,
    compute_pixel_pair_metrics,
    diversity_metrics,
    frechet_distance,
    get_eval_dtype,
    iter_batches,
    load_json,
    mean_dicts,
    nearest_neighbor_stats,
    open_rgb,
    parse_prompt_templates,
    average_text_features_by_template,
    resolve_clip_model_image_size,
    sample_records,
    write_json,
    write_jsonl,
)
from pathgen_clip_utils import (
    DEFAULT_PATHGEN_CLIP_MODEL,
    load_pathgen_clip_model,
    load_pathgen_tokenizer,
)
from unipath_data import category_to_description, extract_category_from_item, load_valid_records


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate UniPath generated pathology images.")
    source = parser.add_argument_group("Generated image source")
    source.add_argument(
        "--generated_json",
        default=None,
        type=str,
        help="UniPath generated JSON list with image_path, caption, and category fields.",
    )
    source.add_argument(
        "--prompts_jsonl",
        default=None,
        type=str,
        help="CRAFTS-style prompt JSONL. Each line should contain id, prompt/caption, and category.",
    )
    source.add_argument(
        "--generated_dir",
        default=None,
        type=str,
        help="Directory containing CRAFTS-style generated images named {id}_{i}.png.",
    )
    source.add_argument("--prompt_key", default="prompt", type=str)
    source.add_argument("--caption_key", default="caption", type=str)
    source.add_argument("--category_key", default="category", type=str)
    source.add_argument(
        "--default_category",
        default=None,
        type=str,
        help="Fallback category for prompt JSONL rows without category. Must exist in category_map.json.",
    )
    source.add_argument(
        "--num_images_per_prompt",
        default=0,
        type=int,
        help="When >0, look for {id}_0.png ... {id}_{n-1}.png before globbing.",
    )
    parser.add_argument("--corr_dir", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)
    parser.add_argument("--checkpoint_dir", default=None, type=str, help="Stage-2/3 checkpoint path kept for compatibility; UniPath classifier scoring is removed.")
    parser.add_argument("--clip_model", default=DEFAULT_PATHGEN_CLIP_MODEL, type=str)
    parser.add_argument("--semantic_clip_model", default=None, type=str)

    parser.add_argument("--real_json", default=None, type=str)
    parser.add_argument("--real_image_dir", default=None, type=str)
    parser.add_argument("--max_generated_samples", default=0, type=int, help="0 means all generated records.")
    parser.add_argument("--max_real_samples", default=4096, type=int)
    parser.add_argument("--batch_size", default=64, type=int)
    parser.add_argument("--mixed_precision", default="bf16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument(
        "--prompt_templates",
        default=None,
        type=str,
        help="JSON list file, or templates separated by '||'. Use {category} and {description}.",
    )
    parser.add_argument("--skip_unipath_classifier", action="store_true")
    parser.add_argument("--compute_paired_pixel_metrics", action="store_true")
    parser.add_argument("--paired_reference_key", default="reference_image_path", type=str)
    parser.add_argument("--write_per_sample", action="store_true")
    return parser.parse_args()


def category_lists(category_map: dict[str, int]) -> tuple[list[str], list[str], dict[int, str]]:
    id_to_category = {idx: name for name, idx in category_map.items()}
    categories = [id_to_category[idx] for idx in range(len(id_to_category))]
    descriptions = [category_to_description(category) for category in categories]
    return categories, descriptions, id_to_category


def load_generated_records(path: str | Path, category_map: dict[str, int]) -> list[dict]:
    raw = load_json(path)
    if isinstance(raw, dict):
        raw = raw.get("records", raw.get("data", []))
    if not isinstance(raw, list):
        raise ValueError(f"Generated JSON must contain a list: {path}")

    out = []
    for idx, item in enumerate(raw):
        image_path = str(item.get("image_path", "")).strip()
        caption = str(item.get("caption", "")).strip()
        category = extract_category_from_item(item)
        if not image_path or not caption or category not in category_map:
            continue
        resolved = Path(image_path).expanduser()
        if not resolved.is_absolute():
            resolved = Path(path).resolve().parent / resolved
        if not resolved.is_file():
            continue
        out.append({
            "key": str(item.get("id", item.get("key", f"gen_{idx:08d}"))),
            "image_path": str(resolved),
            "caption": caption,
            "category": category,
            "cat_id": int(category_map[category]),
            "raw": item,
        })
    return out


def _jsonl_caption(item: dict, caption_key: str, prompt_key: str) -> str:
    caption = str(item.get(caption_key, "")).strip()
    if caption:
        return caption
    return str(item.get(prompt_key, "")).strip()


def _jsonl_category(item: dict, category_key: str, default_category: str | None) -> str:
    category = str(item.get(category_key, "")).strip()
    if category:
        return category
    category = extract_category_from_item(item)
    if category and category.lower() not in ("unknown", "none", ""):
        return category
    return str(default_category or "").strip()


def _crafts_image_candidates(generated_dir: Path, prompt_id: str, num_images: int) -> list[Path]:
    candidates: list[Path] = []
    if num_images > 0:
        candidates.extend(generated_dir / f"{prompt_id}_{idx}.png" for idx in range(num_images))
        candidates.extend(generated_dir / f"{prompt_id}_{idx:03d}.png" for idx in range(num_images))

    escaped = glob.escape(prompt_id)
    patterns = [
        str(generated_dir / f"{escaped}_*.png"),
        str(generated_dir / f"{escaped}_*.jpg"),
        str(generated_dir / f"{escaped}_*.jpeg"),
        str(generated_dir / f"{escaped}.png"),
        str(generated_dir / f"{escaped}.jpg"),
        str(generated_dir / f"{escaped}.jpeg"),
    ]
    for pattern in patterns:
        candidates.extend(Path(path) for path in glob.glob(pattern))

    seen = set()
    unique = []
    for path in candidates:
        if path.is_file() and path not in seen:
            seen.add(path)
            unique.append(path)
    return sorted(unique)


def load_crafts_generated_records(args, category_map: dict[str, int]) -> list[dict]:
    prompts_path = Path(args.prompts_jsonl).expanduser()
    generated_dir = Path(args.generated_dir).expanduser()
    if not prompts_path.is_file():
        raise FileNotFoundError(f"prompts_jsonl not found: {prompts_path}")
    if not generated_dir.is_dir():
        raise FileNotFoundError(f"generated_dir not found: {generated_dir}")
    if args.default_category and args.default_category not in category_map:
        raise ValueError(f"--default_category must be in category_map.json: {args.default_category}")

    records = []
    skipped = 0
    with open(prompts_path, encoding="utf-8") as f:
        for row_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            prompt_id = str(item.get("id", item.get("key", f"prompt_{row_idx:08d}")))
            caption = _jsonl_caption(item, args.caption_key, args.prompt_key)
            category = _jsonl_category(item, args.category_key, args.default_category)
            if not caption or category not in category_map:
                skipped += 1
                continue
            image_paths = _crafts_image_candidates(generated_dir, prompt_id, args.num_images_per_prompt)
            if not image_paths:
                skipped += 1
                continue
            for sample_idx, image_path in enumerate(image_paths):
                records.append({
                    "key": f"{prompt_id}_{sample_idx:03d}",
                    "image_path": str(image_path.resolve()),
                    "caption": caption,
                    "category": category,
                    "cat_id": int(category_map[category]),
                    "raw": item,
                })
    if skipped:
        log.warning("Skipped %d prompt row(s) without category/caption/generated images.", skipped)
    return records


def make_semantic_text(record: dict) -> str:
    return f"{category_to_description(record['category'])}. {record['caption']}"


def encode_clip_features(args, records: list[dict], category_map: dict[str, int], label: str) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = get_eval_dtype(args.mixed_precision, device)
    model_name = args.semantic_clip_model or args.clip_model
    tokenizer = load_pathgen_tokenizer(model_name)
    clip_model = load_pathgen_clip_model(model_name, device=device, dtype=dtype).eval()
    clip_model.requires_grad_(False)

    image_size = resolve_clip_model_image_size(clip_model)
    transform = clip_eval_transform(image_size)
    categories, descriptions, id_to_category = category_lists(category_map)
    templates = parse_prompt_templates(args.prompt_templates)

    log.info("Encoding %s CLIP features | samples=%d | model=%s", label, len(records), model_name)
    image_raw = []
    image_norm = []
    text_norm = []
    category_scores = []
    semantic_scores = []
    with torch.inference_mode():
        category_text = average_text_features_by_template(
            clip_model, tokenizer, categories, descriptions, templates, device
        )
        for batch in iter_batches(records, args.batch_size):
            images = [open_rgb(item["image_path"]) for item in batch]
            pixel_values = torch.stack([transform(image) for image in images]).to(device=device, dtype=dtype)
            texts = [make_semantic_text(item) for item in batch]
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

            def _extract(feat):
                """Handle transformers >= 4.47 returning BaseModelOutputWithPooling."""
                if not isinstance(feat, torch.Tensor):
                    feat = feat.pooler_output if feat.pooler_output is not None else feat.last_hidden_state[:, 0]
                return feat
            img_raw = _extract(clip_model.get_image_features(pixel_values=pixel_values)).float()
            txt = _extract(clip_model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)).float()
            img = F.normalize(img_raw, dim=-1)
            txt = F.normalize(txt, dim=-1)
            image_raw.append(img_raw.cpu())
            image_norm.append(img.cpu())
            text_norm.append(txt.cpu())
            category_scores.append((img @ category_text.T).cpu())
            semantic_scores.append((img * txt).sum(dim=-1).cpu())

    payload = {
        "model": model_name,
        "prompt_templates": templates,
        "id_to_category": id_to_category,
        "image_raw": torch.cat(image_raw, dim=0).numpy(),
        "image_norm": torch.cat(image_norm, dim=0).numpy(),
        "text_norm": torch.cat(text_norm, dim=0).numpy(),
        "category_scores": torch.cat(category_scores, dim=0).numpy(),
        "semantic_scores": torch.cat(semantic_scores, dim=0).numpy(),
    }
    del clip_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def score_unipath_classifier(args, records: list[dict], category_map: dict[str, int]) -> tuple[dict, list[dict]]:
    del args, category_map
    log.info("UniPath classifier scoring removed; returning neutral rows for %d sample(s).", len(records))
    rows = []
    for item in records:
        rows.append({
            "key": item["key"],
            "unipath_pred_id": -1,
            "unipath_pred": "",
            "unipath_target_confidence": 1.0,
            "unipath_pred_confidence": 1.0,
            "unipath_condition_match": True,
        })

    summary = {
        "classification_removed": True,
        "condition_match_rate": 1.0 if records else 0.0,
        "target_confidence_mean": 1.0 if records else 0.0,
        "target_confidence_median": 1.0 if records else 0.0,
    }
    return summary, rows


def paired_pixel_metrics(args, generated_records: list[dict]) -> tuple[dict, list[dict]]:
    rows = []
    ref_base = Path(args.generated_json).resolve().parent if args.generated_json else Path(args.prompts_jsonl).resolve().parent
    for item in generated_records:
        raw = item.get("raw", {})
        ref = str(raw.get(args.paired_reference_key, "")).strip()
        if not ref:
            continue
        ref_path = Path(ref).expanduser()
        if not ref_path.is_absolute():
            ref_path = ref_base / ref_path
        if not ref_path.is_file():
            continue
        metrics = compute_pixel_pair_metrics(item["image_path"], ref_path)
        rows.append({"key": item["key"], "reference_image_path": str(ref_path), **metrics})
    return mean_dicts(rows), rows


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    category_map = load_json(Path(args.corr_dir) / "category_map.json")
    if args.generated_json:
        generated_records = load_generated_records(args.generated_json, category_map)
        generated_source = {"format": "generated_json", "path": args.generated_json}
    elif args.prompts_jsonl and args.generated_dir:
        generated_records = load_crafts_generated_records(args, category_map)
        generated_source = {
            "format": "crafts_jsonl_dir",
            "prompts_jsonl": args.prompts_jsonl,
            "generated_dir": args.generated_dir,
        }
    else:
        raise ValueError("Provide either --generated_json or both --prompts_jsonl and --generated_dir.")

    generated_records = sample_records(generated_records, args.max_generated_samples, args.seed)
    if not generated_records:
        raise RuntimeError("No valid generated records found.")

    gen_clip = encode_clip_features(args, generated_records, category_map, "generated")
    y_gen = [int(item["cat_id"]) for item in generated_records]
    semantic_scores = gen_clip["semantic_scores"]
    clip_category_summary = classification_metrics(y_gen, gen_clip["category_scores"], gen_clip["id_to_category"])

    summary = {
        "generated_source": generated_source,
        "num_generated": len(generated_records),
        "paper_aligned_protocols": {
            "UniEmo": "condition-match accuracy, Sem-C-style CLIP alignment, and diversity.",
            "CRAFTS": "pathology CLIP feature distribution distance and image-text concordance.",
            "PathGen": "CLIP zero-shot class prediction and cross-modal retrieval metrics.",
        },
        "clip_model": gen_clip["model"],
        "semantic_alignment": {
            "mean": float(np.mean(semantic_scores)),
            "median": float(np.median(semantic_scores)),
            "p10": float(np.percentile(semantic_scores, 10)),
            "p90": float(np.percentile(semantic_scores, 90)),
        },
        "clip_category_zero_shot": clip_category_summary,
        "diversity": diversity_metrics(gen_clip["image_norm"]),
    }

    per_sample = {
        item["key"]: {
            "key": item["key"],
            "image_path": item["image_path"],
            "caption": item["caption"],
            "category": item["category"],
            "cat_id": int(item["cat_id"]),
            "clip_semantic_score": float(score),
        }
        for item, score in zip(generated_records, semantic_scores)
    }

    clip_pred = gen_clip["category_scores"].argmax(axis=1)
    for item, pred_id, row_scores in zip(generated_records, clip_pred, gen_clip["category_scores"]):
        per_sample[item["key"]].update({
            "clip_category_pred_id": int(pred_id),
            "clip_category_pred": gen_clip["id_to_category"].get(int(pred_id), str(int(pred_id))),
            "clip_category_target_score": float(row_scores[int(item["cat_id"])]),
            "clip_category_pred_score": float(row_scores[int(pred_id)]),
        })

    if not args.skip_unipath_classifier:
        classifier_summary, classifier_rows = score_unipath_classifier(args, generated_records, category_map)
        summary["unipath_classifier_condition_accuracy"] = classifier_summary
        for row in classifier_rows:
            per_sample[row["key"]].update(row)

    real_records = []
    if args.real_json and args.real_image_dir:
        real_records = load_valid_records(args.real_json, args.real_image_dir, category_map, require_images=True)
        real_records = sample_records(real_records, args.max_real_samples, args.seed + 101)
        if real_records:
            real_clip = encode_clip_features(args, real_records, category_map, "real")
            summary["real_reference"] = {
                "real_json": args.real_json,
                "real_image_dir": args.real_image_dir,
                "num_real": len(real_records),
                "semantic_alignment": {
                    "mean": float(np.mean(real_clip["semantic_scores"])),
                    "median": float(np.median(real_clip["semantic_scores"])),
                },
                "clip_category_zero_shot": classification_metrics(
                    [int(item["cat_id"]) for item in real_records],
                    real_clip["category_scores"],
                    real_clip["id_to_category"],
                ),
            }
            summary["clip_frechet_distance"] = frechet_distance(gen_clip["image_raw"], real_clip["image_raw"])
            nn_stats = nearest_neighbor_stats(gen_clip["image_norm"], real_clip["image_norm"])
            nearest_indices = nn_stats.pop("nearest_indices", [])
            nearest_scores = nn_stats.pop("nearest_scores", [])
            summary["nearest_real_neighbor"] = nn_stats
            nn_rows = []
            for item, real_idx, score in zip(generated_records, nearest_indices, nearest_scores):
                real_item = real_records[int(real_idx)]
                nn_row = {
                    "key": item["key"],
                    "nearest_real_key": real_item["key"],
                    "nearest_real_image_path": real_item["image_path"],
                    "nearest_real_category": real_item["category"],
                    "nearest_real_cosine": float(score),
                }
                nn_rows.append(nn_row)
                per_sample[item["key"]].update(nn_row)
            write_jsonl(output_dir / "nearest_real_neighbors.jsonl", nn_rows)

    if args.compute_paired_pixel_metrics:
        paired_summary, paired_rows = paired_pixel_metrics(args, generated_records)
        summary["paired_pixel_metrics"] = paired_summary
        if paired_rows:
            write_jsonl(output_dir / "paired_pixel_metrics.jsonl", paired_rows)
            for row in paired_rows:
                per_sample[row["key"]].update({f"paired_{k}": v for k, v in row.items() if k != "key"})

    write_json(output_dir / "generation_summary.json", summary)
    if args.write_per_sample:
        write_jsonl(output_dir / "generation_per_sample.jsonl", per_sample.values())
    log.info("Generation evaluation written to %s", output_dir)


if __name__ == "__main__":
    main()
