#!/usr/bin/env python3
"""Evaluate UniPath/PathGen-CLIP understanding on pathology image-text data.

The script covers the evaluation axes used by PathGen-CLIP and UniEmo:

1. PathGen-CLIP zero-shot classification with category text prompts.
2. PathGen-CLIP image-caption retrieval, matching the retrieval protocol used
   in pathology synthesis papers for semantic alignment.
3. Stage-1 CLIP LoRA zero-shot and image-caption retrieval.

It accepts the same JSON/image_dir/category_map format as training, so external
benchmarks can be evaluated by converting them into the UniPath manifest format.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from evaluation_utils import (
    average_text_features_by_template,
    classification_metrics,
    clip_eval_transform,
    get_eval_dtype,
    iter_batches,
    load_json,
    open_rgb,
    parse_prompt_templates,
    retrieval_metrics,
    resolve_clip_model_image_size,
    sample_records,
    write_json,
    write_jsonl,
)
from models.unipath_model import UniPathModel
from pathgen_clip_utils import (
    DEFAULT_PATHGEN_CLIP_MODEL,
    load_pathgen_clip_model,
    load_pathgen_tokenizer,
)
from training_utils import load_unipath_model_config
from unipath_data import category_to_description, load_valid_records


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate UniPath understanding and PathGen-CLIP zero-shot ability.")
    parser.add_argument("--json_path", required=True, type=str)
    parser.add_argument("--image_dir", required=True, type=str)
    parser.add_argument("--corr_dir", required=True, type=str)
    parser.add_argument("--checkpoint_dir", default=None, type=str, help="Stage-1/2/3 final checkpoint for UniPath eval.")
    parser.add_argument("--clip_model", default=DEFAULT_PATHGEN_CLIP_MODEL, type=str)
    parser.add_argument("--output_dir", required=True, type=str)

    parser.add_argument("--batch_size", default=64, type=int)
    parser.add_argument("--max_samples", default=0, type=int, help="0 means all valid records.")
    parser.add_argument("--max_retrieval_samples", default=2048, type=int)
    parser.add_argument("--mixed_precision", default="bf16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument(
        "--prompt_templates",
        default=None,
        type=str,
        help="JSON list file, or templates separated by '||'. Use {category} and {description}.",
    )
    parser.add_argument("--skip_clip_zero_shot", action="store_true")
    parser.add_argument("--skip_unipath", action="store_true")
    parser.add_argument("--write_per_sample", action="store_true")
    return parser.parse_args()


def category_lists(category_map: dict[str, int]) -> tuple[list[str], list[str], dict[int, str]]:
    id_to_category = {idx: name for name, idx in category_map.items()}
    categories = [id_to_category[idx] for idx in range(len(id_to_category))]
    descriptions = [category_to_description(category) for category in categories]
    return categories, descriptions, id_to_category


def evaluate_clip_zero_shot(args, records: list[dict], category_map: dict[str, int]) -> tuple[dict, list[dict]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = get_eval_dtype(args.mixed_precision, device)
    tokenizer = load_pathgen_tokenizer(args.clip_model)
    clip_model = load_pathgen_clip_model(args.clip_model, device=device, dtype=dtype).eval()
    clip_model.requires_grad_(False)

    image_size = resolve_clip_model_image_size(clip_model)
    transform = clip_eval_transform(image_size)
    categories, descriptions, id_to_category = category_lists(category_map)
    templates = parse_prompt_templates(args.prompt_templates)
    log.info("PathGen-CLIP zero-shot eval | samples=%d | classes=%d", len(records), len(categories))

    with torch.inference_mode():
        category_text = average_text_features_by_template(
            clip_model, tokenizer, categories, descriptions, templates, device
        )

        image_features = []
        caption_features = []
        category_scores = []
        for batch in iter_batches(records, args.batch_size):
            images = [open_rgb(item["image_path"]) for item in batch]
            pixel_values = torch.stack([transform(image) for image in images]).to(device=device, dtype=dtype)
            captions = [item["caption"] for item in batch]
            tokens = tokenizer(
                captions,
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
            img_feat = F.normalize(_extract(clip_model.get_image_features(pixel_values=pixel_values)).float(), dim=-1)
            txt_feat = F.normalize(
                _extract(clip_model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)).float(),
                dim=-1,
            )
            image_features.append(img_feat.cpu())
            caption_features.append(txt_feat.cpu())
            category_scores.append((img_feat @ category_text.T).cpu())

    image_features_np = torch.cat(image_features, dim=0).numpy()
    caption_features_np = torch.cat(caption_features, dim=0).numpy()
    category_scores_np = torch.cat(category_scores, dim=0).numpy()
    y_true = [int(item["cat_id"]) for item in records]

    retrieval_records = records
    if args.max_retrieval_samples > 0 and len(records) > args.max_retrieval_samples:
        retrieval_records = sample_records(records, args.max_retrieval_samples, args.seed + 17)
        keep_keys = {item["key"] for item in retrieval_records}
        keep_indices = [idx for idx, item in enumerate(records) if item["key"] in keep_keys]
    else:
        keep_indices = list(range(len(records)))

    summary = {
        "model": args.clip_model,
        "prompt_templates": templates,
        "classification": classification_metrics(y_true, category_scores_np, id_to_category),
        "image_to_text_retrieval": retrieval_metrics(
            image_features_np[keep_indices],
            caption_features_np[keep_indices],
        ),
        "text_to_image_retrieval": retrieval_metrics(
            caption_features_np[keep_indices],
            image_features_np[keep_indices],
        ),
        "retrieval_note": (
            "Image-caption retrieval uses each JSON row as the positive pair. "
            "Duplicated or near-duplicated captions can make exact-pair R@K conservative."
        ),
    }

    rows = []
    pred_ids = category_scores_np.argmax(axis=1)
    for item, pred_id, scores in zip(records, pred_ids, category_scores_np):
        rows.append({
            "key": item["key"],
            "image_path": item["image_path"],
            "caption": item["caption"],
            "label_id": int(item["cat_id"]),
            "label": item["category"],
            "clip_pred_id": int(pred_id),
            "clip_pred": id_to_category.get(int(pred_id), str(int(pred_id))),
            "clip_target_score": float(scores[int(item["cat_id"])]),
            "clip_pred_score": float(scores[int(pred_id)]),
        })

    del clip_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary, rows


def evaluate_unipath(args, records: list[dict], category_map: dict[str, int]) -> tuple[dict, list[dict]]:
    """
    Evaluate UniPath understanding using the unified UniPathModel.

    Evaluate the CLIP LoRA checkpoint with the same image/text embedding path
    used during Stage-1 semantic matching.
    """
    if not args.checkpoint_dir:
        raise ValueError("--checkpoint_dir is required unless --skip_unipath is set.")

    checkpoint_dir = Path(args.checkpoint_dir)
    cfg = load_unipath_model_config(checkpoint_dir, require_model=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = get_eval_dtype(args.mixed_precision, device)

    clip_model_name = cfg.get("clip_model", args.clip_model)
    lora_cfg = cfg.get("clip_lora", {})
    model = UniPathModel(
        clip_model_name=clip_model_name,
        lora_rank=int(lora_cfg.get("rank", 32)),
        lora_alpha=int(lora_cfg.get("alpha", lora_cfg.get("rank", 32))),
        lora_dropout=float(lora_cfg.get("dropout", 0.0)),
        lora_target_modules=list(lora_cfg.get("target_modules", [])) or None,
    )
    state = torch.load(checkpoint_dir / "model.pt", map_location="cpu")
    model.load_state_dict(state, strict=False)
    model = model.to(device=device, dtype=dtype).eval()
    model.requires_grad_(False)

    image_size = cfg.get("clip_image_size", 224)
    transform = clip_eval_transform(image_size)
    categories, _, id_to_category = category_lists(category_map)

    category_descriptions = [category_to_description(c) for c in categories]
    with torch.no_grad():
        cat_text_emb = F.normalize(
            model.encode_text(category_descriptions, device, trainable=False).float(),
            dim=-1,
        )

    log.info("CLIP LoRA understanding eval | checkpoint=%s | samples=%d", checkpoint_dir, len(records))
    zero_shot_scores_all = []
    image_features = []
    text_features = []
    with torch.inference_mode():
        for batch in iter_batches(records, args.batch_size):
            images = [open_rgb(item["image_path"]) for item in batch]
            pixel_values = torch.stack([transform(image) for image in images])
            pixel_values = pixel_values.to(device=device, dtype=next(model.parameters()).dtype)
            captions = [item["caption"] for item in batch]

            out = model(
                pixel_values,
                caption_texts=captions,
                build_sd_cond=False,
            )

            image_embed = F.normalize(out["image_embeds"].float(), dim=-1)
            text_embed = F.normalize(out["matching_text_embeds"].float(), dim=-1)
            zero_shot_scores_all.append((image_embed @ cat_text_emb.T).cpu())
            image_features.append(image_embed.cpu())
            text_features.append(text_embed.cpu())

    zero_shot_scores_np = torch.cat(zero_shot_scores_all, dim=0).numpy()
    image_np = torch.cat(image_features, dim=0).numpy()
    text_np = torch.cat(text_features, dim=0).numpy()
    y_true = [int(item["cat_id"]) for item in records]

    if args.max_retrieval_samples > 0 and len(records) > args.max_retrieval_samples:
        retrieval_records = sample_records(records, args.max_retrieval_samples, args.seed + 29)
        keep_keys = {item["key"] for item in retrieval_records}
        keep_indices = [idx for idx, item in enumerate(records) if item["key"] in keep_keys]
    else:
        keep_indices = list(range(len(records)))

    summary = {
        "checkpoint_dir": str(checkpoint_dir),
        "clip_model": clip_model_name,
        "clip_lora_zero_shot_category": classification_metrics(y_true, zero_shot_scores_np, id_to_category),
        "image_to_text_retrieval": retrieval_metrics(image_np[keep_indices], text_np[keep_indices]),
        "text_to_image_retrieval": retrieval_metrics(text_np[keep_indices], image_np[keep_indices]),
        "note": "Scores use the Stage-1 CLIP LoRA checkpoint.",
    }

    rows = []
    zs_pred = zero_shot_scores_np.argmax(axis=1)
    for item, zs_id, zs_scores in zip(records, zs_pred, zero_shot_scores_np):
        rows.append({
            "key": item["key"],
            "image_path": item["image_path"],
            "caption": item["caption"],
            "label_id": int(item["cat_id"]),
            "label": item["category"],
            "clip_lora_zero_shot_pred_id": int(zs_id),
            "clip_lora_zero_shot_pred": id_to_category.get(int(zs_id), str(int(zs_id))),
            "clip_lora_zero_shot_target_score": float(zs_scores[int(item["cat_id"])]),
            "clip_lora_zero_shot_pred_score": float(zs_scores[int(zs_id)]),
        })

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary, rows


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    category_map = load_json(Path(args.corr_dir) / "category_map.json")
    records = load_valid_records(args.json_path, args.image_dir, category_map, require_images=True)
    records = sample_records(records, args.max_samples, args.seed)
    if not records:
        raise RuntimeError("No valid records found for evaluation.")

    log.info("Loaded %d valid evaluation records.", len(records))
    summary = {
        "json_path": args.json_path,
        "image_dir": args.image_dir,
        "corr_dir": args.corr_dir,
        "num_records": len(records),
        "paper_aligned_protocols": {
            "PathGen": "zero-shot image classification and image-text retrieval.",
            "UniPath": "CLIP LoRA image-text retrieval and semantic alignment.",
            "CRAFTS": "semantic image-text concordance via pathology CLIP features.",
        },
    }
    per_sample_rows: dict[str, dict] = {
        item["key"]: {
            "key": item["key"],
            "image_path": item["image_path"],
            "caption": item["caption"],
            "label_id": int(item["cat_id"]),
            "label": item["category"],
        }
        for item in records
    }

    if not args.skip_clip_zero_shot:
        clip_summary, clip_rows = evaluate_clip_zero_shot(args, records, category_map)
        summary["pathgen_clip"] = clip_summary
        for row in clip_rows:
            per_sample_rows[row["key"]].update(row)

    if not args.skip_unipath:
        unipath_summary, unipath_rows = evaluate_unipath(args, records, category_map)
        summary["unipath"] = unipath_summary
        for row in unipath_rows:
            per_sample_rows[row["key"]].update(row)

    write_json(output_dir / "understanding_summary.json", summary)
    if args.write_per_sample:
        write_jsonl(output_dir / "understanding_per_sample.jsonl", per_sample_rows.values())

    log.info("Understanding evaluation written to %s", output_dir)


if __name__ == "__main__":
    main()
