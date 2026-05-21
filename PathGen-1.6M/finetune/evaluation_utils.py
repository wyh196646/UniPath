from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]


def get_eval_dtype(precision: str, device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    return {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision, torch.float32)


def iter_batches(items: Sequence, batch_size: int) -> Iterable[Sequence]:
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


def load_json(path: str | Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def sample_records(records: list[dict], max_samples: int, seed: int) -> list[dict]:
    if max_samples <= 0 or len(records) <= max_samples:
        return records
    rng = random.Random(seed)
    indices = list(range(len(records)))
    rng.shuffle(indices)
    return [records[idx] for idx in indices[:max_samples]]


def clip_eval_transform(image_size: int):
    return transforms.Compose([
        transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(CLIP_MEAN, CLIP_STD),
    ])


def open_rgb(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def resolve_clip_model_image_size(clip_model, default: int = 224) -> int:
    vision_config = getattr(getattr(clip_model, "config", None), "vision_config", None)
    image_size = getattr(vision_config, "image_size", default)
    if isinstance(image_size, (tuple, list)) and image_size:
        image_size = image_size[0]
    try:
        image_size = int(image_size)
    except (TypeError, ValueError):
        image_size = int(default)
    return image_size if image_size > 0 else int(default)


def category_prompt_text(category: str, description: str, template: str) -> str:
    return template.format(category=category, description=description)


def parse_prompt_templates(value: str | None) -> list[str]:
    if not value:
        return [
            "{description}",
            "a pathology patch showing {description}",
            "a microscopic H&E image of {description}",
        ]
    path = Path(value)
    if path.is_file():
        data = load_json(path)
        if not isinstance(data, list):
            raise ValueError(f"Prompt template file must contain a JSON list: {path}")
        return [str(item) for item in data]
    return [item.strip() for item in value.split("||") if item.strip()]


def average_text_features_by_template(
    clip_model,
    tokenizer,
    categories: list[str],
    descriptions: list[str],
    templates: list[str],
    device: torch.device,
) -> torch.Tensor:
    all_template_features: list[torch.Tensor] = []
    for template in templates:
        texts = [
            category_prompt_text(category, description, template)
            for category, description in zip(categories, descriptions)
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
        text_features = clip_model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
        all_template_features.append(F.normalize(text_features.float(), dim=-1))
    stacked = torch.stack(all_template_features, dim=0).mean(dim=0)
    return F.normalize(stacked, dim=-1)


def classification_metrics(
    y_true: Sequence[int],
    scores: np.ndarray,
    id_to_label: dict[int, str] | None = None,
    topk: tuple[int, ...] = (1, 5),
) -> dict:
    y = np.asarray(y_true, dtype=np.int64)
    if y.size == 0:
        return {}
    scores = np.asarray(scores)
    n_classes = scores.shape[1]
    pred = scores.argmax(axis=1)
    present_classes = sorted(int(cls) for cls in np.unique(y))

    result: dict[str, Any] = {
        "num_samples": int(y.size),
        "num_classes_total": int(n_classes),
        "num_classes_present": int(len(present_classes)),
        "top1_accuracy": float((pred == y).mean()),
    }

    order = np.argsort(-scores, axis=1)
    for k in topk:
        kk = min(int(k), n_classes)
        hits = (order[:, :kk] == y[:, None]).any(axis=1)
        result[f"top{kk}_accuracy"] = float(hits.mean())

    per_class = []
    recalls = []
    f1s = []
    for cls in present_classes:
        tp = int(((pred == cls) & (y == cls)).sum())
        fp = int(((pred == cls) & (y != cls)).sum())
        fn = int(((pred != cls) & (y == cls)).sum())
        support = int((y == cls).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
        recalls.append(recall)
        f1s.append(f1)
        per_class.append({
            "class_id": int(cls),
            "label": id_to_label.get(cls, str(cls)) if id_to_label else str(cls),
            "support": support,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        })

    result["balanced_accuracy"] = float(np.mean(recalls)) if recalls else 0.0
    result["macro_f1"] = float(np.mean(f1s)) if f1s else 0.0
    result["per_class"] = per_class
    return result


def retrieval_metrics(
    query_features: np.ndarray,
    target_features: np.ndarray,
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict:
    query = np.asarray(query_features, dtype=np.float32)
    target = np.asarray(target_features, dtype=np.float32)
    if query.shape != target.shape:
        raise ValueError(f"Retrieval features must have same shape, got {query.shape} and {target.shape}")
    if query.shape[0] == 0:
        return {}

    sim = query @ target.T
    order = np.argsort(-sim, axis=1)
    target_ids = np.arange(sim.shape[0])[:, None]
    ranks = np.where(order == target_ids)[1] + 1
    ranks = ranks.astype(np.int64)

    result = {
        "num_queries": int(sim.shape[0]),
        "mean_rank": float(ranks.mean()),
        "median_rank": float(np.median(ranks)),
    }
    for k in ks:
        kk = min(int(k), sim.shape[1])
        result[f"recall_at_{kk}"] = float((ranks <= kk).mean())
    return result


def normalize_numpy(features: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.maximum(denom, 1e-12)


def diversity_metrics(features: np.ndarray, max_pairs: int = 4096) -> dict:
    features = normalize_numpy(np.asarray(features, dtype=np.float32))
    n = features.shape[0]
    if n < 2:
        return {"num_samples": int(n)}
    if n > max_pairs:
        rng = np.random.default_rng(0)
        idx = rng.choice(n, size=max_pairs, replace=False)
        features = features[idx]
        n = features.shape[0]
    sim = features @ features.T
    mask = ~np.eye(n, dtype=bool)
    off_diag = sim[mask]
    return {
        "num_samples": int(n),
        "mean_pairwise_cosine": float(off_diag.mean()),
        "mean_pairwise_distance": float((1.0 - off_diag).mean()),
        "duplicate_rate_cos_gt_0_98": float((off_diag > 0.98).mean()),
        "duplicate_rate_cos_gt_0_95": float((off_diag > 0.95).mean()),
    }


def nearest_neighbor_stats(
    generated_features: np.ndarray,
    real_features: np.ndarray,
    chunk_size: int = 1024,
) -> dict:
    gen = normalize_numpy(np.asarray(generated_features, dtype=np.float32))
    real = normalize_numpy(np.asarray(real_features, dtype=np.float32))
    if gen.shape[0] == 0 or real.shape[0] == 0:
        return {}

    nearest = []
    nearest_index = []
    for start in range(0, gen.shape[0], chunk_size):
        sims = gen[start:start + chunk_size] @ real.T
        nearest.append(sims.max(axis=1))
        nearest_index.append(sims.argmax(axis=1))
    nearest_scores = np.concatenate(nearest)
    nearest_indices = np.concatenate(nearest_index)
    return {
        "num_generated": int(gen.shape[0]),
        "num_real": int(real.shape[0]),
        "nearest_cosine_mean": float(nearest_scores.mean()),
        "nearest_cosine_p95": float(np.percentile(nearest_scores, 95)),
        "nearest_cosine_max": float(nearest_scores.max()),
        "fraction_nearest_cos_gt_0_95": float((nearest_scores > 0.95).mean()),
        "fraction_nearest_cos_gt_0_98": float((nearest_scores > 0.98).mean()),
        "nearest_indices": nearest_indices.astype(int).tolist(),
        "nearest_scores": nearest_scores.astype(float).tolist(),
    }


def frechet_distance(features_a: np.ndarray, features_b: np.ndarray, eps: float = 1e-6) -> float:
    a = np.asarray(features_a, dtype=np.float64)
    b = np.asarray(features_b, dtype=np.float64)
    if a.shape[0] < 2 or b.shape[0] < 2:
        return float("nan")

    mu_a = a.mean(axis=0)
    mu_b = b.mean(axis=0)
    cov_a = np.cov(a, rowvar=False)
    cov_b = np.cov(b, rowvar=False)
    cov_a = np.atleast_2d(cov_a)
    cov_b = np.atleast_2d(cov_b)

    try:
        from scipy import linalg

        covmean = linalg.sqrtm(cov_a @ cov_b)
        if not np.isfinite(covmean).all():
            offset = np.eye(cov_a.shape[0]) * eps
            covmean = linalg.sqrtm((cov_a + offset) @ (cov_b + offset))
        if np.iscomplexobj(covmean):
            covmean = covmean.real
    except Exception:
        product = cov_a @ cov_b
        product = (product + product.T) * 0.5
        eigvals = np.linalg.eigvalsh(product)
        covmean_trace = float(np.sqrt(np.clip(eigvals, 0.0, None)).sum())
        diff = mu_a - mu_b
        return float(diff @ diff + np.trace(cov_a) + np.trace(cov_b) - 2.0 * covmean_trace)

    diff = mu_a - mu_b
    value = diff @ diff + np.trace(cov_a) + np.trace(cov_b) - 2.0 * np.trace(covmean)
    return float(max(value, 0.0))


def compute_pixel_pair_metrics(generated_path: str | Path, reference_path: str | Path, size: int = 512) -> dict:
    gen = open_rgb(generated_path).resize((size, size), Image.BICUBIC)
    ref = open_rgb(reference_path).resize((size, size), Image.BICUBIC)
    x = np.asarray(gen).astype(np.float64) / 255.0
    y = np.asarray(ref).astype(np.float64) / 255.0
    mse = float(np.mean((x - y) ** 2))
    psnr = float("inf") if mse <= 0 else float(20.0 * math.log10(1.0 / math.sqrt(mse)))

    x_flat = x.reshape(-1)
    y_flat = y.reshape(-1)
    x_mean = float(x_flat.mean())
    y_mean = float(y_flat.mean())
    x_var = float(x_flat.var())
    y_var = float(y_flat.var())
    cov = float(((x_flat - x_mean) * (y_flat - y_mean)).mean())
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim = ((2 * x_mean * y_mean + c1) * (2 * cov + c2)) / (
        (x_mean ** 2 + y_mean ** 2 + c1) * (x_var + y_var + c2)
    )
    ncc = cov / max(math.sqrt(x_var * y_var), 1e-12)
    return {
        "mse": mse,
        "psnr": psnr,
        "ssim_global": float(ssim),
        "ncc": float(ncc),
    }


def mean_dicts(rows: list[dict]) -> dict:
    if not rows:
        return {}
    keys = sorted({key for row in rows for key in row if isinstance(row.get(key), (int, float))})
    return {key: float(np.mean([row[key] for row in rows if key in row])) for key in keys}
