#!/usr/bin/env python3
"""Zero-shot pathology classification with native CLIP or UniPath adapter."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import pandas as pd
import torch
from PIL import Image, ImageFile
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True

REPO_ROOT = Path(__file__).resolve().parent
FINETUNE_DIR = REPO_ROOT / "finetune"
if str(FINETUNE_DIR) not in sys.path:
    sys.path.insert(0, str(FINETUNE_DIR))

from models.unipath_model import UniPathModel  # noqa: E402
from pathgen_clip_utils import DEFAULT_PATHGEN_CLIP_MODEL  # noqa: E402


CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")
DEFAULT_BACH_LABEL_MAP = {
    "A": "Benign",
    "B": "InSitu",
    "C": "Invasive",
    "D": "Normal",
}


def parse_label_map(value: str) -> Dict[str, str]:
    """Parse 'A=Benign,B=InSitu' into an ordered dict-like mapping."""
    value = value.strip()
    if not value:
        return dict(DEFAULT_BACH_LABEL_MAP)

    mapping: Dict[str, str] = {}
    for part in value.split(","):
        if "=" not in part:
            raise argparse.ArgumentTypeError(
                f"Invalid label map item '{part}'. Expected key=name, e.g. A=Benign."
            )
        key, name = part.split("=", 1)
        key = key.strip()
        name = name.strip()
        if not key or not name:
            raise argparse.ArgumentTypeError(f"Invalid label map item '{part}'.")
        mapping[key] = name
    if not mapping:
        raise argparse.ArgumentTypeError("Label map must contain at least one class.")
    return mapping


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-shot evaluation for PathGen-CLIP / UniPath.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument(
        "--checkpoint_dir",
        default=None,
        help="Optional UniPath checkpoint directory containing model.pt. "
             "Leave empty to evaluate the original HuggingFace PathGen-CLIP baseline.",
    )
    parser.add_argument(
        "--clip_model",
        default=None,
        help="HuggingFace CLIP model id. If omitted, checkpoint config or PathGen-CLIP default is used.",
    )
    parser.add_argument(
        "--adapter_mode",
        choices=["auto", "native", "adapter", "both"],
        default="auto",
        help="native uses frozen CLIP CLS; adapter uses UniPath adapted image embedding; "
             "both reports both paths.",
    )
    parser.add_argument(
        "--image_dir",
        default="/data/yuhaowang/pathology_evaluation/BACH/ICIAR2018_BACH_Challenge/BACH_photo",
        help="Directory containing evaluation images.",
    )
    parser.add_argument(
        "--label_csv",
        default="/data/yuhaowang/pathology_evaluation/BACH/final_processed_microscopy_data.csv",
        help="CSV with image filenames and labels.",
    )
    parser.add_argument("--file_col", default="file_name", help="CSV column containing filenames.")
    parser.add_argument(
        "--label_col",
        default="auto",
        help="CSV label column. 'auto' tries label, tumor_type, class, target.",
    )
    parser.add_argument(
        "--label_map",
        type=parse_label_map,
        default=dict(DEFAULT_BACH_LABEL_MAP),
        help="Comma-separated class mapping, e.g. A=Benign,B=InSitu,C=Invasive,D=Normal.",
    )
    parser.add_argument(
        "--prompt_template",
        default="An H&E image of {label}",
        help="Zero-shot prompt template. Must contain {label}.",
    )
    parser.add_argument(
        "--keep_label_case",
        action="store_true",
        help="Do not lowercase class names inside prompts.",
    )
    parser.add_argument("--recursive", action="store_true", help="Recursively scan image_dir.")
    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--num_workers", default=8, type=int)
    parser.add_argument(
        "--mixed_precision",
        default="bf16",
        choices=["no", "fp16", "bf16"],
        help="Model dtype on CUDA. CPU always uses float32.",
    )
    parser.add_argument("--device", default="auto", help="'auto', 'cuda', 'cuda:0', or 'cpu'.")
    return parser.parse_args()


class ImageDataset(Dataset):
    def __init__(self, samples: Sequence[Tuple[Path, int]], transform) -> None:
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        path, label_id = self.samples[idx]
        image = Image.open(path).convert("RGB")
        return self.transform(image), torch.tensor(label_id, dtype=torch.long)


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def model_dtype(mixed_precision: str, device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    if mixed_precision == "fp16":
        return torch.float16
    if mixed_precision == "bf16":
        return torch.bfloat16
    return torch.float32


def torch_load_state(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def unwrap_state_dict(state):
    if isinstance(state, dict) and "model" in state:
        nested = state["model"]
        if isinstance(nested, dict):
            state = nested
    if isinstance(state, dict) and state and all(str(k).startswith("module.") for k in state):
        state = {str(k)[7:]: v for k, v in state.items()}
    return state


def load_model(
    checkpoint_dir: str | None,
    clip_model: str | None,
    device: torch.device,
    mixed_precision: str,
) -> Tuple[UniPathModel, int]:
    dtype = model_dtype(mixed_precision, device)

    cfg = {}
    state = None
    ckpt = Path(checkpoint_dir).expanduser() if checkpoint_dir else None
    if ckpt is not None:
        cfg_path = ckpt / "model_config.json"
        model_path = ckpt / "model.pt"
        if not model_path.is_file():
            raise FileNotFoundError(f"Cannot find checkpoint file: {model_path}")
        if cfg_path.is_file():
            with open(cfg_path, encoding="utf-8") as f:
                cfg = json.load(f)
        else:
            print(f"[load_model] Warning: {cfg_path} not found; using minimal config.")
        state = unwrap_state_dict(torch_load_state(model_path))
        if cfg.get("category_classifier", False):
            print(
                "[load_model] Warning: this looks like an old category-classifier checkpoint. "
                "Use --adapter_mode native to inspect its CLIP drift; adapter mode may be invalid."
            )

    clip_name = clip_model or cfg.get("clip_model") or DEFAULT_PATHGEN_CLIP_MODEL
    model = UniPathModel(
        clip_model_name=clip_name,
        sd_cross_attn_dim=int(cfg.get("sd_cross_attn_dim", 768)),
        dropout=float(cfg.get("dropout", 0.0)),
        interactive_layer_index=cfg.get("interactive_layer_index"),
    )

    has_adapter_weights = False
    if state is not None:
        missing, unexpected = model.load_state_dict(state, strict=False)
        has_adapter_weights = not any(k.startswith("interactive_adapter.") for k in missing)
        if missing:
            print(f"[load_model] Missing keys (first 10): {missing[:10]}")
        if unexpected:
            print(f"[load_model] Unexpected keys (first 10): {unexpected[:10]}")
    image_size = int(cfg.get("clip_image_size", model.image_size()))

    model = model.to(device=device, dtype=dtype).eval()
    model.requires_grad_(False)
    model.has_adapter_weights = has_adapter_weights
    model.has_checkpoint = ckpt is not None
    model.clip_model_name = clip_name
    return model, image_size


def choose_label_column(df: pd.DataFrame, label_col: str) -> str:
    if label_col != "auto":
        if label_col not in df.columns:
            raise ValueError(f"CSV does not contain label column '{label_col}'.")
        return label_col
    for candidate in ("label", "tumor_type", "class", "target"):
        if candidate in df.columns:
            return candidate
    raise ValueError("Cannot infer label column. Pass --label_col explicitly.")


def normalise_label(raw_label, label_to_id: Dict[str, int], name_to_id: Dict[str, int]) -> int:
    raw = str(raw_label).strip()
    if raw in label_to_id:
        return label_to_id[raw]
    lower = raw.lower()
    if lower in name_to_id:
        return name_to_id[lower]
    raise ValueError(f"Unknown label '{raw}'. Check --label_map and --label_col.")


def iter_image_paths(image_dir: Path, recursive: bool) -> Iterable[Path]:
    pattern = "**/*" if recursive else "*"
    for path in sorted(image_dir.glob(pattern)):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def build_samples(args: argparse.Namespace, label_names: List[str]) -> List[Tuple[Path, int]]:
    image_dir = Path(args.image_dir).expanduser()
    if not image_dir.is_dir():
        raise NotADirectoryError(f"image_dir does not exist or is not a directory: {image_dir}")

    df = pd.read_csv(args.label_csv)
    if args.file_col not in df.columns:
        raise ValueError(f"CSV does not contain file column '{args.file_col}'.")
    label_col = choose_label_column(df, args.label_col)

    label_keys = list(args.label_map.keys())
    label_to_id = {key: idx for idx, key in enumerate(label_keys)}
    name_to_id = {name.lower(): idx for idx, name in enumerate(label_names)}

    stem_to_label: Dict[str, int] = {}
    for _, row in df.iterrows():
        stem = Path(str(row[args.file_col])).stem
        stem_to_label[stem] = normalise_label(row[label_col], label_to_id, name_to_id)

    samples: List[Tuple[Path, int]] = []
    skipped: List[str] = []
    seen_stems = set()
    for path in iter_image_paths(image_dir, args.recursive):
        stem = path.stem
        if stem in seen_stems:
            continue
        seen_stems.add(stem)
        if stem in stem_to_label:
            samples.append((path, stem_to_label[stem]))
        else:
            skipped.append(path.name)

    if skipped:
        preview = ", ".join(skipped[:8])
        suffix = " ..." if len(skipped) > 8 else ""
        print(f"[data] Skipped {len(skipped)} images not found in CSV: {preview}{suffix}")
    if not samples:
        raise RuntimeError("No labelled images found. Check --image_dir, --label_csv, and --file_col.")
    return samples


def resolve_eval_modes(adapter_mode: str, model: UniPathModel) -> List[Tuple[str, bool]]:
    if adapter_mode == "native":
        return [("native_clip", False)]
    if adapter_mode == "adapter":
        if not model.has_adapter_weights:
            raise RuntimeError("--adapter_mode adapter requires a checkpoint with interactive_adapter weights.")
        return [("unipath_adapter", True)]
    if adapter_mode == "both":
        if not model.has_adapter_weights:
            raise RuntimeError("--adapter_mode both requires a checkpoint with interactive_adapter weights.")
        return [("native_clip", False), ("unipath_adapter", True)]

    if model.has_checkpoint and model.has_adapter_weights:
        return [("unipath_adapter", True)]
    return [("native_clip", False)]


def build_prompts(label_names: Sequence[str], template: str, keep_case: bool) -> List[str]:
    if "{label}" not in template:
        raise ValueError("--prompt_template must contain '{label}'.")
    prompts = []
    for name in label_names:
        label = name if keep_case else name.lower()
        prompts.append(template.format(label=label))
    return prompts


@torch.inference_mode()
def encode_text_features(
    model: UniPathModel,
    prompts: Sequence[str],
    device: torch.device,
) -> torch.Tensor:
    return model.encode_text(
        list(prompts),
        device=device,
        trainable=False,
        project=True,
        normalize=True,
    ).float()


@torch.inference_mode()
def evaluate_mode(
    model: UniPathModel,
    dataloader: DataLoader,
    text_features: torch.Tensor,
    use_adapter: bool,
    device: torch.device,
    target_names: Sequence[str],
) -> Tuple[float, List[int], List[int]]:
    dtype = next(model.parameters()).dtype
    total = 0
    correct = 0
    gts: List[int] = []
    preds: List[int] = []

    for pixel_values, labels in tqdm(dataloader, desc="eval", leave=False):
        pixel_values = pixel_values.to(device=device, dtype=dtype, non_blocking=True)
        labels = labels.to(device=device, non_blocking=True)

        image_features = model.encode_image(
            pixel_values,
            use_adapter=use_adapter,
            normalize=True,
        ).float()
        logits = image_features @ text_features.T
        pred = logits.argmax(dim=-1)

        total += labels.numel()
        correct += (pred == labels).sum().item()
        gts.extend(labels.cpu().tolist())
        preds.extend(pred.cpu().tolist())

    accuracy = correct / max(1, total)
    print(
        classification_report(
            gts,
            preds,
            labels=list(range(len(target_names))),
            target_names=list(target_names),
            digits=3,
            zero_division=0,
        )
    )
    print(f"acc: {accuracy:.4f}")
    return accuracy, gts, preds


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    label_keys = list(args.label_map.keys())
    label_names = [args.label_map[key] for key in label_keys]
    prompts = build_prompts(label_names, args.prompt_template, args.keep_label_case)

    model, image_size = load_model(
        checkpoint_dir=args.checkpoint_dir,
        clip_model=args.clip_model,
        device=device,
        mixed_precision=args.mixed_precision,
    )
    eval_modes = resolve_eval_modes(args.adapter_mode, model)

    transform = transforms.Compose([
        transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(CLIP_MEAN, CLIP_STD),
    ])
    samples = build_samples(args, label_names)
    dataloader = DataLoader(
        ImageDataset(samples, transform),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    print("============================================================")
    print("Zero-shot evaluation")
    print(f"CLIP model : {model.clip_model_name}")
    print(f"Checkpoint : {args.checkpoint_dir or 'none (native HuggingFace baseline)'}")
    print(f"Images     : {len(samples)}")
    print(f"Image size : {image_size}")
    print(f"Device     : {device}")
    print("Prompts:")
    for key, prompt in zip(label_keys, prompts):
        print(f"  {key}: {prompt}")
    print("============================================================")

    text_features = encode_text_features(model, prompts, device)
    results = {}
    for name, use_adapter in eval_modes:
        print(f"\n[{name}] use_adapter={use_adapter}")
        acc, _, _ = evaluate_mode(
            model=model,
            dataloader=dataloader,
            text_features=text_features,
            use_adapter=use_adapter,
            device=device,
            target_names=label_names,
        )
        results[name] = acc

    if len(results) > 1:
        print("\nSummary:")
        for name, acc in results.items():
            print(f"  {name}: {acc:.4f}")


if __name__ == "__main__":
    main()
