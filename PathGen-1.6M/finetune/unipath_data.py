from __future__ import annotations

import json
import logging
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional
from pathlib import Path

import torch
from PIL import Image, ImageFile, PngImagePlugin
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

log = logging.getLogger(__name__)

# PathGen contains PNGs with large embedded iCCP profiles. Pillow's default
# metadata limit can reject those images even though the pixel data is valid.
PngImagePlugin.MAX_TEXT_CHUNK = max(PngImagePlugin.MAX_TEXT_CHUNK, 128 * 1024 * 1024)
PngImagePlugin.MAX_TEXT_MEMORY = max(PngImagePlugin.MAX_TEXT_MEMORY, 512 * 1024 * 1024)
ImageFile.LOAD_TRUNCATED_IMAGES = True
MAX_IMAGE_RETRIES = 10


def extract_category_from_item(item: dict) -> str:
    """Return category string, falling back to WSI project prefix."""
    cat = str(item.get("category", "")).strip()
    if cat and cat.lower() not in ("unknown", "none", ""):
        return cat
    wsi_id = str(item.get("wsi_id", item.get("WSI_id", "unknown")))
    parts = wsi_id.split("-")
    if len(parts) >= 2 and parts[0].upper() == "TCGA":
        return f"TCGA-{parts[1].upper()}"
    return parts[0]


def _resolve_image_path(item: dict, image_dir: str, json_dir: Path, wsi_id: str, pos: list) -> str:
    image_path = str(item.get("image_path", "")).strip()
    if image_path:
        path = Path(image_path).expanduser()
        if path.is_absolute():
            return str(path)

        image_dir_path = Path(image_dir) / path
        if image_dir_path.is_file():
            return str(image_dir_path)
        return str(json_dir / path)

    return os.path.join(image_dir, f"{wsi_id}_{pos[0]}_{pos[1]}.png")


def _load_valid_records(
    json_path: str,
    image_dir: str,
    category_map: Optional[Dict[str, int]],
    require_images: bool = True,
) -> List[dict]:
    with open(json_path, encoding="utf-8") as f:
        raw_data = json.load(f)

    json_dir = Path(json_path).resolve().parent
    records: List[dict] = []
    for idx, item in enumerate(raw_data):
        wsi_id = str(item.get("wsi_id", item.get("WSI_id", ""))).strip()
        image_path_field = str(item.get("image_path", "")).strip()
        if not wsi_id and image_path_field:
            wsi_id = str(item.get("id", f"generated_{idx}")).strip()
        pos = item.get("position", ["0", "0"])
        caption = str(item.get("caption", "")).strip()
        if not wsi_id or not caption:
            continue
        if not isinstance(pos, (list, tuple)) or len(pos) < 2:
            pos = [str(idx), "0"]

        cat_str = extract_category_from_item(item)
        if category_map is not None and cat_str not in category_map:
            continue

        image_path = _resolve_image_path(item, image_dir, json_dir, wsi_id, pos)
        if require_images and not os.path.isfile(image_path):
            continue

        records.append({
            "key": f"{wsi_id}_{pos[0]}_{pos[1]}",
            "image_path": image_path,
            "caption": caption,
            "category": cat_str,
            "cat_id": -1 if category_map is None else category_map[cat_str],
        })
    return records


def load_valid_records(
    json_path: str,
    image_dir: str,
    category_map: Optional[Dict[str, int]],
    require_images: bool = True,
) -> List[dict]:
    """Public wrapper used by evaluation scripts."""
    return _load_valid_records(json_path, image_dir, category_map, require_images=require_images)


def _subsample_records(records: List[dict], train_data_ratio: float, seed: int) -> List[dict]:
    if not (0.0 < train_data_ratio <= 1.0):
        raise ValueError(f"train_data_ratio must be in (0, 1], got {train_data_ratio}")
    if train_data_ratio >= 1.0 or len(records) == 0:
        return records

    keep_n = max(1, int(len(records) * train_data_ratio))
    rng = random.Random(seed)
    return rng.sample(records, keep_n)


def _open_rgb_image(image_path: str, fallback_size: int) -> Image.Image:
    try:
        return Image.open(image_path).convert("RGB")
    except Exception as exc:
        raise RuntimeError(f"Failed to open image: {image_path}") from exc


@dataclass
class PathologyUnderstandingRecord:
    key: str
    image_path: str
    caption: str
    category: str
    cat_id: int


class PathologyUnderstandingDataset(Dataset):
    """
    Loads pathology patches for stage-1 understanding training.

    Each item returns CLIP-normalised image pixels and the raw caption. The
    cat_id field is kept only for old caller compatibility and is -1 when no
    category_map is provided.
    """

    def __init__(
        self,
        json_path: str,
        image_dir: str,
        category_map: Optional[Dict[str, int]] = None,
        augment: bool = True,
        clip_image_size: int = 224,
        train_data_ratio: float = 1.0,
        seed: int = 42,
    ):
        all_records = _load_valid_records(json_path, image_dir, category_map)
        records = _subsample_records(all_records, train_data_ratio, seed)
        self.total_records = len(all_records)
        self.train_data_ratio = float(train_data_ratio)
        self.records = [PathologyUnderstandingRecord(**r) for r in records]

        self.clip_image_size = int(clip_image_size)
        self.transform = transforms.Compose([
            transforms.Resize(self.clip_image_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(self.clip_image_size),
            *(
                [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()]
                if augment else []
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.48145466, 0.4578275, 0.40821073],
                [0.26862954, 0.26130258, 0.27577711],
            ),
        ])

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        last_exc: Exception | None = None
        for offset in range(min(MAX_IMAGE_RETRIES, len(self.records))):
            record = self.records[(idx + offset) % len(self.records)]
            try:
                image = _open_rgb_image(record.image_path, self.clip_image_size)
                break
            except RuntimeError as exc:
                last_exc = exc
                if offset == 0:
                    log.warning("Skipping unreadable image: %s", record.image_path)
        else:
            raise RuntimeError(f"Failed to open {MAX_IMAGE_RETRIES} nearby images") from last_exc

        return {
            "pixel_values": self.transform(image),
            "caption": record.caption,
            "cat_id": torch.tensor(record.cat_id, dtype=torch.long),
        }


class PathologyJointDataset(Dataset):
    """
    Dataset for stage-2 joint understanding + diffusion training.

    It returns both CLIP-normalised pixels for the understanding branch and
    [-1, 1] pixels for VAE latent encoding.
    """

    def __init__(
        self,
        json_path: str,
        image_dir: str,
        category_map: Optional[Dict[str, int]] = None,
        clip_image_size: int = 224,
        vae_resolution: int = 512,
        augment: bool = True,
        train_data_ratio: float = 1.0,
        seed: int = 42,
    ):
        self.augment = augment
        all_records = _load_valid_records(json_path, image_dir, category_map)
        self.records = _subsample_records(all_records, train_data_ratio, seed)
        self.total_records = len(all_records)
        self.train_data_ratio = float(train_data_ratio)
        self.clip_image_size = int(clip_image_size)
        self.vae_resolution = int(vae_resolution)

        self.transform_clip = transforms.Compose([
            transforms.Resize(self.clip_image_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(self.clip_image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.48145466, 0.4578275, 0.40821073],
                [0.26862954, 0.26130258, 0.27577711],
            ),
        ])
        self.transform_vae = transforms.Compose([
            transforms.Resize(self.vae_resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(self.vae_resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        last_exc: Exception | None = None
        for offset in range(min(MAX_IMAGE_RETRIES, len(self.records))):
            record = self.records[(idx + offset) % len(self.records)]
            try:
                image = _open_rgb_image(record["image_path"], self.vae_resolution)
                break
            except RuntimeError as exc:
                last_exc = exc
                if offset == 0:
                    log.warning("Skipping unreadable image: %s", record["image_path"])
        else:
            raise RuntimeError(f"Failed to open {MAX_IMAGE_RETRIES} nearby images") from last_exc

        if self.augment:
            if random.random() < 0.5:
                image = TF.hflip(image)
            if random.random() < 0.5:
                image = TF.vflip(image)
        return {
            "pixel_values_clip": self.transform_clip(image),
            "pixel_values_vae": self.transform_vae(image),
            "caption": record["caption"],
            "cat_id": torch.tensor(record["cat_id"], dtype=torch.long),
        }


TCGA_DESCRIPTIONS: Dict[str, str] = {
    "TCGA-BLCA": "bladder urothelial carcinoma",
    "TCGA-BRCA": "breast invasive carcinoma",
    "TCGA-COAD": "colon adenocarcinoma",
    "TCGA-HNSC": "head and neck squamous cell carcinoma",
    "TCGA-KIRC": "kidney renal clear cell carcinoma",
    "TCGA-KIRP": "kidney renal papillary cell carcinoma",
    "TCGA-LGG": "brain lower grade glioma",
    "TCGA-LIHC": "liver hepatocellular carcinoma",
    "TCGA-LUAD": "lung adenocarcinoma",
    "TCGA-LUSC": "lung squamous cell carcinoma",
    "TCGA-PAAD": "pancreatic adenocarcinoma",
    "TCGA-PRAD": "prostate adenocarcinoma",
    "TCGA-READ": "rectum adenocarcinoma",
    "TCGA-SARC": "sarcoma",
    "TCGA-SKCM": "skin cutaneous melanoma",
    "TCGA-STAD": "stomach adenocarcinoma",
    "TCGA-TGCT": "testicular germ cell tumor",
    "TCGA-THCA": "thyroid carcinoma",
    "TCGA-UCEC": "uterine corpus endometrial carcinoma",
    "TCGA-BH": "breast invasive carcinoma TCGA-BRCA",
    "TCGA-A8": "breast invasive carcinoma TCGA-BRCA",
    "TCGA-DU": "glioblastoma multiforme TCGA-GBM",
    "TCGA-06": "glioblastoma multiforme TCGA-GBM",
    "TCGA-CM": "colon adenocarcinoma TCGA-COAD",
    "TCGA-AA": "colon adenocarcinoma TCGA-COAD",
    "TCGA-CK": "colon adenocarcinoma TCGA-COAD",
    "TCGA-F4": "rectal adenocarcinoma TCGA-READ",
    "TCGA-DJ": "thyroid carcinoma TCGA-THCA",
    "TCGA-EL": "thyroid carcinoma TCGA-THCA",
    "TCGA-HC": "prostate adenocarcinoma TCGA-PRAD",
    "TCGA-EJ": "prostate adenocarcinoma TCGA-PRAD",
    "TCGA-F7": "head and neck squamous cell carcinoma TCGA-HNSC",
    "TCGA-CV": "head and neck squamous cell carcinoma TCGA-HNSC",
    "TCGA-E2": "breast invasive carcinoma TCGA-BRCA",
    # A few records in PathGen-1.6M are missing the explicit category field and
    # fall back to the second TCGA barcode component rather than the project id.
    "TCGA-5P": "kidney chromophobe renal cell carcinoma TCGA-KICH",
    "TCGA-CG": "stomach adenocarcinoma TCGA-STAD",
    "TCGA-EM": "thyroid carcinoma TCGA-THCA",
    "TCGA-merge13": "mixed rare TCGA cancer cohort",
}


def category_to_description(cat_str: str) -> str:
    """Map category string to a human-readable pathology description for CLIP."""
    if cat_str in TCGA_DESCRIPTIONS:
        return f"histopathology image of {TCGA_DESCRIPTIONS[cat_str]}"
    clean = cat_str.replace("-", " ").replace("_", " ").lower()
    return f"histopathology image of {clean} tissue"
