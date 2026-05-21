#!/usr/bin/env python3
"""
Build the category map used by UniPath training.

The current UniPath objective only needs a cancer-category index map.
Cancer type is learned with direct supervised classification, and image/text
matching uses batch text-embedding self-similarity as soft labels.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def extract_category(item: dict) -> str:
    cat = str(item.get("category", "")).strip()
    if cat and cat.lower() not in ("unknown", "none", ""):
        return cat
    wsi_id = str(item.get("wsi_id", item.get("WSI_id", "unknown")))
    parts = wsi_id.split("-")
    if len(parts) >= 2 and parts[0].upper() == "TCGA":
        return f"TCGA-{parts[1].upper()}"
    return parts[0] if parts and parts[0] else "unknown"


def parse_args():
    parser = argparse.ArgumentParser(description="Build UniPath category_map.json")
    parser.add_argument("--json_path", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)
    parser.add_argument("--laplace", default=1.0, type=float, help="Deprecated no-op.")
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("Loading JSON: %s", args.json_path)
    with open(args.json_path, encoding="utf-8") as f:
        raw_data = json.load(f)

    categories: List[str] = []
    for item in raw_data:
        wsi_id = str(item.get("wsi_id", item.get("WSI_id", ""))).strip()
        image_path = str(item.get("image_path", "")).strip()
        caption = str(item.get("caption", "")).strip()
        if not (wsi_id or image_path) or not caption:
            continue
        categories.append(extract_category(item))

    if not categories:
        raise RuntimeError("No valid records found. Check JSON fields: wsi_id/WSI_id or image_path, and caption.")

    names = sorted(set(categories))
    category_map: Dict[str, int] = {name: idx for idx, name in enumerate(names)}

    with open(out_dir / "category_map.json", "w", encoding="utf-8") as f:
        json.dump(category_map, f, indent=2, ensure_ascii=False)

    meta = {
        "label": "cancer_type",
        "num_records": len(categories),
        "num_categories": len(category_map),
        "soft_label_mode": "batch_text_embedding_self_similarity",
        "category_supervision": "cross_entropy",
    }
    with open(out_dir / "category_config.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    # Keep the historical filename as a category-only compatibility alias so
    # old launch folders do not retain stale scene/object metadata.
    with open(out_dir / "correlation_config.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    for legacy_name in ("object_map.json", "alpha_object.pt", "alpha_scene.pt"):
        legacy_path = out_dir / legacy_name
        if legacy_path.exists():
            legacy_path.unlink()
            log.info("Removed legacy artefact: %s", legacy_path)

    log.info("Saved category_map.json to %s", out_dir)
    print("\nSummary")
    print(f"  Valid records : {len(categories)}")
    print(f"  Categories    : {len(category_map)}")


if __name__ == "__main__":
    main()
