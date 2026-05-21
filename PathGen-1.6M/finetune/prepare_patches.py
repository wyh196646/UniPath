#!/usr/bin/env python3
"""
Pre-extract patches from WSI files and save them as PNG images.
Run this script BEFORE fine-tuning to avoid slow on-the-fly extraction.

Usage:
    python prepare_patches.py \
        --json_path PathGen-1.6M.json \
        --wsi_dir /path/to/svs_files \
        --output_dir ./patches \
        --patch_size 672 \
        --num_workers 8
"""

import os
import json
import argparse
import logging
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

from PIL import Image

try:
    import openslide
    HAS_OPENSLIDE = True
except ImportError:
    HAS_OPENSLIDE = False
    print("WARNING: openslide-python not installed. Install with: pip install openslide-python")


def extract_one(args_tuple):
    """Worker function for parallel patch extraction."""
    item, wsi_dir, output_dir, patch_size = args_tuple

    wsi_id = item.get("wsi_id", item.get("WSI_id", ""))
    pos = item["position"]
    x, y = int(pos[0]), int(pos[1])
    caption = item["caption"]

    # Output paths
    img_name = f"{wsi_id}_{pos[0]}_{pos[1]}.png"
    txt_name = f"{wsi_id}_{pos[0]}_{pos[1]}.txt"
    img_path = os.path.join(output_dir, img_name)
    txt_path = os.path.join(output_dir, txt_name)

    # Skip if already extracted
    if os.path.exists(img_path) and os.path.exists(txt_path):
        return "skipped", wsi_id, pos

    # Find the WSI file (try both .svs and other common formats)
    wsi_path = None
    for ext in [".svs", ".ndpi", ".tiff", ".tif", ".scn", ".mrxs"]:
        candidate = os.path.join(wsi_dir, f"{wsi_id}{ext}")
        if os.path.exists(candidate):
            wsi_path = candidate
            break

    if wsi_path is None:
        return "missing", wsi_id, pos

    try:
        slide = openslide.OpenSlide(wsi_path)
        patch = slide.read_region((x, y), 0, (patch_size, patch_size))
        patch = patch.convert("RGB")
        slide.close()

        patch.save(img_path)
        with open(txt_path, "w") as f:
            f.write(caption)
        return "ok", wsi_id, pos

    except Exception as e:
        return f"error:{e}", wsi_id, pos


def main():
    parser = argparse.ArgumentParser(description="Pre-extract WSI patches from PathGen JSON")
    parser.add_argument("--json_path", required=True, help="Path to PathGen JSON file")
    parser.add_argument("--wsi_dir", required=True, help="Directory containing .svs WSI files")
    parser.add_argument("--output_dir", required=True, help="Output directory for extracted patches")
    parser.add_argument("--patch_size", type=int, default=672, help="Patch size in pixels")
    parser.add_argument("--num_workers", type=int, default=8, help="Parallel workers")
    parser.add_argument("--max_samples", type=int, default=None, help="Limit number of samples (for testing)")
    args = parser.parse_args()

    if not HAS_OPENSLIDE:
        raise RuntimeError("openslide-python is required. Run: pip install openslide-python")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    with open(args.json_path) as f:
        data = json.load(f)

    if args.max_samples:
        data = data[: args.max_samples]

    os.makedirs(args.output_dir, exist_ok=True)
    logging.info(f"Processing {len(data)} items -> {args.output_dir}")

    tasks = [(item, args.wsi_dir, args.output_dir, args.patch_size) for item in data]

    counts = {"ok": 0, "skipped": 0, "missing": 0, "error": 0}
    with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
        futures = {executor.submit(extract_one, t): t for t in tasks}
        for i, future in enumerate(as_completed(futures), 1):
            status, wsi_id, pos = future.result()
            if status == "ok":
                counts["ok"] += 1
            elif status == "skipped":
                counts["skipped"] += 1
            elif status == "missing":
                counts["missing"] += 1
                logging.warning(f"WSI not found: {wsi_id}")
            else:
                counts["error"] += 1
                logging.warning(f"Error for {wsi_id} @ {pos}: {status}")

            if i % 1000 == 0:
                logging.info(f"Progress: {i}/{len(data)} | {counts}")

    logging.info(f"Done. Results: {counts}")


if __name__ == "__main__":
    main()
