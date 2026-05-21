#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Batch infer morphology_evidence and diagnosis from pathology captions
using Qwen3 + vLLM multi-GPU inference, then write results back to the
original JSON/JSONL file safely.

Supported input:
1) JSON list:
[
  {"wsi_id": "...", "caption": "..."},
  ...
]

2) JSON dict containing a list under common keys:
{
  "data": [
    {"wsi_id": "...", "captioning": "..."}
  ]
}

3) JSONL:
{"wsi_id": "...", "caption": "..."}
{"wsi_id": "...", "caption": "..."}
"""

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

try:
    from vllm.sampling_params import GuidedDecodingParams
    HAS_GUIDED_DECODING = True
except Exception:
    GuidedDecodingParams = None
    HAS_GUIDED_DECODING = False


OUTPUT_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "morphology_evidence": {
            "type": "string",
            "description": "Morphological evidence extracted from the caption."
        },
        "diagnosis": {
            "type": "string",
            "description": "Diagnostic impression suggested by the caption."
        }
    },
    "required": ["morphology_evidence", "diagnosis"],
    "additionalProperties": False
}


SYSTEM_PROMPT = """You are a pathology text extraction assistant.

Your task is to read a pathology image caption and return exactly two fields:
1. morphology_evidence: concise morphology evidence explicitly supported by the caption.
2. diagnosis: concise diagnostic impression suggested by the caption.

Rules:
- Use only the information in the caption.
- Do not add unsupported facts.
- Do not mention molecular tests unless the caption mentions them.
- If the caption is insufficient, say that evidence is insufficient.
- The diagnosis should be cautious, e.g. "Findings are suggestive of ...", not a definitive clinical diagnosis.
- Return valid JSON only.
"""


USER_TEMPLATE = """Caption:
{caption}

Return JSON with this exact schema:
{{
  "morphology_evidence": "...",
  "diagnosis": "..."
}}
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        required=True,
        help="Path to input JSON or JSONL file."
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-8B",
        help="HF model name or local model path, e.g. Qwen/Qwen3-8B."
    )
    parser.add_argument(
        "--caption-fields",
        nargs="+",
        default=["caption", "captioning"],
        help="Candidate caption field names. The first existing one will be used."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Number of samples per vLLM generate batch."
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=None,
        help="Number of GPUs for tensor parallel. Default: all visible GPUs."
    )
    parser.add_argument(
        "--pipeline-parallel-size",
        type=int,
        default=1,
        help="Pipeline parallel size. Usually 1 for single-node multi-GPU."
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=4096,
        help="Maximum model context length used by vLLM."
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.90,
        help="vLLM GPU memory utilization."
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Max new tokens for each output."
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Use 0.0 for deterministic extraction."
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="Top-p sampling."
    )
    parser.add_argument(
        "--overwrite-existing",
        action="store_true",
        help="Re-infer entries even if morphology_evidence and diagnosis already exist."
    )
    parser.add_argument(
        "--backup",
        action="store_true",
        default=True,
        help="Create .bak file before replacing original. Default: true."
    )
    parser.add_argument(
        "--no-backup",
        action="store_false",
        dest="backup",
        help="Do not create .bak file."
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=500,
        help="Write checkpoint every N processed records."
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass trust_remote_code=True when loading tokenizer/model if needed."
    )
    return parser.parse_args()


def detect_num_gpus() -> int:
    try:
        import torch
        n = torch.cuda.device_count()
        return max(n, 1)
    except Exception:
        return 1


def load_json_or_jsonl(path: Path) -> Tuple[Any, List[Dict[str, Any]], str, Optional[str]]:
    """
    Returns:
      root: original JSON object or list; for JSONL root is list
      records: list of mutable dict records
      file_type: "json" or "jsonl"
      list_key: if root is dict containing records list, key name; otherwise None
    """
    suffix = path.suffix.lower()

    if suffix == ".jsonl":
        records = []
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"Invalid JSONL at line {line_no}: {e}") from e
                if not isinstance(obj, dict):
                    raise ValueError(f"JSONL line {line_no} is not an object.")
                records.append(obj)
        return records, records, "jsonl", None

    with path.open("r", encoding="utf-8") as f:
        root = json.load(f)

    if isinstance(root, list):
        records = root
        if not all(isinstance(x, dict) for x in records):
            raise ValueError("JSON root is a list, but not all elements are objects.")
        return root, records, "json", None

    if isinstance(root, dict):
        candidate_keys = ["data", "items", "records", "annotations", "samples"]
        for key in candidate_keys:
            if key in root and isinstance(root[key], list):
                records = root[key]
                if not all(isinstance(x, dict) for x in records):
                    raise ValueError(f"root['{key}'] is a list, but not all elements are objects.")
                return root, records, "json", key

        # Single object case
        return root, [root], "json", None

    raise ValueError("Unsupported JSON structure. Expected list, dict, or JSONL.")


def save_json_or_jsonl(
    path: Path,
    root: Any,
    records: List[Dict[str, Any]],
    file_type: str,
    list_key: Optional[str],
    backup: bool = True,
) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")

    if file_type == "jsonl":
        with tmp_path.open("w", encoding="utf-8") as f:
            for obj in records:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    else:
        if isinstance(root, dict) and list_key is not None:
            root[list_key] = records
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(root, f, ensure_ascii=False, indent=2)

    if backup:
        backup_path = path.with_suffix(path.suffix + ".bak")
        if not backup_path.exists():
            shutil.copy2(path, backup_path)

    os.replace(tmp_path, path)


def find_caption(item: Dict[str, Any], caption_fields: List[str]) -> Tuple[Optional[str], Optional[str]]:
    for field in caption_fields:
        value = item.get(field)
        if isinstance(value, str) and value.strip():
            return field, value.strip()
    return None, None


def should_process(item: Dict[str, Any], overwrite_existing: bool) -> bool:
    if overwrite_existing:
        return True
    return not (
        isinstance(item.get("morphology_evidence"), str)
        and item.get("morphology_evidence", "").strip()
        and isinstance(item.get("diagnosis"), str)
        and item.get("diagnosis", "").strip()
    )


def build_prompt(tokenizer: AutoTokenizer, caption: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(caption=caption)}
    ]

    # Qwen3 supports enable_thinking=False in recent chat templates.
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def clean_model_text(text: str) -> str:
    text = text.strip()

    # Remove possible Qwen thinking block if any.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    # Remove markdown fences if model produced them.
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_output(text: str) -> Dict[str, str]:
    text = clean_model_text(text)

    try:
        obj = json.loads(text)
    except Exception:
        # Fallback: extract first JSON object.
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not m:
            raise ValueError(f"No JSON object found in output: {text[:300]}")
        obj = json.loads(m.group(0))

    morphology_evidence = obj.get("morphology_evidence", "")
    diagnosis = obj.get("diagnosis", "")

    if not isinstance(morphology_evidence, str):
        morphology_evidence = str(morphology_evidence)
    if not isinstance(diagnosis, str):
        diagnosis = str(diagnosis)

    return {
        "morphology_evidence": morphology_evidence.strip(),
        "diagnosis": diagnosis.strip(),
    }


def make_sampling_params(args: argparse.Namespace) -> SamplingParams:
    guided_decoding = None

    if HAS_GUIDED_DECODING:
        try:
            guided_decoding = GuidedDecodingParams(json=OUTPUT_JSON_SCHEMA)
        except Exception:
            guided_decoding = None

    kwargs = dict(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )

    if guided_decoding is not None:
        kwargs["guided_decoding"] = guided_decoding

    return SamplingParams(**kwargs)


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    tp_size = args.tensor_parallel_size or detect_num_gpus()

    root, records, file_type, list_key = load_json_or_jsonl(input_path)
    print(f"Loaded {len(records)} records from {input_path}")
    print(f"Using model: {args.model}")
    print(f"tensor_parallel_size={tp_size}, pipeline_parallel_size={args.pipeline_parallel_size}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
    )

    llm = LLM(
        model=args.model,
        tensor_parallel_size=tp_size,
        pipeline_parallel_size=args.pipeline_parallel_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=args.trust_remote_code,
    )

    sampling_params = make_sampling_params(args)

    error_log_path = input_path.with_suffix(input_path.suffix + ".errors.jsonl")
    processed_since_checkpoint = 0

    pending_indices = []
    for idx, item in enumerate(records):
        if should_process(item, args.overwrite_existing):
            pending_indices.append(idx)

    print(f"Need processing: {len(pending_indices)} records")

    for start in tqdm(range(0, len(pending_indices), args.batch_size), desc="Infer"):
        batch_indices = pending_indices[start:start + args.batch_size]

        prompts = []
        valid_indices = []

        for idx in batch_indices:
            item = records[idx]
            caption_field, caption = find_caption(item, args.caption_fields)

            if caption is None:
                item["morphology_evidence"] = ""
                item["diagnosis"] = "Insufficient caption text for diagnostic impression."
                with error_log_path.open("a", encoding="utf-8") as ef:
                    ef.write(json.dumps({
                        "index": idx,
                        "error": "missing_caption",
                        "available_keys": list(item.keys())
                    }, ensure_ascii=False) + "\n")
                continue

            prompt = build_prompt(tokenizer, caption)
            prompts.append(prompt)
            valid_indices.append(idx)

        if not prompts:
            continue

        outputs = llm.generate(prompts, sampling_params)

        for idx, out in zip(valid_indices, outputs):
            raw_text = out.outputs[0].text if out.outputs else ""
            try:
                parsed = parse_output(raw_text)
                records[idx]["morphology_evidence"] = parsed["morphology_evidence"]
                records[idx]["diagnosis"] = parsed["diagnosis"]
            except Exception as e:
                # Keep two target fields so downstream schema stays consistent.
                records[idx]["morphology_evidence"] = ""
                records[idx]["diagnosis"] = "Parsing failed; manual review required."

                with error_log_path.open("a", encoding="utf-8") as ef:
                    ef.write(json.dumps({
                        "index": idx,
                        "error": repr(e),
                        "raw_output": raw_text[:2000],
                        "wsi_id": records[idx].get("wsi_id"),
                        "file_id": records[idx].get("file_id"),
                    }, ensure_ascii=False) + "\n")

        processed_since_checkpoint += len(batch_indices)

        if processed_since_checkpoint >= args.checkpoint_every:
            ckpt_path = input_path.with_suffix(input_path.suffix + ".ckpt")
            save_json_or_jsonl(
                ckpt_path,
                root,
                records,
                file_type,
                list_key,
                backup=False,
            )
            processed_since_checkpoint = 0

    save_json_or_jsonl(
        input_path,
        root,
        records,
        file_type,
        list_key,
        backup=args.backup,
    )

    print(f"Done. Results written back to: {input_path}")
    if error_log_path.exists():
        print(f"Some records need review. Error log: {error_log_path}")


if __name__ == "__main__":
    main()
