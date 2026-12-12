#!/usr/bin/env python3
"""
Step 1: dense captioning (Qwen3.5-27B).

The proposer in Step 2 is text-only, so these captions are its only view of the image. For
each sample we produce TWO captions:
  - region_caption : two paragraphs about the question region (image with the red box), built
                     from TWO separate generations:
                       para 1 (attributes) : the object(s) named in the question + their
                                             attributes (color, material, shape, count, ...).
                       para 2 (relations)  : the spatial / actional relations between those
                                             objects and every other object in the whole image.
                     (The relations get their own generation so the model isn't split between
                     "describe attributes" and "describe relations" in one shot.)
  - global_caption : two paragraphs over the WHOLE image -- para 1 exhaustively names visible
                     objects, para 2 gives their attributes -- so the proposer knows what is
                     actually present and does not treat an object as "absent" merely because
                     it lies outside the region.

The global caption prefers the clean `original_images` (no red box); if one is not on disk it
falls back to the boxed `images`.

Env:
  INPUT_FILE          output of prepare_questions.py
  OUTPUT_FILE         the same rows plus the caption columns; also the resume checkpoint
  IMAGE_DIR           directory the `images` column is relative to (images with the red box)
  ORIGINAL_IMAGE_DIR  directory the `original_images` column is relative to (clean images)
  MODEL_NAME          default Qwen/Qwen3.5-27B
  TP_SIZE, BATCH_SIZE, MAX_NUM_SEQS, MAX_MODEL_LEN, GPU_MEMORY_UTILIZATION, MIN_PIXELS,
  MAX_PIXELS, CAPTION_MAX_TOKENS, GLOBAL_CAPTION_MAX_TOKENS, ENABLE_THINKING, FLUSH_EVERY
  MAX_ROWS            debug: caption only the first N rows
"""
from pathlib import Path
import os
import json
import ast

import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

from common import atomic_write_parquet, env_flag, load_image_rgb, require_env, strip_think


# ==============================================================================
# Paths
# ==============================================================================

INPUT_FILE = Path(require_env("INPUT_FILE"))
OUTPUT_FILE = Path(require_env("OUTPUT_FILE"))
IMAGE_DIR = Path(require_env("IMAGE_DIR"))
ORIGINAL_IMAGE_DIR = Path(require_env("ORIGINAL_IMAGE_DIR"))


# ==============================================================================
# Runtime config
# ==============================================================================

MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen/Qwen3.5-27B")
# Model family controls image plumbing (Qwen uses min/max_pixels; Gemma etc. do not).
MODEL_FAMILY = os.environ.get("MODEL_FAMILY", "").strip().lower()
if not MODEL_FAMILY:
    _ml = MODEL_NAME.lower()
    MODEL_FAMILY = "qwen" if "qwen" in _ml else ("gemma" if "gemma" in _ml else "other")
TP_SIZE = int(os.environ.get("TP_SIZE", "1"))
# vLLM's custom all-reduce crashed on our multi-GPU hosts with tensor parallelism; NCCL is the
# safe default for TP_SIZE > 1.
DISABLE_CUSTOM_ALL_REDUCE = env_flag("DISABLE_CUSTOM_ALL_REDUCE", "1")
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "64"))
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "8192"))
MAX_NUM_SEQS = int(os.environ.get("MAX_NUM_SEQS", str(BATCH_SIZE)))
GPU_MEMORY_UTILIZATION = float(os.environ.get("GPU_MEMORY_UTILIZATION", "0.85"))

MIN_PIXELS = int(os.environ.get("MIN_PIXELS", str(28 * 28)))
MAX_PIXELS = int(os.environ.get("MAX_PIXELS", str(1024 * 28 * 28)))

CAPTION_MAX_TOKENS = int(os.environ.get("CAPTION_MAX_TOKENS", "512"))
GLOBAL_CAPTION_MAX_TOKENS = int(os.environ.get("GLOBAL_CAPTION_MAX_TOKENS", "512"))

# Captioning is a plain description task -- keep it non-reasoning. Thinking models (e.g.
# Qwen3.5) default to emitting <think>...</think>, which would eat the token budget and pollute
# the caption, so default OFF. Only the qwen chat template honours enable_thinking; for other
# families it is not passed.
ENABLE_THINKING = env_flag("ENABLE_THINKING", "0")

# Quick debugging: export MAX_ROWS=300
MAX_ROWS = os.environ.get("MAX_ROWS", None)
MAX_ROWS = int(MAX_ROWS) if MAX_ROWS else None


# ==============================================================================
# Prompts
# ==============================================================================
# The regional caption is built from two SEPARATE generations (attributes, then relations) so
# the model can commit fully to one job at a time; the two paragraphs are concatenated into
# region_caption. See process_one_file().

# Regional paragraph 1: the object(s) named in the question and their detailed attributes.
REGIONAL_ATTR_SYSTEM_PROMPT = """You are an expert visual scene describer.

You are given an image that optionally contains a red bounding box, a question about the
region inside the red box (or about the whole scene when there is no bounding box), and the
correct answer to that question. If a bounding box is present, it helps you locate the part of
the image the question is about.

Your task: focus on the object(s) mentioned in the user question. Write a single,
information-dense paragraph describing each of those objects and their attributes: color,
material, shape, count, size, orientation, visible text, visible attachments, condition, and any
other special features that are clearly visible.

If the red bounding box is present and contains objects beyond those mentioned in the question,
also describe those additional objects with their attributes.

Guidelines:
1. Describe only what is actually visible. Do not invent, assume, or guess.
2. Do not mention the red box, the question, the answer, or these instructions.
3. Output a single paragraph of caption text only."""

# Regional paragraph 2: the spatial / actional relations between the question object(s) and all
# the other objects in the whole image (its own dedicated generation).
REGIONAL_REL_SYSTEM_PROMPT = """You are an expert visual scene describer.

You are given an image that optionally contains a red bounding box, a question about the
region inside the red box (or about the whole scene when there is no bounding box), and the
correct answer to that question. If a bounding box is present, it helps you locate the part of
the image the question is about.

Your task: focus on the object(s) mentioned in the user question, and write a single,
information-dense paragraph describing the spatial and actional relations between each of those
objects and the OTHER objects in the whole image (e.g. above / below / left of / right of / in
front of / behind / on / inside / next to, as well as holding, carrying, riding, facing,
attached to, connected to, etc.). Name the other objects involved in each relation.

Guidelines:
1. Describe only relations that are actually visible. Do not invent, assume, or guess.
2. Do not mention the red box, the question, the answer, or these instructions.
3. All spatial relationships (e.g. above / below / left of / right of / in front of / behind /
   on / inside / next to) are defined from the viewer's perspective, where 'front' means closer
   to the viewer and 'back' means farther from the viewer.
4. Output a single paragraph of caption text only."""

# Global caption: two paragraphs -- para 1 exhaustively names objects, para 2 gives attributes.
GLOBAL_CAPTION_SYSTEM_PROMPT = """You are an expert at giving a broad overview of an image.

You are given an image. Write a GLOBAL description of the WHOLE scene in exactly TWO paragraphs,
separated by a blank line.

Paragraph 1 (objects): Exhaustively name the distinct visible objects in the scene (people,
animals, vehicles, buildings, doors, windows, signs, furniture, plants, etc.), including small
or background ones. Name as many objects as possible. Do NOT describe attributes here.

Paragraph 2 (attributes): For the objects named in paragraph 1, describe their attributes when
clearly visible: color, material, shape, count, size, orientation, visible text, visible
attachments, and other special features.

Guidelines:
1. Describe only what is actually visible; do not invent, assume, or guess.
2. Try to cover as many objects as possible in Paragraph 1.
3. Try to cover as many attributes for each object as possible in Paragraph 2.
4. When objects are repeated or grouped (e.g. a group of people, many animals, some buildings), describe the attributes for
   EACH of them in Paragraph 2.
5. Output only the two paragraphs of caption text, separated by a blank line."""

# ==============================================================================
# Utilities (image resolution)
# ==============================================================================

def ensure_list(x):
    if x is None:
        return []
    if isinstance(x, float) and pd.isna(x):
        return []
    if isinstance(x, np.ndarray):
        x = x.tolist()
    if isinstance(x, tuple):
        x = list(x)
    if isinstance(x, list):
        out = []
        for item in x:
            if item is None:
                continue
            if isinstance(item, float) and pd.isna(item):
                continue
            out.append(str(item))
        return out
    if isinstance(x, str):
        s = x.strip()
        if not s or s.lower() in {"nan", "none", "null"}:
            return []
        try:
            return ensure_list(json.loads(s))
        except Exception:
            pass
        try:
            return ensure_list(ast.literal_eval(s))
        except Exception:
            pass
        return [s]
    return [str(x)]


def first_image_ref(x):
    items = ensure_list(x)
    return str(items[0]) if items else None


def resolve_image_path(image_ref, base_dir: Path):
    if image_ref is None:
        return None
    image_ref = str(image_ref).strip()
    if not image_ref:
        return None
    p = Path(image_ref)
    if not p.is_absolute():
        p = base_dir / p
    return p if p.exists() else None


def resolve_region_image_path(row):
    """Boxed image (with the red bounding box) for the regional caption."""
    ref = first_image_ref(row.get("images", None))
    return resolve_image_path(ref, IMAGE_DIR), (str(ref) if ref else ""), "boxed"


def resolve_global_image_path(row):
    """Prefer the clean original image; fall back to the boxed image when the
    originals are not on disk."""
    orig_ref = first_image_ref(row.get("original_images", None))
    p = resolve_image_path(orig_ref, ORIGINAL_IMAGE_DIR)
    if p is not None:
        return p, str(orig_ref), "original"
    box_ref = first_image_ref(row.get("images", None))
    p = resolve_image_path(box_ref, IMAGE_DIR)
    if p is not None:
        return p, (str(box_ref) if box_ref else ""), "boxed_fallback"
    return None, (str(orig_ref) if orig_ref else ""), "missing"


def build_user_text(question: str, answer: str) -> str:
    return (
        f"Question: {question}\n"
        f"Correct answer: {answer}\n\n"
        "Write the caption now."
    )


def build_global_user_text() -> str:
    return "Describe the whole image now, covering all visible objects."


def build_prompt(processor, image_path: Path, system_prompt: str, user_text: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(image_path)},
                {"type": "text", "text": user_text},
            ],
        },
    ]
    # enable_thinking is a qwen chat-template kwarg; other families reject/ignore it.
    tmpl_kwargs = {"enable_thinking": ENABLE_THINKING} if MODEL_FAMILY == "qwen" else {}
    return processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **tmpl_kwargs
    )


# ==============================================================================
# One captioning pass
# ==============================================================================

FLUSH_EVERY = int(os.environ.get("FLUSH_EVERY", "1000"))

CAPTION_COLUMNS = [
    "region_attr_caption", "region_attr_status",
    "region_rel_caption", "region_rel_status",
    "region_caption", "caption_status", "caption_image_path",
    "global_caption", "global_caption_status", "global_image_path", "global_image_source",
]


def ensure_caption_columns(df):
    for col in CAPTION_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df[CAPTION_COLUMNS] = df[CAPTION_COLUMNS].fillna("").astype(str)
    return df


def run_caption_pass_resumable(df, todo_idx, llm, processor, sampling_params, system_prompt,
                               user_text_fn, image_select_fn, cap_col, status_col,
                               imgpath_col, src_col, output_path, label):
    """Caption only the rows in todo_idx, in place, flushing the full df to output_path
    every FLUSH_EVERY processed rows so the run can resume after a crash."""
    processed = 0
    for start in tqdm(range(0, len(todo_idx), BATCH_SIZE), desc=label):
        chunk = todo_idx[start:start + BATCH_SIZE]
        batch_inputs, batch_meta = [], []

        for ridx in chunk:
            row = df.iloc[ridx]
            image_path, ref_str, source = image_select_fn(row)
            if src_col:
                df.at[ridx, src_col] = source
            if image_path is None:
                df.at[ridx, status_col] = "image_missing"
                df.at[ridx, imgpath_col] = ref_str
                continue
            try:
                image = load_image_rgb(image_path)
            except Exception as e:
                print(f"\nFailed to load image: {image_path} | {repr(e)}")
                df.at[ridx, status_col] = "image_load_failed"
                df.at[ridx, imgpath_col] = str(image_path)
                continue
            df.at[ridx, imgpath_col] = str(image_path)
            prompt = build_prompt(processor, image_path, system_prompt, user_text_fn(row))
            batch_inputs.append({"prompt": prompt, "multi_modal_data": {"image": image}})
            batch_meta.append(ridx)

        if batch_inputs:
            outputs = llm.generate(batch_inputs, sampling_params=sampling_params, use_tqdm=False)
            for ridx, out in zip(batch_meta, outputs):
                text = strip_think(out.outputs[0].text.strip())
                df.at[ridx, cap_col] = text
                df.at[ridx, status_col] = "ok" if text else "empty_caption"

        processed += len(chunk)
        if processed >= FLUSH_EVERY:
            atomic_write_parquet(df, output_path)
            processed = 0

    atomic_write_parquet(df, output_path)


# ==============================================================================
# Main processing
# ==============================================================================

def process_one_file(input_path, llm, processor, region_sampling_params, global_sampling_params):
    output_path = OUTPUT_FILE

    # Resume from the checkpoint if it exists; otherwise start from the input parquet.
    if output_path.exists():
        print(f"\nResuming from checkpoint: {output_path}")
        df = pd.read_parquet(output_path)
    else:
        print(f"\nReading: {input_path}")
        df = pd.read_parquet(input_path)
        if MAX_ROWS is not None:
            df = df.head(MAX_ROWS).copy()
    df = df.reset_index(drop=True)
    df = ensure_caption_columns(df)
    n = len(df)
    print(f"Rows: {n} | output: {output_path} | FLUSH_EVERY={FLUSH_EVERY}")

    # user text is identical for both regional passes (the question locates the focus objects).
    region_user_text_fn = lambda row: build_user_text(
        str(row.get("orig_question_body", "") or ""),
        str(row.get("orig_answer_text", "") or ""),
    )

    # Pass 1a: regional ATTRIBUTES (boxed image). Focus object(s) + their attributes.
    todo_attr = [i for i in range(n) if df.at[i, "region_attr_status"] == ""]
    print(f"Regional-attr pass: {len(todo_attr)} to do, {n - len(todo_attr)} already done")
    run_caption_pass_resumable(
        df, todo_attr, llm, processor, region_sampling_params,
        system_prompt=REGIONAL_ATTR_SYSTEM_PROMPT,
        user_text_fn=region_user_text_fn,
        image_select_fn=resolve_region_image_path,
        cap_col="region_attr_caption", status_col="region_attr_status",
        imgpath_col="caption_image_path", src_col=None,
        output_path=output_path, label=f"RegionAttr {input_path.name}",
    )

    # Pass 1b: regional RELATIONS (boxed image). Focus object(s) vs. all other objects.
    todo_rel = [i for i in range(n) if df.at[i, "region_rel_status"] == ""]
    print(f"Regional-rel pass: {len(todo_rel)} to do, {n - len(todo_rel)} already done")
    run_caption_pass_resumable(
        df, todo_rel, llm, processor, region_sampling_params,
        system_prompt=REGIONAL_REL_SYSTEM_PROMPT,
        user_text_fn=region_user_text_fn,
        image_select_fn=resolve_region_image_path,
        cap_col="region_rel_caption", status_col="region_rel_status",
        imgpath_col="caption_image_path", src_col=None,
        output_path=output_path, label=f"RegionRel {input_path.name}",
    )

    # Combine the two regional paragraphs into region_caption (attributes, then relations).
    for i in range(n):
        parts = [str(df.at[i, "region_attr_caption"]).strip(),
                 str(df.at[i, "region_rel_caption"]).strip()]
        df.at[i, "region_caption"] = "\n\n".join(p for p in parts if p)
        astat, rstat = df.at[i, "region_attr_status"], df.at[i, "region_rel_status"]
        df.at[i, "caption_status"] = "ok" if (astat == "ok" and rstat == "ok") else f"attr:{astat}|rel:{rstat}"

    # Pass 2: global caption (original image preferred, boxed fallback).
    todo_global = [i for i in range(n) if df.at[i, "global_caption_status"] == ""]
    print(f"Global pass: {len(todo_global)} to do, {n - len(todo_global)} already done")
    run_caption_pass_resumable(
        df, todo_global, llm, processor, global_sampling_params,
        system_prompt=GLOBAL_CAPTION_SYSTEM_PROMPT,
        user_text_fn=lambda row: build_global_user_text(),
        image_select_fn=resolve_global_image_path,
        cap_col="global_caption", status_col="global_caption_status",
        imgpath_col="global_image_path", src_col="global_image_source",
        output_path=output_path, label=f"Global {input_path.name}",
    )

    atomic_write_parquet(df, output_path)
    print("\nDone.")
    print(f"Rows: {n}")
    print("Regional-attr status counts:")
    for k, v in df["region_attr_status"].value_counts(dropna=False).to_dict().items():
        print(f"  {k}: {v}")
    print("Regional-rel status counts:")
    for k, v in df["region_rel_status"].value_counts(dropna=False).to_dict().items():
        print(f"  {k}: {v}")
    print("Regional (combined) status counts:")
    for k, v in df["caption_status"].value_counts(dropna=False).to_dict().items():
        print(f"  {k}: {v}")
    print("Global status counts:")
    for k, v in df["global_caption_status"].value_counts(dropna=False).to_dict().items():
        print(f"  {k}: {v}")
    print("Global image source counts:")
    for k, v in df["global_image_source"].value_counts(dropna=False).to_dict().items():
        print(f"  {k}: {v}")


def main():
    print(f"INPUT_FILE: {INPUT_FILE}")
    print(f"OUTPUT_FILE: {OUTPUT_FILE}")
    print(f"IMAGE_DIR: {IMAGE_DIR}")
    print(f"ORIGINAL_IMAGE_DIR: {ORIGINAL_IMAGE_DIR}")
    print(f"MODEL_NAME: {MODEL_NAME}")
    print(f"MODEL_FAMILY: {MODEL_FAMILY}")
    print(f"ENABLE_THINKING: {ENABLE_THINKING}")
    print(f"TP_SIZE: {TP_SIZE}")
    print(f"BATCH_SIZE: {BATCH_SIZE}")
    print(f"MAX_MODEL_LEN: {MAX_MODEL_LEN}")
    print(f"GPU_MEMORY_UTILIZATION: {GPU_MEMORY_UTILIZATION}")
    print(f"CAPTION_MAX_TOKENS: {CAPTION_MAX_TOKENS}")
    print(f"GLOBAL_CAPTION_MAX_TOKENS: {GLOBAL_CAPTION_MAX_TOKENS}")
    print(f"MAX_ROWS: {MAX_ROWS}")

    processor = AutoProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True)

    # min/max_pixels are Qwen-VL-specific processor kwargs; other families reject them.
    mm_kwargs = {"min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS} if MODEL_FAMILY == "qwen" else None

    llm = LLM(
        model=MODEL_NAME,
        tensor_parallel_size=TP_SIZE,
        disable_custom_all_reduce=DISABLE_CUSTOM_ALL_REDUCE,
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=MAX_NUM_SEQS,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        limit_mm_per_prompt={"image": 1},
        mm_processor_kwargs=mm_kwargs,
    )

    region_sampling_params = SamplingParams(
        temperature=0.3, top_p=0.9, max_tokens=CAPTION_MAX_TOKENS,
    )
    global_sampling_params = SamplingParams(
        temperature=0.3, top_p=0.9, max_tokens=GLOBAL_CAPTION_MAX_TOKENS,
    )

    process_one_file(INPUT_FILE, llm, processor, region_sampling_params, global_sampling_params)


if __name__ == "__main__":
    main()
