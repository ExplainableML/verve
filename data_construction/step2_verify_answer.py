#!/usr/bin/env python3
"""
Step 2, verifier: Qwen3.5-27B answers the binary verification question by inspecting the image
(thinking disabled -- same setup as Step 1).

For each row, the verify_question is sent together with the image. The VLM is instructed:
  - If the answer is 'No'  -> reply with exactly 'No'.
  - If the answer is 'Yes' -> reply with a detailed caption describing the relevant content.

Interpretation ("Yes" = the edited premise actually HOLDS in the image):
  - verdict "no"  -> the premise is absent/false  -> the negative question is ACCEPTED.
  - verdict "yes" -> the proposal is REJECTED (the captions missed something); the returned
                     caption is the visual evidence that step2_repropose.py feeds back to the
                     proposer.

Image choice: the clean original image (global_image_path resolved by Step 1, which already
falls back to the boxed image when the original is missing), so the red box cannot bias a
whole-scene existence check. Set VERIFY_IMAGE=boxed to use the boxed caption_image_path.

Output columns: verify_answer (raw), verify_verdict ("no"/"yes"), verify_answer_status.
Resumable + FLUSH_EVERY checkpoints.

Env:
  INPUT_FILE   output of step2_verify_question.py
  OUTPUT_FILE  the same rows plus the columns above; also the resume checkpoint
  MODEL_NAME (default Qwen/Qwen3.5-27B), VERIFY_IMAGE, ENABLE_THINKING, TP_SIZE, BATCH_SIZE,
  MAX_NUM_SEQS, MAX_MODEL_LEN, MAX_TOKENS, MIN_PIXELS, MAX_PIXELS, GPU_MEMORY_UTILIZATION,
  FLUSH_EVERY
"""
from pathlib import Path
import os
import re

import pandas as pd
from tqdm import tqdm
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

from common import atomic_write_parquet, env_flag, load_image_rgb, require_env, strip_think
from verifier_prompt import VERIFY_ANSWER_SYSTEM_PROMPT


INPUT_FILE = Path(require_env("INPUT_FILE"))
OUTPUT_FILE = Path(require_env("OUTPUT_FILE"))

MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen/Qwen3.5-27B")
MODEL_FAMILY = os.environ.get("MODEL_FAMILY", "qwen").strip().lower()
ENABLE_THINKING = env_flag("ENABLE_THINKING", "0")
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
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "512"))
FLUSH_EVERY = int(os.environ.get("FLUSH_EVERY", "1000"))

# "original" (clean image, Step 1 fallback logic already applied) or "boxed".
VERIFY_IMAGE = os.environ.get("VERIFY_IMAGE", "original").strip().lower()
IMG_COL = "caption_image_path" if VERIFY_IMAGE == "boxed" else "global_image_path"


def build_prompt(processor, image_path: str, user_text: str) -> str:
    # Mirrors step1_caption.build_prompt (image ref in the message, thinking toggle for qwen).
    messages = [
        {"role": "system", "content": VERIFY_ANSWER_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(image_path)},
                {"type": "text", "text": user_text},
            ],
        },
    ]
    tmpl_kwargs = {"enable_thinking": ENABLE_THINKING} if MODEL_FAMILY == "qwen" else {}
    return processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **tmpl_kwargs
    )


def parse_verdict(text: str) -> str:
    """'no' when the reply is (or starts with) a bare No; anything else counts as yes."""
    return "no" if re.match(r"^\s*no\b", text.strip(), flags=re.IGNORECASE) else "yes"


def main():
    print(f"INPUT_FILE: {INPUT_FILE}")
    print(f"OUTPUT_FILE: {OUTPUT_FILE}")
    print(f"MODEL_NAME: {MODEL_NAME}")
    print(f"ENABLE_THINKING: {ENABLE_THINKING}")
    print(f"VERIFY_IMAGE: {VERIFY_IMAGE} (column: {IMG_COL})")

    if OUTPUT_FILE.exists():
        print(f"Resuming from checkpoint: {OUTPUT_FILE}")
        df = pd.read_parquet(OUTPUT_FILE)
    else:
        df = pd.read_parquet(INPUT_FILE)
    df = df.reset_index(drop=True)
    for col in ["verify_answer", "verify_verdict", "verify_answer_status"]:
        if col not in df.columns:
            df[col] = ""
    df[["verify_answer", "verify_verdict", "verify_answer_status"]] = (
        df[["verify_answer", "verify_verdict", "verify_answer_status"]].fillna("").astype(str))
    n = len(df)

    todo = [i for i in range(n)
            if df.at[i, "verify_answer_status"] == "" and df.at[i, "verify_status"] == "ok"
            and str(df.at[i, "verify_question"]).strip()]
    todo_set = set(todo)
    for i in range(n):
        if df.at[i, "verify_answer_status"] == "" and i not in todo_set:
            df.at[i, "verify_answer_status"] = "skipped_no_question"
    print(f"Rows: {n} | to answer: {len(todo)} | output: {OUTPUT_FILE}")

    processor = AutoProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True)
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
    sampling = SamplingParams(temperature=0.1, top_p=0.9, max_tokens=MAX_TOKENS)

    processed = 0
    for start in tqdm(range(0, len(todo), BATCH_SIZE), desc="VerifyAnswer"):
        chunk = todo[start:start + BATCH_SIZE]
        batch_inputs, batch_meta = [], []
        for ridx in chunk:
            img_path = str(df.at[ridx, IMG_COL] or "").strip()
            if not img_path or not Path(img_path).exists():
                df.at[ridx, "verify_answer_status"] = "image_missing"
                continue
            try:
                image = load_image_rgb(img_path)
            except Exception as e:
                print(f"\nFailed to load image: {img_path} | {repr(e)}")
                df.at[ridx, "verify_answer_status"] = "image_load_failed"
                continue
            prompt = build_prompt(processor, img_path, str(df.at[ridx, "verify_question"]))
            batch_inputs.append({"prompt": prompt, "multi_modal_data": {"image": image}})
            batch_meta.append(ridx)

        if batch_inputs:
            outputs = llm.generate(batch_inputs, sampling_params=sampling, use_tqdm=False)
            for ridx, out in zip(batch_meta, outputs):
                text = strip_think(out.outputs[0].text.strip())
                df.at[ridx, "verify_answer"] = text
                df.at[ridx, "verify_verdict"] = parse_verdict(text) if text else ""
                df.at[ridx, "verify_answer_status"] = "ok" if text else "empty_answer"

        processed += len(chunk)
        if processed >= FLUSH_EVERY:
            atomic_write_parquet(df, OUTPUT_FILE)
            processed = 0
    atomic_write_parquet(df, OUTPUT_FILE)

    print("\nDone.")
    print(f"Rows: {n}")
    print(f"verify_answer_status counts: {df['verify_answer_status'].value_counts(dropna=False).to_dict()}")
    print(f"verify_verdict counts: {df[df['verify_verdict'] != '']['verify_verdict'].value_counts(dropna=False).to_dict()}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
