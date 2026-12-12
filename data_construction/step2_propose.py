#!/usr/bin/env python3
"""
Step 2, proposer: rewrite each positive question into a FALSE-PREMISE (negative) question with
GPT-OSS-120B (text-only).

Inputs per row (from Step 1): orig_question_body, orig_answer_text, region_caption,
global_caption. The captions are the ground-truth context; the proposer edits exactly one
premise of the question (an object, an attribute or a relation) so that it contradicts them.

Output columns:
  - false_premise_question : the edited question
  - negation_answer        : short answer pointing out that the premise is false
  - fp_reason              : why the edited premise is false, plus the true premise if any
  - fp_change_type         : "object" | "attribute" | "relation"
  - fp_raw / fp_parse_failed / fp_status : bookkeeping ("ok" rows are usable)

The prompt and its few-shot demonstrations live in proposer_prompt.py.

Env:
  INPUT_FILE       output of step1_caption.py
  OUTPUT_FILE      the same rows plus the columns above; also the resume checkpoint
  MODEL_NAME       default openai/gpt-oss-120b
  CAPTION_MODE     which caption(s) the proposer sees: both (default) | regional | global
  REASONING_LEVEL  GPT-OSS reasoning effort: low | medium (default) | high
  TP_SIZE, BATCH_SIZE, MAX_NUM_SEQS, MAX_MODEL_LEN, MAX_OUTPUT_TOKENS,
  GPU_MEMORY_UTILIZATION, FLUSH_EVERY
  MAX_ROWS         debug: only the first N rows
"""
from pathlib import Path
import os
import json

import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

from common import (atomic_write_parquet, bad_json_log_for, env_flag, extract_json_object,
                    require_env)
from proposer_prompt import (JSON_SCHEMA, NUM_SEED_EXAMPLES, SEED_PATH, build_system_prompt,
                             load_seed_examples)


INPUT_FILE = Path(require_env("INPUT_FILE"))
OUTPUT_FILE = Path(require_env("OUTPUT_FILE"))

# Which caption(s) to feed the proposer: "regional" | "global" | "both".
# Controls the user-turn context and the skip condition.
CAPTION_MODE = os.environ.get("CAPTION_MODE", "both").strip().lower()
assert CAPTION_MODE in {"regional", "global", "both"}, f"bad CAPTION_MODE: {CAPTION_MODE}"

# GPT-OSS reasoning effort ("low" | "medium" | "high"). Higher reasons more before the final
# JSON (tends to improve quality) but needs a larger output-token budget.
REASONING_LEVEL = os.environ.get("REASONING_LEVEL", "medium").strip().lower()

MODEL_NAME = os.environ.get("MODEL_NAME", "openai/gpt-oss-120b")
TP_SIZE = int(os.environ.get("TP_SIZE", "1"))
# vLLM's custom all-reduce crashed on our multi-GPU hosts with tensor parallelism; NCCL is the
# safe default for TP_SIZE > 1.
DISABLE_CUSTOM_ALL_REDUCE = env_flag("DISABLE_CUSTOM_ALL_REDUCE", "1")
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "256"))
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "12288"))
GPU_MEMORY_UTILIZATION = float(os.environ.get("GPU_MEMORY_UTILIZATION", "0.85"))
# Cap concurrent sequences so vLLM's sampler warmup (default 1024 dummy requests with
# structured-JSON FSMs) does not run out of memory.
MAX_NUM_SEQS = int(os.environ.get("MAX_NUM_SEQS", "64"))

MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "3072"))
FLUSH_EVERY = int(os.environ.get("FLUSH_EVERY", "1000"))

# Quick debugging: export MAX_ROWS=300
MAX_ROWS = os.environ.get("MAX_ROWS", None)
MAX_ROWS = int(MAX_ROWS) if MAX_ROWS else None

BAD_JSON_LOG = bad_json_log_for(OUTPUT_FILE)


# ==============================================================================
# User turn
# ==============================================================================

def build_user_text(question: str, answer: str, region_caption: str, global_caption: str) -> str:
    lines = ["Context:"]
    if CAPTION_MODE in {"regional", "both"} and region_caption.strip():
        lines.append(f"[Regional] {region_caption}")
    if CAPTION_MODE in {"global", "both"} and global_caption.strip():
        lines.append(f"[Global] {global_caption}")
    lines.append(f"Original question: {question}")
    lines.append(f"Correct answer: {answer}")
    lines.append("Output:")
    return "\n".join(lines)


# ==============================================================================
# Output parsing
# ==============================================================================

def parse_output(text, question, row_idx, source_file):
    raw = text.strip()
    try:
        obj = json.loads(extract_json_object(raw))
        for key in ["false_premise_question", "negation_answer", "reason", "change_type"]:
            if key not in obj or not isinstance(obj[key], str):
                raise ValueError(f"Missing/invalid key: {key}")
        return {
            "false_premise_question": obj["false_premise_question"],
            "negation_answer": obj["negation_answer"],
            "reason": obj["reason"],
            "change_type": obj["change_type"],
            "raw": raw,
            "parse_failed": False,
            "status": "ok",
        }
    except Exception as e:
        record = {
            "source_file": str(source_file),
            "row_idx": int(row_idx),
            "question": question,
            "raw_output": text,
            "error": repr(e),
        }
        with BAD_JSON_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return {
            "false_premise_question": "",
            "negation_answer": "",
            "reason": "",
            "change_type": "",
            "raw": raw,
            "parse_failed": True,
            "status": "parse_failed",
        }


# ==============================================================================
# Main processing
# ==============================================================================

STR_FP_COLS = ["false_premise_question", "negation_answer", "fp_reason", "fp_change_type", "fp_raw", "fp_status"]


def ensure_fp_columns(df):
    for col in STR_FP_COLS:
        if col not in df.columns:
            df[col] = ""
    if "fp_parse_failed" not in df.columns:
        df["fp_parse_failed"] = False
    df[STR_FP_COLS] = df[STR_FP_COLS].fillna("").astype(str)
    df["fp_parse_failed"] = df["fp_parse_failed"].fillna(False).astype(bool)
    return df


def process_one_file(input_path: Path, llm: LLM, tokenizer, seeds, sampling_params: SamplingParams):
    output_path = OUTPUT_FILE

    # Resume from the checkpoint if it exists; otherwise start from the Step 1 output.
    if output_path.exists():
        print(f"\nResuming from checkpoint: {output_path}")
        df = pd.read_parquet(output_path)
    else:
        print(f"\nReading: {input_path}")
        df = pd.read_parquet(input_path)
        if MAX_ROWS is not None:
            df = df.head(MAX_ROWS).copy()
    df = df.reset_index(drop=True)
    df = ensure_fp_columns(df)
    n = len(df)

    # todo = rows not yet attempted (fp_status == ""); mark unusable rows terminal now.
    todo = []
    for row_idx in range(n):
        if df.at[row_idx, "fp_status"] != "":
            continue
        row = df.iloc[row_idx]
        region_caption = str(row.get("region_caption", "") or "").strip()
        global_caption = str(row.get("global_caption", "") or "").strip()
        question = str(row.get("orig_question_body", "") or "").strip()
        answer = str(row.get("orig_answer_text", "") or "").strip()
        region_ok = bool(region_caption) and str(row.get("caption_status", "") or "") == "ok"
        global_ok = bool(global_caption) and str(row.get("global_caption_status", "") or "") == "ok"
        if CAPTION_MODE == "regional":
            usable = region_ok
        elif CAPTION_MODE == "global":
            usable = global_ok
        else:
            usable = region_ok or global_ok
        if not usable or not question:
            df.at[row_idx, "fp_status"] = "skipped_no_caption"
            continue
        todo.append((row_idx, question, answer, region_caption, global_caption))

    print(f"Rows: {n} | to generate: {len(todo)} | output: {output_path} | FLUSH_EVERY={FLUSH_EVERY}")

    system_prompt = build_system_prompt(seeds, REASONING_LEVEL)
    processed = 0
    for start in tqdm(range(0, len(todo), BATCH_SIZE), desc=f"Propose {input_path.name}"):
        chunk = todo[start:start + BATCH_SIZE]
        prompts = []
        for (row_idx, question, answer, rc, gc) in chunk:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": build_user_text(question, answer, rc, gc)},
            ]
            prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

        outputs = llm.generate(prompts, sampling_params=sampling_params, use_tqdm=False)
        for (row_idx, question, *_), out in zip(chunk, outputs):
            parsed = parse_output(out.outputs[0].text, question, row_idx, input_path)
            df.at[row_idx, "false_premise_question"] = parsed["false_premise_question"]
            df.at[row_idx, "negation_answer"] = parsed["negation_answer"]
            df.at[row_idx, "fp_reason"] = parsed["reason"]
            df.at[row_idx, "fp_change_type"] = parsed["change_type"]
            df.at[row_idx, "fp_raw"] = parsed["raw"]
            df.at[row_idx, "fp_parse_failed"] = parsed["parse_failed"]
            df.at[row_idx, "fp_status"] = parsed["status"]

        processed += len(chunk)
        if processed >= FLUSH_EVERY:
            atomic_write_parquet(df, output_path)
            processed = 0

    atomic_write_parquet(df, output_path)

    print("\nDone.")
    print(f"Rows: {n}")
    print(f"Parse failures: {int(df['fp_parse_failed'].sum())}")
    print("Status counts:")
    for k, v in df["fp_status"].value_counts(dropna=False).to_dict().items():
        print(f"  {k}: {v}")
    print("change_type counts:")
    nz = df[df["fp_change_type"] != ""]["fp_change_type"]
    for k, v in nz.value_counts(dropna=False).to_dict().items():
        print(f"  {k}: {v}")


def main():
    print(f"INPUT_FILE: {INPUT_FILE}")
    print(f"OUTPUT_FILE: {OUTPUT_FILE}")
    print(f"MODEL_NAME: {MODEL_NAME}")
    print(f"CAPTION_MODE: {CAPTION_MODE}")
    print(f"REASONING_LEVEL: {REASONING_LEVEL}")
    print(f"MAX_OUTPUT_TOKENS: {MAX_OUTPUT_TOKENS}")
    print(f"TP_SIZE: {TP_SIZE}")
    print(f"BATCH_SIZE: {BATCH_SIZE}")
    print(f"MAX_MODEL_LEN: {MAX_MODEL_LEN}")
    print(f"GPU_MEMORY_UTILIZATION: {GPU_MEMORY_UTILIZATION}")
    print(f"SEED_PATH: {SEED_PATH}")
    print(f"NUM_SEED_EXAMPLES: {NUM_SEED_EXAMPLES}")
    print(f"MAX_ROWS: {MAX_ROWS}")
    print(f"BAD_JSON_LOG: {BAD_JSON_LOG}")

    if BAD_JSON_LOG.exists():
        BAD_JSON_LOG.unlink()

    seeds = load_seed_examples()
    print(f"Loaded {len(seeds)} seed examples")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    llm = LLM(
        model=MODEL_NAME,
        tensor_parallel_size=TP_SIZE,
        disable_custom_all_reduce=DISABLE_CUSTOM_ALL_REDUCE,
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=MAX_NUM_SEQS,
        trust_remote_code=True,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
    )

    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.9,
        max_tokens=MAX_OUTPUT_TOKENS,
        structured_outputs=StructuredOutputsParams(json=JSON_SCHEMA),
    )

    process_one_file(INPUT_FILE, llm, tokenizer, seeds, sampling_params)


if __name__ == "__main__":
    main()
