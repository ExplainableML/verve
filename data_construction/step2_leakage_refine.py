#!/usr/bin/env python3
"""
Step 2, proposer self-check: detect and re-propose ill-posed ("leaking") negative questions
with GPT-OSS-120B, before any image is consulted.

Two passes over the proposer output, one model load:

  Pass A (leakage check): binary-classify each false_premise_question as ill-posed or not.
    A question "leaks" when its own wording already contains or implies the very property it
    asks for, so it can be answered without the image
    (e.g. "What is the shape of the square object?", "What is the color of the green tree?").
    Output columns: leak_flag ("yes"/"no"), leak_reason (explicit reason when "yes").

  Pass B (re-propose): ONLY for leak_flag == "yes" rows, propose a new negative question.
    Reuses the proposer prompt + seeds, and appends the REJECTED question plus the reason it
    is ill-posed to the user turn so the model can learn from the mistake. The rejected
    values are preserved in *_old columns and the main fp columns are updated in place, so
    every later step reads the FINAL question.

Both passes are resumable (skip rows whose status column is already set) and flush the
output parquet every FLUSH_EVERY processed rows.

Env:
  INPUT_FILE   output of step2_propose.py
  OUTPUT_FILE  the same rows plus the leak_* / *_old columns; also the resume checkpoint
  MODEL_NAME (default openai/gpt-oss-120b), REASONING_LEVEL, TP_SIZE, BATCH_SIZE,
  MAX_NUM_SEQS, MAX_MODEL_LEN, LEAK_MAX_TOKENS, REGEN_MAX_TOKENS, GPU_MEMORY_UTILIZATION,
  FLUSH_EVERY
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
from proposer_prompt import JSON_SCHEMA as FP_JSON_SCHEMA
from proposer_prompt import build_system_prompt, load_seed_examples


INPUT_FILE = Path(require_env("INPUT_FILE"))
OUTPUT_FILE = Path(require_env("OUTPUT_FILE"))

REASONING_LEVEL = os.environ.get("REASONING_LEVEL", "medium").strip().lower()

MODEL_NAME = os.environ.get("MODEL_NAME", "openai/gpt-oss-120b")
TP_SIZE = int(os.environ.get("TP_SIZE", "1"))
# vLLM's custom all-reduce crashed on our multi-GPU hosts with tensor parallelism; NCCL is the
# safe default for TP_SIZE > 1.
DISABLE_CUSTOM_ALL_REDUCE = env_flag("DISABLE_CUSTOM_ALL_REDUCE", "1")
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "256"))
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "12288"))
GPU_MEMORY_UTILIZATION = float(os.environ.get("GPU_MEMORY_UTILIZATION", "0.85"))
MAX_NUM_SEQS = int(os.environ.get("MAX_NUM_SEQS", "64"))

# Pass A is a short binary judgement; pass B mirrors the proposer's budget.
LEAK_MAX_TOKENS = int(os.environ.get("LEAK_MAX_TOKENS", "2048"))
REGEN_MAX_TOKENS = int(os.environ.get("REGEN_MAX_TOKENS", "3072"))
FLUSH_EVERY = int(os.environ.get("FLUSH_EVERY", "1000"))

BAD_JSON_LOG = bad_json_log_for(OUTPUT_FILE)


# ==============================================================================
# Prompts
# ==============================================================================

LEAK_CHECK_SYSTEM_PROMPT = """You are a strict quality checker for visual-question datasets.

You are given ONE question. Decide whether the question is ILL-POSED because its own wording
already contains or implies the answer to what it asks ("leakage"), so it could be answered
from the question text alone, without looking at any image.

Typical leakage: the question asks for a property of an object, and the question itself
already states a value of that SAME property for that SAME object.
- "What is the shape of the square object?"            -> Yes (asks shape, already says square)
- "What is the color of the green tree?"               -> Yes (asks color, already says green)
- "What is the primary material of the wooden ground surface?" -> Yes (asks material, says wooden)

NOT leakage: the stated value belongs to a DIFFERENT object, or is a DIFFERENT property
than the one asked.
- "What is the color of the tree next to the red car?" -> No (red describes the car, not the tree)
- "What is the color of the towel with red text?"      -> No (red describes the text, not the towel)
- "How many circular panels are visible?"              -> No (asks count; circular is a shape)

Return ONLY this JSON (no markdown, no extra text):
{"leakage": "Yes" or "No", "reason": ""}
- reason: if "Yes", explain explicitly why the question is ill-posed (which property is asked
  and which word in the question already supplies it). If "No", use an empty string."""

LEAK_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "leakage": {"type": "string", "enum": ["Yes", "No"]},
        "reason": {"type": "string"},
    },
    "required": ["leakage", "reason"],
    "additionalProperties": False,
}

# Appended after the few-shot examples for the re-proposal pass.
REGEN_SUFFIX = """

REVISION MODE
The user turn also shows a PREVIOUS attempt at the false-premise question that was REJECTED
as ill-posed, together with the reason. Learn from that mistake: produce a NEW false-premise
question that does not have the rejected question's failure (and does not merely rephrase it),
while still satisfying every rule above.
"""


def build_leak_user_text(question: str) -> str:
    return f"Question: {question}\nOutput:"


def build_regen_system_prompt(seeds) -> str:
    return build_system_prompt(seeds, REASONING_LEVEL, suffix=REGEN_SUFFIX)


def build_leak_system_prompt() -> str:
    return f"Reasoning: {REASONING_LEVEL}\n\n" + LEAK_CHECK_SYSTEM_PROMPT


def build_regen_user_text(question, answer, region_caption, global_caption,
                          rejected_question, rejected_reason) -> str:
    lines = ["Context:"]
    if region_caption.strip():
        lines.append(f"[Regional] {region_caption}")
    if global_caption.strip():
        lines.append(f"[Global] {global_caption}")
    lines.append(f"Original question: {question}")
    lines.append(f"Correct answer: {answer}")
    lines.append(f"Previous attempt (REJECTED as ill-posed): {rejected_question}")
    lines.append(f"Why it was rejected: {rejected_reason}")
    lines.append("Output:")
    return "\n".join(lines)


# ==============================================================================
# Parsing / IO helpers
# ==============================================================================

def log_bad_json(row_idx, raw, error, which):
    record = {"pass": which, "row_idx": int(row_idx), "raw_output": raw, "error": repr(error)}
    with BAD_JSON_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_json_keys(text, keys, row_idx, which):
    try:
        obj = json.loads(extract_json_object(text.strip()))
        for k in keys:
            if k not in obj or not isinstance(obj[k], str):
                raise ValueError(f"Missing/invalid key: {k}")
        return obj, "ok"
    except Exception as e:
        log_bad_json(row_idx, text, e, which)
        return None, "parse_failed"


S3_STR_COLS = [
    "leak_flag", "leak_reason", "leak_status",
    "fp_question_old", "negation_answer_old", "fp_reason_old", "fp_change_type_old",
    "fp_regen_status",
]


def ensure_step3_columns(df):
    for col in S3_STR_COLS:
        if col not in df.columns:
            df[col] = ""
    df[S3_STR_COLS] = df[S3_STR_COLS].fillna("").astype(str)
    return df


# ==============================================================================
# Main
# ==============================================================================

def main():
    print(f"INPUT_FILE: {INPUT_FILE}")
    print(f"OUTPUT_FILE: {OUTPUT_FILE}")
    print(f"MODEL_NAME: {MODEL_NAME}")
    print(f"REASONING_LEVEL: {REASONING_LEVEL}")
    print(f"LEAK_MAX_TOKENS: {LEAK_MAX_TOKENS} | REGEN_MAX_TOKENS: {REGEN_MAX_TOKENS}")

    if BAD_JSON_LOG.exists():
        BAD_JSON_LOG.unlink()

    seeds = load_seed_examples()
    print(f"Loaded {len(seeds)} seed examples for the regen pass")

    # Resume from checkpoint if present.
    if OUTPUT_FILE.exists():
        print(f"Resuming from checkpoint: {OUTPUT_FILE}")
        df = pd.read_parquet(OUTPUT_FILE)
    else:
        df = pd.read_parquet(INPUT_FILE)
    df = df.reset_index(drop=True)
    df = ensure_step3_columns(df)
    n = len(df)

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

    leak_sampling = SamplingParams(
        temperature=0.2, top_p=0.9, max_tokens=LEAK_MAX_TOKENS,
        structured_outputs=StructuredOutputsParams(json=LEAK_JSON_SCHEMA),
    )
    regen_sampling = SamplingParams(
        temperature=0.7, top_p=0.9, max_tokens=REGEN_MAX_TOKENS,
        structured_outputs=StructuredOutputsParams(json=FP_JSON_SCHEMA),
    )

    # ---------------- Pass A: leakage check ----------------
    todo = [i for i in range(n)
            if df.at[i, "leak_status"] == "" and df.at[i, "fp_status"] == "ok"
            and str(df.at[i, "false_premise_question"]).strip()]
    # Rows without a usable FP question are terminal.
    todo_set = set(todo)
    for i in range(n):
        if df.at[i, "leak_status"] == "" and i not in todo_set:
            df.at[i, "leak_status"] = "skipped_no_fp"
    print(f"Pass A (leak check): {len(todo)} to do, {n - len(todo)} already done/skipped")

    leak_system = build_leak_system_prompt()
    processed = 0
    for start in tqdm(range(0, len(todo), BATCH_SIZE), desc="LeakCheck"):
        chunk = todo[start:start + BATCH_SIZE]
        prompts = []
        for ridx in chunk:
            messages = [
                {"role": "system", "content": leak_system},
                {"role": "user", "content": build_leak_user_text(str(df.at[ridx, "false_premise_question"]))},
            ]
            prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
        outputs = llm.generate(prompts, sampling_params=leak_sampling, use_tqdm=False)
        for ridx, out in zip(chunk, outputs):
            obj, status = parse_json_keys(out.outputs[0].text, ["leakage", "reason"], ridx, "leak_check")
            if obj is not None:
                df.at[ridx, "leak_flag"] = obj["leakage"].strip().lower()
                df.at[ridx, "leak_reason"] = obj["reason"]
            df.at[ridx, "leak_status"] = status
        processed += len(chunk)
        if processed >= FLUSH_EVERY:
            atomic_write_parquet(df, OUTPUT_FILE)
            processed = 0
    atomic_write_parquet(df, OUTPUT_FILE)

    n_yes = int((df["leak_flag"] == "yes").sum())
    print(f"\nLeak check done. leak_flag counts: {df['leak_flag'].value_counts(dropna=False).to_dict()}")
    print(f"Ill-posed (yes): {n_yes} / {n}")

    # ---------------- Pass B: regenerate the ill-posed rows ----------------
    todo_b = [i for i in range(n)
              if df.at[i, "leak_flag"] == "yes" and df.at[i, "fp_regen_status"] == ""]
    print(f"Pass B (regen): {len(todo_b)} to do")

    regen_system = build_regen_system_prompt(seeds)
    processed = 0
    for start in tqdm(range(0, len(todo_b), BATCH_SIZE), desc="Regen"):
        chunk = todo_b[start:start + BATCH_SIZE]
        prompts = []
        for ridx in chunk:
            row = df.iloc[ridx]
            messages = [
                {"role": "system", "content": regen_system},
                {"role": "user", "content": build_regen_user_text(
                    str(row.get("orig_question_body", "") or ""),
                    str(row.get("orig_answer_text", "") or ""),
                    str(row.get("region_caption", "") or ""),
                    str(row.get("global_caption", "") or ""),
                    str(row.get("false_premise_question", "") or ""),
                    str(row.get("leak_reason", "") or ""),
                )},
            ]
            prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
        outputs = llm.generate(prompts, sampling_params=regen_sampling, use_tqdm=False)
        for ridx, out in zip(chunk, outputs):
            obj, status = parse_json_keys(
                out.outputs[0].text,
                ["false_premise_question", "negation_answer", "reason", "change_type"],
                ridx, "regen",
            )
            if obj is not None:
                # Preserve the rejected attempt, then update the main columns in place.
                df.at[ridx, "fp_question_old"] = df.at[ridx, "false_premise_question"]
                df.at[ridx, "negation_answer_old"] = df.at[ridx, "negation_answer"]
                df.at[ridx, "fp_reason_old"] = df.at[ridx, "fp_reason"]
                df.at[ridx, "fp_change_type_old"] = df.at[ridx, "fp_change_type"]
                df.at[ridx, "false_premise_question"] = obj["false_premise_question"]
                df.at[ridx, "negation_answer"] = obj["negation_answer"]
                df.at[ridx, "fp_reason"] = obj["reason"]
                df.at[ridx, "fp_change_type"] = obj["change_type"]
            df.at[ridx, "fp_regen_status"] = status
        processed += len(chunk)
        if processed >= FLUSH_EVERY:
            atomic_write_parquet(df, OUTPUT_FILE)
            processed = 0
    atomic_write_parquet(df, OUTPUT_FILE)

    print("\nDone.")
    print(f"Rows: {n}")
    print(f"leak_flag counts: {df['leak_flag'].value_counts(dropna=False).to_dict()}")
    print(f"fp_regen_status counts: {df[df['fp_regen_status'] != '']['fp_regen_status'].value_counts(dropna=False).to_dict()}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
