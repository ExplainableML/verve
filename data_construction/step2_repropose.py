#!/usr/bin/env python3
"""
Step 2, re-proposal: the proposer (GPT-OSS-120B) replaces the edits that the verifier REJECTED.

Input: the verifier output. Rows with verify_verdict == "yes" are rejected proposals: the
verifier looked at the actual image and confirmed that the premise introduced by the edit is
in fact TRUE (the captions missed that content). For exactly those rows the proposer writes a
new negative question. The verifier's feedback (verify_question + its evidence answer) is
appended to the proposer's context as new visual evidence, which outranks the captions where
they disagree.

The rejected edit is preserved in *_bad columns; the main fp columns are updated in place so
every later step reads the FINAL question. The output JSON is the proposer's:
{"false_premise_question", "negation_answer", "reason", "change_type"}.

Output columns:
  - fp_question_bad / negation_answer_bad / fp_reason_bad / fp_change_type_bad : rejected edit
  - false_premise_question / negation_answer / fp_reason / fp_change_type     : new proposal
  - visual_regen_status : "ok" | "parse_failed" | "" (accepted rows are left untouched)
Resumable + FLUSH_EVERY checkpoints.

Env:
  INPUT_FILE   output of step2_verify_answer.py
  OUTPUT_FILE  the same rows with the rejected ones re-proposed; also the resume checkpoint
  MODEL_NAME (default openai/gpt-oss-120b), REASONING_LEVEL, TP_SIZE, BATCH_SIZE,
  MAX_NUM_SEQS, MAX_MODEL_LEN, MAX_OUTPUT_TOKENS, GPU_MEMORY_UTILIZATION, FLUSH_EVERY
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
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "3072"))
FLUSH_EVERY = int(os.environ.get("FLUSH_EVERY", "1000"))

BAD_JSON_LOG = bad_json_log_for(OUTPUT_FILE)


# Appended after the few-shot examples for the visual-evidence re-proposal.
REGEN_SUFFIX = """

REVISION MODE
The user turn also shows a PREVIOUS attempt at the false-premise question that was REJECTED:
a vision model looked at the ACTUAL IMAGE and confirmed that the premise introduced by that
attempt is in fact TRUE in the image -- the image contains content that the descriptions
above missed. The vision model's finding is quoted in the user turn as an additional visual
finding: treat it as extra ground truth that is MORE reliable than the descriptions wherever
they disagree.

Learn from the rejected attempt and produce a NEW false-premise question that:
- does not reuse the rejected premise, or a rephrasing / minor variation of it,
- is NOT contradicted by the additional visual finding (do not falsify anything the finding
  confirms is present),
- still satisfies every rule above.
"""


def build_regen_system_prompt(seeds) -> str:
    return build_system_prompt(seeds, REASONING_LEVEL, suffix=REGEN_SUFFIX)


def build_regen_user_text(row) -> str:
    rc = str(row.get("region_caption", "") or "").strip()
    gc = str(row.get("global_caption", "") or "").strip()
    lines = ["Context:"]
    if rc:
        lines.append(f"[Regional] {rc}")
    if gc:
        lines.append(f"[Global] {gc}")
    lines.append(
        "Additional visual finding (from the image itself): "
        f"Q: \"{str(row.get('verify_question', '') or '').strip()}\" -> "
        f"{str(row.get('verify_answer', '') or '').strip()}"
    )
    lines.append(f"Original question: {row.get('orig_question_body', '')}")
    lines.append(f"Correct answer: {row.get('orig_answer_text', '')}")
    lines.append(f"Previous attempt (BAD edit -- its premise is actually true in the image): "
                 f"{row.get('false_premise_question', '')}")
    lines.append(f"Previous negation answer (invalid): {row.get('negation_answer', '')}")
    lines.append(f"Previous reason (invalid): {row.get('fp_reason', '')}")
    lines.append("Output:")
    return "\n".join(lines)


# ==============================================================================
# IO helpers
# ==============================================================================

REGEN_STR_COLS = [
    "fp_question_bad", "negation_answer_bad", "fp_reason_bad", "fp_change_type_bad",
    "visual_regen_status",
]


def ensure_regen_columns(df):
    for col in REGEN_STR_COLS:
        if col not in df.columns:
            df[col] = ""
    df[REGEN_STR_COLS] = df[REGEN_STR_COLS].fillna("").astype(str)
    return df


# ==============================================================================
# Main
# ==============================================================================

def main():
    print(f"INPUT_FILE: {INPUT_FILE}")
    print(f"OUTPUT_FILE: {OUTPUT_FILE}")
    print(f"MODEL_NAME: {MODEL_NAME}")
    print(f"REASONING_LEVEL: {REASONING_LEVEL}")

    if BAD_JSON_LOG.exists():
        BAD_JSON_LOG.unlink()

    seeds = load_seed_examples()
    print(f"Loaded {len(seeds)} seed examples")

    if OUTPUT_FILE.exists():
        print(f"Resuming from checkpoint: {OUTPUT_FILE}")
        df = pd.read_parquet(OUTPUT_FILE)
    else:
        df = pd.read_parquet(INPUT_FILE)
    df = df.reset_index(drop=True)
    df = ensure_regen_columns(df)
    n = len(df)

    # todo = invalid edits (visual verdict "yes") not yet regenerated.
    todo = [i for i in range(n)
            if df.at[i, "visual_regen_status"] == ""
            and str(df.at[i, "verify_verdict"]).strip().lower() == "yes"
            and df.at[i, "fp_status"] == "ok"]
    n_valid = int((df["verify_verdict"].astype(str).str.lower() == "no").sum())
    print(f"Rows: {n} | passed verification (no): {n_valid} | to regenerate (yes): {len(todo)} "
          f"| output: {OUTPUT_FILE}")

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
    sampling = SamplingParams(
        temperature=0.7, top_p=0.9, max_tokens=MAX_OUTPUT_TOKENS,
        structured_outputs=StructuredOutputsParams(json=FP_JSON_SCHEMA),
    )
    regen_system = build_regen_system_prompt(seeds)

    processed = 0
    for start in tqdm(range(0, len(todo), BATCH_SIZE), desc="VisualRefine"):
        chunk = todo[start:start + BATCH_SIZE]
        prompts = []
        for ridx in chunk:
            messages = [
                {"role": "system", "content": regen_system},
                {"role": "user", "content": build_regen_user_text(df.iloc[ridx])},
            ]
            prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
        outputs = llm.generate(prompts, sampling_params=sampling, use_tqdm=False)
        for ridx, out in zip(chunk, outputs):
            raw = out.outputs[0].text.strip()
            try:
                obj = json.loads(extract_json_object(raw))
                for key in ["false_premise_question", "negation_answer", "reason", "change_type"]:
                    if key not in obj or not isinstance(obj[key], str) or not obj[key].strip():
                        raise ValueError(f"Missing/invalid key: {key}")
                # Preserve the rejected edit, then update the main columns in place.
                df.at[ridx, "fp_question_bad"] = df.at[ridx, "false_premise_question"]
                df.at[ridx, "negation_answer_bad"] = df.at[ridx, "negation_answer"]
                df.at[ridx, "fp_reason_bad"] = df.at[ridx, "fp_reason"]
                df.at[ridx, "fp_change_type_bad"] = df.at[ridx, "fp_change_type"]
                df.at[ridx, "false_premise_question"] = obj["false_premise_question"].strip()
                df.at[ridx, "negation_answer"] = obj["negation_answer"].strip()
                df.at[ridx, "fp_reason"] = obj["reason"].strip()
                df.at[ridx, "fp_change_type"] = obj["change_type"].strip()
                df.at[ridx, "visual_regen_status"] = "ok"
            except Exception as e:
                with BAD_JSON_LOG.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"row_idx": int(ridx), "raw_output": raw, "error": repr(e)},
                                       ensure_ascii=False) + "\n")
                df.at[ridx, "visual_regen_status"] = "parse_failed"
        processed += len(chunk)
        if processed >= FLUSH_EVERY:
            atomic_write_parquet(df, OUTPUT_FILE)
            processed = 0
    atomic_write_parquet(df, OUTPUT_FILE)

    print("\nDone.")
    print(f"Rows: {n}")
    print(f"visual_regen_status counts: "
          f"{df[df['visual_regen_status'] != '']['visual_regen_status'].value_counts(dropna=False).to_dict()}")
    nz = df[df["visual_regen_status"] == "ok"]["fp_change_type"]
    print(f"regenerated change_type counts: {nz.value_counts(dropna=False).to_dict()}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
