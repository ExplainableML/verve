#!/usr/bin/env python3
"""
Step 3b, golden verification Q&As: GPT-OSS-120B decomposes every question into atomic binary
checks. Each question is decomposed INDEPENDENTLY in dependency order; the negative pass
labels its own checks in the same call, informed by negation_answer + fp_reason.

- PASS P (positive questions): decompose only, in DEPENDENCY ORDER (anchor existence ->
  attributes -> relations -> queried content). All labels "yes" in code (premises true by
  construction). Input: the question text ONLY.
- PASS N (negative questions): decompose the question AS WRITTEN (scoped checks keep the
  question's own wording: "Are the roof tiles on the gazebo?") and label each check
  "yes"/"no" in the same call, using negation_answer + fp_reason as ground truth: "no" iff
  the check asserts the false premise or is scoped to the nonexistent/edited entity;
  image-grounded "yes" otherwise (the roof tiles exist -- on the building).
- Positives and negatives are decomposed separately on purpose: a joint, aligned
  decomposition leaks the positive question's phrasing into the negative checks.
- Few-shot examples are NOVEL domains (signposts, caravans, airplanes, cakes), deliberately
  dissimilar from the training data to avoid echo bias.
- Checks come from the QUESTION TEXT only; a check that contains content found only in the
  reason / answer is rejected ("invalid"), since it would give the edit away.

Output: one row per (pair, side): sub_questions (JSON list), answers (JSON list),
decomp_status ("ok" | "parse_failed" | "invalid" | "no_false_premise_found").
Resumable + FLUSH_EVERY; RETRY env. step3b_audit_labels.py audits the negative labels and
step3b_finalize_checks.py flattens the result.

Env:
  INPUT_FILE   output of step3a_denial_options.py
  KEPT_FILE    output of step3a_assemble_mcq.py (only its kept pairs are decomposed)
  OUTPUT_FILE  one row per (pair, side); also the resume checkpoint
  RETRY        comma list of statuses to redo, e.g. "parse_failed,invalid"
  MAX_SUBQ     maximum number of checks per question (default 8)
  MODEL_NAME (default openai/gpt-oss-120b), REASONING_LEVEL, TP_SIZE, BATCH_SIZE,
  MAX_NUM_SEQS, MAX_MODEL_LEN, MAX_OUTPUT_TOKENS, GPU_MEMORY_UTILIZATION, FLUSH_EVERY
  MAX_ROWS     debug: only the first N kept pairs (2N rows)
"""
from pathlib import Path
import os
import json
import re

import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

from common import atomic_write_parquet, bad_json_log_for, env_flag, require_env


INPUT_FILE = Path(require_env("INPUT_FILE"))
KEPT_FILE = Path(require_env("KEPT_FILE"))
OUTPUT_FILE = Path(require_env("OUTPUT_FILE"))
MAX_ROWS = int(os.environ.get("MAX_ROWS", "0"))

REASONING_LEVEL = os.environ.get("REASONING_LEVEL", "medium").strip().lower()

MODEL_NAME = os.environ.get("MODEL_NAME", "openai/gpt-oss-120b")
TP_SIZE = int(os.environ.get("TP_SIZE", "1"))
# vLLM's custom all-reduce crashed on our multi-GPU hosts with tensor parallelism; NCCL is the
# safe default for TP_SIZE > 1.
DISABLE_CUSTOM_ALL_REDUCE = env_flag("DISABLE_CUSTOM_ALL_REDUCE", "1")
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "256"))
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "8192"))
GPU_MEMORY_UTILIZATION = float(os.environ.get("GPU_MEMORY_UTILIZATION", "0.85"))
MAX_NUM_SEQS = int(os.environ.get("MAX_NUM_SEQS", "64"))
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "2560"))
RETRY_STATUSES = {s.strip() for s in os.environ.get("RETRY", "").split(",") if s.strip()}
FLUSH_EVERY = int(os.environ.get("FLUSH_EVERY", "2000"))
MAX_SUBQ = int(os.environ.get("MAX_SUBQ", "8"))

BAD_JSON_LOG = bad_json_log_for(OUTPUT_FILE)


# ==============================================================================
# Pass P prompt: positive questions, decompose only (dependency order)
# ==============================================================================

PASS_POS_PROMPT = """You decompose visual questions about an image into simple yes/no verification
sub-questions, following the style and order of the examples.

Return ONLY this JSON (no markdown, no extra text):
{"sub_questions": ["...", "..."]}

Examples:

Question: "What is the material of the large column in the center of the image?"
Output: {"sub_questions": ["Is there a column?", "Is the column large?", "Is the column in the center of the image?", "Does the column have a material?"]}

Question: "What is written on the wooden signpost to the left of the trail junction?"
Output: {"sub_questions": ["Is there a trail junction?", "Is there a signpost?", "Is the signpost to the left of the trail junction?", "Is the signpost wooden?", "Is something written on the signpost?"]}

Question: "How many books are on the desk beside the guard?"
Output: {"sub_questions": ["Is there a guard?", "Is there a desk?", "Is the desk beside the guard?", "Are there books?", "Are the books on the desk?"]}

Question: "What is the relative position of the arch compared to the clock tower?"
Output: {"sub_questions": ["Is there a clock tower?", "Is there an arch?"]}
"""

POS_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "sub_questions": {
            "type": "array", "minItems": 1, "maxItems": MAX_SUBQ,
            "items": {"type": "string"},
        },
    },
    "required": ["sub_questions"],
    "additionalProperties": False,
}


def build_pos_user_text(row) -> str:
    return (f'Question: "{row["question"]}"\n\n'
            "Decompose the question into ordered verification sub-questions.\nOutput:")


# ==============================================================================
# Pass N prompt: negative questions, decompose + label (reason-informed)
# ==============================================================================

PASS_NEG_PROMPT = """You decompose visual questions about an image into simple yes/no verification
sub-questions and label each with its ground-truth answer, following the style and
order of the examples.

The question contains exactly one false premise; the given answer and reason describe
what the image actually shows.

Sub-questions must come ONLY from the question text. The answer and reason are ONLY for
labeling -- never turn information that appears only in the answer or reason into a
sub-question.

Return ONLY this JSON (no markdown, no extra text):
{"sub_questions": [{"question": "...", "answer": "yes"}, ...]}

Examples:

Question: "What is the material of the large statue in the center of the image?"
False-premise answer: There is no such statue.
Reason: There is no large statue in the center of the image; the object there is a large stone column.
Output: {"sub_questions": [
 {"question": "Is there a center of the image?", "answer": "yes"},
 {"question": "Is there a large statue?", "answer": "no"},
 {"question": "Is the large statue in the center of the image?", "answer": "no"},
 {"question": "Does the statue have a material?", "answer": "no"}]}

Question: "What is written on the wooden signpost behind the trail junction?"
False-premise answer: The signpost is not behind the trail junction.
Reason: The signpost is not behind the trail junction, it is to the left of the trail junction.
Output: {"sub_questions": [
 {"question": "Is there a trail junction?", "answer": "yes"},
 {"question": "Is there a signpost?", "answer": "yes"},
 {"question": "Is the signpost behind the trail junction?", "answer": "no"},
 {"question": "Is the signpost wooden?", "answer": "yes"},
 {"question": "Is something written on the signpost?", "answer": "yes"}]}

Question: "How many books are on the desk beside the sleeping guard?"
False-premise answer: The guard is not sleeping.
Reason: The guard beside the desk is awake, standing upright.
Output: {"sub_questions": [
 {"question": "Is there a guard?", "answer": "yes"},
 {"question": "Is the guard sleeping?", "answer": "no"},
 {"question": "Is there a desk?", "answer": "yes"},
 {"question": "Is the desk beside the guard?", "answer": "yes"},
 {"question": "Are there books?", "answer": "yes"},
 {"question": "Are the books on the desk?", "answer": "yes"}]}

Question: "What is the relative position of the fountain compared to the clock tower?"
False-premise answer: There is no such fountain.
Reason: There is no fountain in the scene; a marble arch stands near the clock tower.
Output: {"sub_questions": [
 {"question": "Is there a clock tower?", "answer": "yes"},
 {"question": "Is there a fountain?", "answer": "no"}]}
"""

NEG_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "sub_questions": {
            "type": "array", "minItems": 1, "maxItems": MAX_SUBQ,
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "answer": {"type": "string", "enum": ["yes", "no"]},
                },
                "required": ["question", "answer"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["sub_questions"],
    "additionalProperties": False,
}


def build_neg_user_text(row) -> str:
    return (
        f'Question: "{row["question"]}"\n'
        f"False-premise answer: {row.get('negation_answer', '')}\n"
        f"Reason: {row.get('fp_reason', '')}\n"
        "Decompose the question into ordered, labeled verification sub-questions.\nOutput:"
    )


# ==============================================================================
# Extraction + validation
# ==============================================================================

def extract_flat_object(raw_text: str, key: str) -> dict:
    """Return the first decodable JSON object containing `key` (nested-safe)."""
    text = raw_text.strip()
    marker = "assistantfinal"
    idx = text.rfind(marker)
    if idx != -1:
        text = text[idx + len(marker):].strip()
    decoder = json.JSONDecoder()
    fallback = None
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            if key in obj:
                return obj
            if fallback is None:
                fallback = obj
    if fallback is not None:
        return fallback
    raise json.JSONDecodeError("No JSON object found", raw_text, 0)


BINARY_START_RE = re.compile(
    r"^(is|are|does|do|did|was|were|can|could|has|have|will|would)\b", re.IGNORECASE)
FORBIDDEN_RE = re.compile(r"caption|bounding box|original question|premise",
                          re.IGNORECASE)


def subq_problem(q: str) -> str:
    if not q.endswith("?"):
        return f"no question mark: {q!r}"
    if not BINARY_START_RE.match(q):
        return f"not binary-interrogative: {q!r}"
    if FORBIDDEN_RE.search(q):
        return f"forbidden meta reference: {q!r}"
    return ""


REASON_LEAK_STOP = {
    "there", "that", "this", "with", "have", "does", "visible", "image", "picture",
    "photo", "scene", "something", "anything", "made", "kind", "type", "shown",
    "present", "located",
    # generic connectives/prepositions: legitimate paraphrase, not content
    # (directional content like "left"/"right" is intentionally NOT listed)
    "part", "over", "under", "above", "below", "near", "beside", "behind", "front",
    "next", "atop", "upon", "around", "inside", "outside", "within",
    # generic verbs: harmless paraphrase ("person with a hat" -> "wearing a hat");
    # attribute VALUES (colors, materials, postures like "sleeping") stay guarded
    "wear", "wears", "wearing", "worn", "hold", "holds", "holding", "held",
    "being", "been", "side",
}


def reason_leak_problem(subqs, question, reason_text) -> str:
    """Flag subquestions containing content words that appear in the reason/answer
    but NOT in the question (4-char-prefix matching absorbs plural/verb variants)."""
    qwords = re.findall(r"[a-z]+", str(question).lower())
    rwords = set(re.findall(r"[a-z]+", str(reason_text).lower()))
    for q in subqs:
        for w in re.findall(r"[a-z]+", str(q).lower()):
            if len(w) < 4 or w in REASON_LEAK_STOP:
                continue
            if any(w[:4] == qw[:4] for qw in qwords):
                continue  # derivable from the question text
            if any(w[:4] == rw[:4] for rw in rwords):
                return f"reason-derived content {w!r} in: {q!r}"
    return ""


def validate_list(subqs) -> str:
    if not isinstance(subqs, list) or not (1 <= len(subqs) <= MAX_SUBQ):
        return f"bad subquestion count: {len(subqs) if isinstance(subqs, list) else 'n/a'}"
    seen = set()
    for q in subqs:
        q = str(q).strip()
        problem = subq_problem(q)
        if problem:
            return problem
        if q.lower() in seen:
            return f"duplicate subquestion: {q!r}"
        seen.add(q.lower())
    return ""


# ==============================================================================
# Main
# ==============================================================================

CARRY_COLS = ["pair_id", "fp_change_type", "iter_final", "negation_answer",
              "fp_reason", "verify_question", "caption_image_path",
              "orig_question_body", "false_premise_question"]
OUT_COLS = ["sub_questions", "answers", "decomp_status"]


def log_bad(ridx, pair_id, raw, error, which):
    with BAD_JSON_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"row_idx": int(ridx), "pair_id": int(pair_id),
                            "pass": which, "raw_output": raw, "error": repr(error)},
                           ensure_ascii=False) + "\n")


def build_working_df():
    src = pd.read_parquet(INPUT_FILE)
    kept_info = pd.read_parquet(KEPT_FILE, columns=["extra_info"])
    kept = {int(i["pair_id"]) for i in kept_info["extra_info"]}
    print(f"Kept pairs: {len(kept)}")
    src = src[src["pair_id"].astype(int).isin(kept)].reset_index(drop=True)
    if MAX_ROWS:
        src = src.head(MAX_ROWS)
    rows = []
    for _, r in src.iterrows():
        base = {c: r.get(c, "") for c in CARRY_COLS}
        rows.append({**base, "side": "pos", "question": str(r["orig_question_body"])})
        rows.append({**base, "side": "neg", "question": str(r["false_premise_question"])})
    return pd.DataFrame(rows)


def main():
    print(f"INPUT_FILE: {INPUT_FILE}")
    print(f"KEPT_FILE: {KEPT_FILE}")
    print(f"OUTPUT_FILE: {OUTPUT_FILE}")
    print(f"MODEL_NAME: {MODEL_NAME} | REASONING_LEVEL: {REASONING_LEVEL}")
    print(f"MAX_ROWS (pairs): {MAX_ROWS or 'all'} | MAX_SUBQ: {MAX_SUBQ}")

    if BAD_JSON_LOG.exists():
        BAD_JSON_LOG.unlink()

    if OUTPUT_FILE.exists():
        print(f"Resuming from checkpoint: {OUTPUT_FILE}")
        df = pd.read_parquet(OUTPUT_FILE)
    else:
        df = build_working_df()
    df = df.reset_index(drop=True)
    for col in OUT_COLS:
        if col not in df.columns:
            df[col] = ""
    df[OUT_COLS] = df[OUT_COLS].fillna("").astype(str)
    n = len(df)

    def pending(i):
        s = df.at[i, "decomp_status"]
        return s == "" or s in RETRY_STATUSES

    todo_pos = [i for i in range(n) if df.at[i, "side"] == "pos" and pending(i)]
    todo_neg = [i for i in range(n) if df.at[i, "side"] == "neg" and pending(i)]
    print(f"Rows: {n} | positives to decompose: {len(todo_pos)} | "
          f"negatives to decompose+label: {len(todo_neg)}")
    if not todo_pos and not todo_neg:
        atomic_write_parquet(df, OUTPUT_FILE)
        print("Nothing to do.")
        return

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
    sys_prefix = f"Reasoning: {REASONING_LEVEL}\n\n"

    def run_batches(todo, schema, build_user, system_prompt, handle, desc):
        sampling = SamplingParams(
            temperature=0.3, top_p=0.9, max_tokens=MAX_OUTPUT_TOKENS,
            structured_outputs=StructuredOutputsParams(json=schema),
        )
        processed = 0
        for start in tqdm(range(0, len(todo), BATCH_SIZE), desc=desc):
            chunk = todo[start:start + BATCH_SIZE]
            prompts = []
            for ridx in chunk:
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": build_user(df.iloc[ridx])},
                ]
                prompts.append(tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True))
            outputs = llm.generate(prompts, sampling_params=sampling, use_tqdm=False)
            for ridx, out in zip(chunk, outputs):
                handle(ridx, out.outputs[0].text.strip())
            processed += len(chunk)
            if processed >= FLUSH_EVERY:
                atomic_write_parquet(df, OUTPUT_FILE)
                processed = 0
        atomic_write_parquet(df, OUTPUT_FILE)

    def handle_pos(ridx, raw):
        try:
            obj = extract_flat_object(raw, "sub_questions")
            subqs = [str(q).strip() for q in obj.get("sub_questions", [])]
            problem = validate_list(subqs)
            if problem:
                raise ValueError(problem)
            df.at[ridx, "sub_questions"] = json.dumps(subqs, ensure_ascii=False)
            df.at[ridx, "answers"] = json.dumps(["yes"] * len(subqs))
            df.at[ridx, "decomp_status"] = "ok"
        except Exception as e:
            log_bad(ridx, df.at[ridx, "pair_id"], raw, e, "pos")
            df.at[ridx, "decomp_status"] = ("invalid" if isinstance(e, ValueError)
                                        else "parse_failed")

    def handle_neg(ridx, raw):
        try:
            obj = extract_flat_object(raw, "sub_questions")
            items = obj.get("sub_questions", [])
            if not isinstance(items, list):
                raise ValueError("sub_questions not a list")
            subqs = [str(it.get("question", "")).strip() for it in items]
            answers = [str(it.get("answer", "")).strip().lower() for it in items]
            problem = validate_list(subqs)
            if problem:
                raise ValueError(problem)
            if any(a not in ("yes", "no") for a in answers):
                raise ValueError("label outside yes/no")
            row = df.iloc[ridx]
            problem = reason_leak_problem(
                subqs, row["question"],
                str(row.get("negation_answer", "")) + " " + str(row.get("fp_reason", "")))
            if problem:
                raise ValueError(problem)
            df.at[ridx, "sub_questions"] = json.dumps(subqs, ensure_ascii=False)
            df.at[ridx, "answers"] = json.dumps(answers)
            df.at[ridx, "decomp_status"] = ("ok" if "no" in answers
                                        else "no_false_premise_found")
        except Exception as e:
            log_bad(ridx, df.at[ridx, "pair_id"], raw, e, "neg")
            df.at[ridx, "decomp_status"] = ("invalid" if isinstance(e, ValueError)
                                        else "parse_failed")

    if todo_pos:
        run_batches(todo_pos, POS_JSON_SCHEMA, build_pos_user_text,
                    sys_prefix + PASS_POS_PROMPT, handle_pos, "PassP-Positive")
    if todo_neg:
        run_batches(todo_neg, NEG_JSON_SCHEMA, build_neg_user_text,
                    sys_prefix + PASS_NEG_PROMPT, handle_neg, "PassN-Negative")

    print("\nDone.")
    print(f"decomp_status counts: {df['decomp_status'].value_counts(dropna=False).to_dict()}")
    ok = df[df["decomp_status"] == "ok"]
    if len(ok):
        counts = ok["sub_questions"].map(lambda s: len(json.loads(s)))
        print(f"subquestions per question: mean {counts.mean():.2f} | "
              f"dist {counts.value_counts().sort_index().to_dict()}")
        negs = ok[ok["side"] == "neg"]
        if len(negs):
            parsed = negs["answers"].map(json.loads)
            nos = parsed.map(lambda a: a.count("no"))
            print(f"'no' labels per negative: mean {nos.mean():.2f} | "
                  f"dist {nos.value_counts().sort_index().to_dict()}")
            flip = parsed.map(lambda a: a.index("no"))
            print(f"first-'no' position: dist {flip.value_counts().sort_index().to_dict()}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
