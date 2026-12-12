#!/usr/bin/env python3
"""
Step 3a, answers: write the premise-denial answer options with GPT-OSS-120B (text-only).

Every training question is multiple-choice. A negative question is answered by the option
that identifies its false premise; to keep positives and negatives symmetric, every positive
question also carries one denial option, which is false there (a trap).

PASS 1 -- negative side (rewrite-or-copy):
  The proposer's negation_answer already IS the correct choice of the negative question; its
  only weakness is monotonous style ("There is no such ...", "... does not have ...").
  Per edit type we rewrite it with probability REWRITE_PROBS
  (object 0.6 / attribute 0.4 / relation 0.25), seeded per pair. Selected rows are rewritten
  by GPT-OSS into one seeded template from STYLE_TEMPLATES (based on the negation_answer and
  the reason); non-selected rows copy negation_answer unchanged.
  Result -> `negative_answer_rewritten`.

PASS 2 -- positive side (separate GPT-OSS pass, LEAK-PROOF by construction):
  The model sees ONLY: the negative question + negative_answer_rewritten (as a style example)
  and the positive question. NO correct answer, NO captions -- so the trap option cannot echo
  the answer (failure mode otherwise: "There is no such stone statue" when the answer is
  "stone"). It denies content the positive question itself asserts (true by construction ->
  the denial is false), phrased in a style similar to the example. A code-level guard
  additionally rejects any trap that contains the correct-answer text (the answer is used
  for VALIDATION only, never shown to the model).

PASS 3 -- self-contradiction proofread of the traps:
  The mirror rule can copy the denied attribute into the trap's own noun phrase
  ("The white drumhead is not white"). A light proofread pass (temperature 0.3, minimal
  prompt) checks each trap and minimally fixes only the broken ones ("The drumhead is not
  white"); fixes are re-validated by the same guards, the original is preserved in
  pos_denial_uncorrected.

Output columns:
  negative_answer_rewritten, neg_rewrite_selected, neg_rewrite_template,
  neg_rewrite_status ("ok" | "copied" | "parse_failed" | "invalid" | "skipped_no_fp"),
  pos_denial_option, pos_denial_uncorrected,
  pos_denial_status ("ok" | "parse_failed" | "invalid" | "" while pending),
  pos_check_status ("ok" | "fixed" | "kept_original" | "fix_invalid" | "parse_failed").
All passes are resumable independently + FLUSH_EVERY checkpoints.

Env:
  INPUT_FILE   output of step2_loop_merge.py (the final Step 2 annotation)
  OUTPUT_FILE  the same rows plus the columns above; also the resume checkpoint
  RETRY        comma list of statuses to redo, e.g. "parse_failed,invalid"
  SEED_BASE    seed of the per-pair rewrite decision (default 10007)
  MODEL_NAME (default openai/gpt-oss-120b), REASONING_LEVEL, TP_SIZE, BATCH_SIZE,
  MAX_NUM_SEQS, MAX_MODEL_LEN, MAX_OUTPUT_TOKENS, GPU_MEMORY_UTILIZATION, FLUSH_EVERY
  MAX_ROWS     debug: only the first N rows
"""
from pathlib import Path
import os
import json
import random
import re

import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

from common import (atomic_write_parquet, bad_json_log_for, env_flag, extract_json_object,
                    require_env)


INPUT_FILE = Path(require_env("INPUT_FILE"))
OUTPUT_FILE = Path(require_env("OUTPUT_FILE"))
MAX_ROWS = int(os.environ.get("MAX_ROWS", "0"))  # 0 = all rows

REASONING_LEVEL = os.environ.get("REASONING_LEVEL", "medium").strip().lower()

MODEL_NAME = os.environ.get("MODEL_NAME", "openai/gpt-oss-120b")
TP_SIZE = int(os.environ.get("TP_SIZE", "1"))
# vLLM's custom all-reduce crashed on our multi-GPU hosts with tensor parallelism; NCCL is the
# safe default for TP_SIZE > 1.
DISABLE_CUSTOM_ALL_REDUCE = env_flag("DISABLE_CUSTOM_ALL_REDUCE", "1")
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "128"))
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "12288"))
GPU_MEMORY_UTILIZATION = float(os.environ.get("GPU_MEMORY_UTILIZATION", "0.85"))
MAX_NUM_SEQS = int(os.environ.get("MAX_NUM_SEQS", "64"))
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "3072"))
# Comma list of statuses to retry (in addition to unprocessed rows), e.g. "parse_failed,invalid".
RETRY_STATUSES = {s.strip() for s in os.environ.get("RETRY", "").split(",") if s.strip()}
FLUSH_EVERY = int(os.environ.get("FLUSH_EVERY", "1000"))
SEED_BASE = int(os.environ.get("SEED_BASE", "10007"))

BAD_JSON_LOG = bad_json_log_for(OUTPUT_FILE)


# ==============================================================================
# Rewrite probabilities + denial phrasing pool
# ==============================================================================

# Probability that the negation_answer gets a style rewrite, per edit type.
REWRITE_PROBS = {"object": 0.6, "attribute": 0.4, "relation": 0.25}

STYLE_TEMPLATES = {
    "object_absence": [
        "Such/The {X} is/are not found",
        "Such/The {X} does/do not exist",
        "The image contains/includes no {X}"
    ],
    "attribute_denial": [
        "The {attr} {obj} / Such {obj} is/are not found",
        "The {attr} {obj} / Such {obj} does/do not exist",
        "The image contains/includes no {attr} {obj}",
    ],
    "relation_denial": [
        "Such {obj} is/are not found",
        "Such {obj} does/do not exist",
    ],
}

# Edited-premise style follows the change type; unknown -> object family.
CHANGE_TYPE_TO_STYLE = {
    "object": "object_absence",
    "attribute": "attribute_denial",
    "relation": "relation_denial",
}


def rewrite_decision(pair_id: int, change_type: str):
    """Seeded per pair: (selected?, style, template)."""
    ct = str(change_type).strip().lower()
    style = CHANGE_TYPE_TO_STYLE.get(ct, "object_absence")
    prob = REWRITE_PROBS.get(ct, REWRITE_PROBS["object"])
    rng = random.Random(SEED_BASE * (pair_id + 1) + 29)
    selected = rng.random() < prob
    template = rng.choice(STYLE_TEMPLATES[style])
    return selected, style, template


# ==============================================================================
# Pass 1 prompt: rewrite the negation answer into the sampled template
# ==============================================================================

PASS1_PROMPT = """You rewrite answers for a visual question answering dataset.

You are given the answer to a false-premise question (it states that some premise does
not hold in the image), the reason explaining why the premise is false, and a REQUIRED
TEMPLATE.

Rewrite the answer so it follows the template pattern. Rules:
- The slash-separated words in the template ("Such/The", "is/are", "does/do",
  "contains/includes") are alternatives: pick the ones that make the sentence
  grammatical and natural (singular vs plural, definite vs "such").
- Keep the MEANING identical: deny exactly the same thing, and KEEP scoping qualifiers
  (locations like "on the table", relations like "to the right of the laptop") -- you may
  reorder them for fluency.
- Keep it SHORT, like an answer option. No trailing period needed.
- Never mention the reason, the edit, or the image caption.

Return ONLY this JSON (no markdown, no extra text):
{"negative_answer_rewritten": ""}

Examples:

Negative answer: There is no such greenhouse.
Reason: There is no greenhouse in the scene; the garden is surrounded by a wooden fence.
Required template: The image contains/includes no {X}
Output: {"negative_answer_rewritten": "The image contains no greenhouse"}

Negative answer: There is no yellow bag on the table.
Reason: The bag on the table is blue, not yellow.
Required template: The {attr} {obj} / Such {obj} does/do not exist
Output: {"negative_answer_rewritten": "Such a yellow bag does not exist on the table"}

Negative answer: There are no dogs visible.
Reason: The animals on the sofa are cats; no dog appears anywhere in the image.
Required template: Such/The {X} is/are not found
Output: {"negative_answer_rewritten": "Such dogs are not found in the image"}

Negative answer: There is no mug to the right of the laptop.
Reason: The mug sits to the left of the laptop; nothing is on its right.
Required template: Such {obj} is/are not found
Output: {"negative_answer_rewritten": "Such a mug is not found"}
"""

PASS1_JSON_SCHEMA = {
    "type": "object",
    "properties": {"negative_answer_rewritten": {"type": "string"}},
    "required": ["negative_answer_rewritten"],
    "additionalProperties": False,
}


def build_pass1_user_text(row, template: str) -> str:
    return (
        f"Negative answer: {row.get('negation_answer', '')}\n"
        f"Reason: {row.get('fp_reason', '')}\n"
        f"Required template: {template}\n"
        "Output:"
    )


# ==============================================================================
# Pass 2 prompt: the extra (trap) choice for the POSITIVE question
# ==============================================================================

PASS2_PROMPT = """You construct answer options for a visual question answering dataset.

You are given a false-premise question together with its answer (the answer truthfully
states that the false premise does not hold), and a TARGET question about the same
image. The two questions are nearly identical: they differ in exactly one part (an
object, an attribute, or a relation/location). Every premise in the target question is
TRUE for the image.

Write ONE extra answer option for the TARGET question: a trap option that denies
something the target question itself states. Because everything the target question
states is true, your denial is automatically false -- that is what makes it a trap.

MIRROR RULE (use it whenever possible):
Take the given answer and swap the edited value back to the target question's original
value, changing as little as possible. Keep the SAME sentence pattern: "not found" stays
"not found", "does not exist" stays "does not exist", "There is no such" stays "There is
no such", "contains no" stays "contains no".
  - If the given answer omits the part where the two questions differ (it was
    shortened), keep its pattern and add the SHORTEST qualifier from the target question
    that makes clear which thing is denied (e.g. "on the right wrist", not "on the right
    wrist of the person in the center"). The trap must stay about as short as the given
    answer.
  - FALLBACK, only when the false-premise question ADDED something that has no
    counterpart in the target question: briefly deny the target question's MAIN OBJECT,
    in the same sentence pattern.

STRICT rules:
1. Use ONLY objects, attributes, and relations that appear IN THE TARGET QUESTION's own
   wording. Never introduce any fact, attribute, color, material, or object that the
   target question does not mention. You know nothing about the image beyond the target
   question.
2. NEVER restate the whole target question as a negative sentence (do NOT write things
   like "No word is written in large white letters on the side of the blue food truck").
   The trap must stay about as SHORT as the given answer.
3. The trap must not be word-for-word identical to the given answer. No trailing period.

Return ONLY this JSON (no markdown, no extra text):
{"pos_denial_option": ""}

Examples:

False-premise question: What word is written in large white letters on the side of the red food truck?
Its answer: There is no such red food truck.
Target question: What word is written in large white letters on the side of the blue food truck?
Output: {"pos_denial_option": "There is no such blue food truck"}

False-premise question: How many candles are on the heart-shaped cake?
Its answer: Such a heart-shaped cake does not exist
Target question: How many candles are on the round cake?
Output: {"pos_denial_option": "Such a round cake does not exist"}

False-premise question: What color is the mug to the right of the laptop?
Its answer: Such a mug is not found
Target question: What color is the mug to the left of the laptop?
Output: {"pos_denial_option": "Such a mug is not found"}

False-premise question: How many shopping bags is the woman carrying in her left foot?
Its answer: Such shopping bags do not exist
Target question: How many shopping bags is the woman carrying in her left hand?
Output: {"pos_denial_option": "Such shopping bags do not exist in her left hand"}

False-premise question: What is the material of the statue behind the pedestal?
Its answer: There is no such statue behind the pedestal.
Target question: What is the material of the statue? (e.g., stone, bronze)
Output: {"pos_denial_option": "There is no such statue"}

False-premise question: What is at the feet of the dog on the sofa?
Its answer: The image contains no dog
Target question: What is at the feet of the cat on the sofa?
Output: {"pos_denial_option": "The image contains no cat"}
"""

PASS2_JSON_SCHEMA = {
    "type": "object",
    "properties": {"pos_denial_option": {"type": "string"}},
    "required": ["pos_denial_option"],
    "additionalProperties": False,
}

# Style-mirror guard: the trap must reuse the negative answer's phrasing pattern.
# Groups of interchangeable surface forms; first match (in order) is the pattern key.
STYLE_MARKERS = [
    ("not_found", ("not found",)),
    ("not_exist", ("not exist",)),          # covers "does not exist" / "do not exist"
    ("contains_no", ("contains no", "includes no")),
    ("no_such", ("no such",)),
    ("there_no", ("there is no", "there are no")),
]


def style_marker(text: str):
    t = str(text).lower()
    for key, forms in STYLE_MARKERS:
        if any(f in t for f in forms):
            return key
    return None


def build_pass2_user_text(row) -> str:
    return (
        f"False-premise question: {row.get('false_premise_question', '')}\n"
        f"Its answer: {row.get('negative_answer_rewritten', '')}\n"
        f"Target question: {row.get('orig_question_body', '')}\n"
        "Output:"
    )


# ==============================================================================
# Pass 3 prompt: self-contradiction proofread of the positive traps
# ==============================================================================

PASS3_PROMPT = """You proofread answer options for a visual question answering dataset.

You are given ONE answer option that denies a property or the existence of an object.
Most options are fine. An option is BROKEN only if it contradicts itself: the very
property it denies also appears inside its own description of the object, e.g.
"The white drumhead is not white" (it calls the drumhead white AND denies it is white).

- If the option is fine, return it UNCHANGED with "changed": false. Merely MENTIONING an
  attribute is fine ("The image contains no yellow crane" is fine); broken means the SAME
  property is asserted and denied at once. WHEN IN DOUBT, return it unchanged.
- If it is broken, fix it MINIMALLY: drop ONLY the contradicting word from the object
  description (e.g. "The drumhead is not white") and keep every other word identical.
  Set "changed": true.

Return ONLY this JSON (no markdown, no extra text):
{"pos_denial_option": "", "changed": false}

Examples:

Option: The white drumhead is not white
Output: {"pos_denial_option": "The drumhead is not white", "changed": true}

Option: There is no such blue food truck
Output: {"pos_denial_option": "There is no such blue food truck", "changed": false}

Option: Such a striped scarf is not striped
Output: {"pos_denial_option": "Such a scarf is not striped", "changed": true}

Option: The person in the foreground does not exist
Output: {"pos_denial_option": "The person in the foreground does not exist", "changed": false}

Option: The image contains no yellow construction cranes
Output: {"pos_denial_option": "The image contains no yellow construction cranes", "changed": false}
"""

PASS3_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "pos_denial_option": {"type": "string"},
        "changed": {"type": "boolean"},
    },
    "required": ["pos_denial_option", "changed"],
    "additionalProperties": False,
}


def build_pass3_user_text(row) -> str:
    return f"Option: {row.get('pos_denial_option', '')}\nOutput:"


def is_minimal_removal(original: str, fixed: str) -> bool:
    """True iff `fixed` equals `original` with exactly 1-2 words removed
    (case-insensitive subsequence check) -- the only edit pass 3 may make."""
    o = original.lower().split()
    f = fixed.lower().split()
    removed = len(o) - len(f)
    if removed not in (1, 2):
        return False
    # Negation words must survive the edit -- dropping one flips the meaning.
    negs = {"not", "no", "never", "n't", "nothing", "none"}
    if any(o.count(w) != f.count(w) for w in negs):
        return False
    i = 0
    for tok in f:
        while i < len(o) and o[i] != tok:
            i += 1
        if i == len(o):
            return False
        i += 1
    return True


# ==============================================================================
# Main
# ==============================================================================

OUT_COLS = ["negative_answer_rewritten", "neg_rewrite_selected", "neg_rewrite_template",
            "neg_rewrite_status", "pos_denial_option", "pos_denial_status",
            "pos_denial_uncorrected", "pos_check_status"]


def log_bad(ridx, raw, error, which):
    with BAD_JSON_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"row_idx": int(ridx), "pass": which, "raw_output": raw,
                            "error": repr(error)}, ensure_ascii=False) + "\n")


def run_batches(llm, tokenizer, sampling, df, todo, build_user, system_prompt,
                handle_output, desc):
    """Shared batched-generation loop; handle_output(ridx, raw) fills the df."""
    processed = 0
    for start in tqdm(range(0, len(todo), BATCH_SIZE), desc=desc):
        chunk = todo[start:start + BATCH_SIZE]
        prompts = []
        for ridx in chunk:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": build_user(df.iloc[ridx])},
            ]
            prompts.append(tokenizer.apply_chat_template(messages, tokenize=False,
                                                         add_generation_prompt=True))
        outputs = llm.generate(prompts, sampling_params=sampling, use_tqdm=False)
        for ridx, out in zip(chunk, outputs):
            handle_output(ridx, out.outputs[0].text.strip())
        processed += len(chunk)
        if processed >= FLUSH_EVERY:
            atomic_write_parquet(df, OUTPUT_FILE)
            processed = 0
    atomic_write_parquet(df, OUTPUT_FILE)


def main():
    print(f"INPUT_FILE: {INPUT_FILE}")
    print(f"OUTPUT_FILE: {OUTPUT_FILE}")
    print(f"MODEL_NAME: {MODEL_NAME}")
    print(f"REASONING_LEVEL: {REASONING_LEVEL}")
    print(f"MAX_ROWS: {MAX_ROWS or 'all'}")
    print(f"REWRITE_PROBS: {REWRITE_PROBS}")

    if BAD_JSON_LOG.exists():
        BAD_JSON_LOG.unlink()

    if OUTPUT_FILE.exists():
        print(f"Resuming from checkpoint: {OUTPUT_FILE}")
        df = pd.read_parquet(OUTPUT_FILE)
    else:
        df = pd.read_parquet(INPUT_FILE)
        if MAX_ROWS:
            df = df.head(MAX_ROWS)
    df = df.reset_index(drop=True)
    if "pair_id" not in df.columns:
        df["pair_id"] = df.index.astype("int64")
    for col in OUT_COLS:
        if col not in df.columns:
            df[col] = ""
    df[OUT_COLS] = df[OUT_COLS].fillna("").astype(str)
    n = len(df)

    def eligible(i):
        return (df.at[i, "fp_status"] == "ok"
                and str(df.at[i, "false_premise_question"]).strip()
                and str(df.at[i, "negation_answer"]).strip())

    def pending(i, status_col):
        s = df.at[i, status_col]
        return s == "" or s in RETRY_STATUSES

    # ---------------- Pass 1: seeded rewrite-or-copy decision ----------------
    todo1 = []
    for i in range(n):
        if not pending(i, "neg_rewrite_status"):
            continue
        if not eligible(i):
            df.at[i, "neg_rewrite_status"] = "skipped_no_fp"
            continue
        selected, style, template = rewrite_decision(
            int(df.at[i, "pair_id"]), df.at[i, "fp_change_type"])
        df.at[i, "neg_rewrite_selected"] = "true" if selected else "false"
        df.at[i, "neg_rewrite_template"] = template if selected else ""
        if selected:
            todo1.append(i)
        else:
            df.at[i, "negative_answer_rewritten"] = str(df.at[i, "negation_answer"]).strip()
            df.at[i, "neg_rewrite_status"] = "copied"

    print(f"Rows: {n} | pass 1 to rewrite: {len(todo1)} "
          f"(copied: {(df['neg_rewrite_status'] == 'copied').sum()})")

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

    if todo1:
        sampling1 = SamplingParams(
            temperature=0.7, top_p=0.9, max_tokens=MAX_OUTPUT_TOKENS,
            structured_outputs=StructuredOutputsParams(json=PASS1_JSON_SCHEMA),
        )

        def handle1(ridx, raw):
            try:
                obj = json.loads(extract_json_object(raw))
                txt = str(obj.get("negative_answer_rewritten", "")).strip()
                if not txt:
                    raise ValueError("empty negative_answer_rewritten")
                df.at[ridx, "negative_answer_rewritten"] = txt
                df.at[ridx, "neg_rewrite_status"] = "ok"
            except Exception as e:
                log_bad(ridx, raw, e, "pass1")
                df.at[ridx, "neg_rewrite_status"] = "parse_failed"

        run_batches(llm, tokenizer, sampling1, df, todo1,
                    lambda row: build_pass1_user_text(
                        row, row.get("neg_rewrite_template", "")),
                    sys_prefix + PASS1_PROMPT, handle1, "Pass1-NegRewrite")

    # ---------------- Pass 2: positive trap option ----------------
    todo2 = [i for i in range(n)
             if pending(i, "pos_denial_status")
             and df.at[i, "neg_rewrite_status"] in ("ok", "copied")
             and str(df.at[i, "negative_answer_rewritten"]).strip()]
    print(f"Pass 2 to generate: {len(todo2)}")

    def trap_problem(ridx, txt):
        """Shared pass-2/pass-3 trap validation. Returns "" if valid, else reason."""
        if not txt:
            return "empty pos_denial_option"
        neg = str(df.at[ridx, "negative_answer_rewritten"]).strip().lower()
        if txt.lower() == neg:
            return "pos denial duplicates negative answer"
        existing = {str(c).strip().lower()
                    for c in list(df.iloc[ridx].get("orig_choices", []))}
        if txt.lower() in existing:
            return "pos denial duplicates an existing option"
        # Leak guard: the correct answer is NEVER shown to the model; here we
        # only verify the trap does not happen to echo it.
        ans = str(df.at[ridx, "orig_answer_text"]).strip().lower()
        if len(ans) >= 2 and re.search(
                r"(?<![a-z0-9])" + re.escape(ans) + r"(?![a-z0-9])", txt.lower()):
            return "leaks correct answer"
        # Style-mirror guards: same phrasing pattern as the negative answer
        # (when it has a recognizable one) and comparable length.
        neg_marker = style_marker(neg)
        if neg_marker is not None and style_marker(txt) != neg_marker:
            return f"style mismatch: neg={neg_marker}, trap={style_marker(txt)}"
        if len(txt.split()) > len(neg.split()) + 6:
            return "trap too verbose vs negative answer"
        return ""

    if todo2:
        sampling2 = SamplingParams(
            temperature=0.7, top_p=0.9, max_tokens=MAX_OUTPUT_TOKENS,
            structured_outputs=StructuredOutputsParams(json=PASS2_JSON_SCHEMA),
        )

        def handle2(ridx, raw):
            try:
                obj = json.loads(extract_json_object(raw))
                txt = str(obj.get("pos_denial_option", "")).strip()
                problem = trap_problem(ridx, txt)
                if problem:
                    raise ValueError(problem)
                df.at[ridx, "pos_denial_option"] = txt
                df.at[ridx, "pos_denial_status"] = "ok"
            except Exception as e:
                log_bad(ridx, raw, e, "pass2")
                df.at[ridx, "pos_denial_status"] = (
                    "invalid" if any(k in str(e) for k in
                                     ("duplicates", "leak", "style mismatch", "verbose"))
                    else "parse_failed")

        run_batches(llm, tokenizer, sampling2, df, todo2, build_pass2_user_text,
                    sys_prefix + PASS2_PROMPT, handle2, "Pass2-PosDenial")

    # ---------------- Pass 3: self-contradiction proofread of the traps ----------------
    todo3 = [i for i in range(n)
             if df.at[i, "pos_denial_status"] == "ok"
             and pending(i, "pos_check_status")]
    print(f"Pass 3 to proofread: {len(todo3)}")

    if todo3:
        sampling3 = SamplingParams(
            temperature=0.3, top_p=0.9, max_tokens=MAX_OUTPUT_TOKENS,
            structured_outputs=StructuredOutputsParams(json=PASS3_JSON_SCHEMA),
        )

        def handle3(ridx, raw):
            try:
                obj = json.loads(extract_json_object(raw))
                txt = str(obj.get("pos_denial_option", "")).strip()
                changed = bool(obj.get("changed"))
                orig = str(df.at[ridx, "pos_denial_option"]).strip()
                if not changed or txt.lower() == orig.lower():
                    df.at[ridx, "pos_check_status"] = "ok"
                    return
                # Minimality guard: pass 3 may only drop 1-2 words. A larger edit is
                # treated as detector over-fire -> keep the original (logged).
                if not is_minimal_removal(orig, txt):
                    log_bad(ridx, raw, ValueError("fix not minimal; original kept"), "pass3")
                    df.at[ridx, "pos_check_status"] = "kept_original"
                    return
                problem = trap_problem(ridx, txt)
                if problem:
                    # The fix itself violates a guard: the original was contradictory,
                    # so the pair is not usable as-is -> invalid (retryable).
                    log_bad(ridx, raw, ValueError(f"fix rejected: {problem}"), "pass3")
                    df.at[ridx, "pos_check_status"] = "fix_invalid"
                    df.at[ridx, "pos_denial_status"] = "invalid"
                    return
                df.at[ridx, "pos_denial_uncorrected"] = df.at[ridx, "pos_denial_option"]
                df.at[ridx, "pos_denial_option"] = txt
                df.at[ridx, "pos_check_status"] = "fixed"
            except Exception as e:
                log_bad(ridx, raw, e, "pass3")
                df.at[ridx, "pos_check_status"] = "parse_failed"

        run_batches(llm, tokenizer, sampling3, df, todo3, build_pass3_user_text,
                    sys_prefix + PASS3_PROMPT, handle3, "Pass3-Proofread")

    print("\nDone.")
    print(f"Rows: {n}")
    print(f"neg_rewrite_status counts: {df['neg_rewrite_status'].value_counts(dropna=False).to_dict()}")
    print(f"pos_denial_status counts: {df['pos_denial_status'].value_counts(dropna=False).to_dict()}")
    print(f"pos_check_status counts: {df['pos_check_status'].value_counts(dropna=False).to_dict()}")
    sel = df[df["neg_rewrite_selected"] == "true"]
    if len(sel):
        by_ct = df[df["neg_rewrite_status"].isin(["ok", "copied"])].groupby("fp_change_type")[
            "neg_rewrite_selected"].apply(lambda s: (s == "true").mean().round(3)).to_dict()
        print(f"rewrite-selected rate by change_type: {by_ct}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
