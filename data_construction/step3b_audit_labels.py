#!/usr/bin/env python3
"""
Step 3b, golden verification Q&As: audit + repair the NEGATIVE-side check labels.

Motivation: the decomposition pass (step3b_decompose.py) states its scoping convention by
example only and applies it inconsistently -- checks that DROP the edited entity ("Is there
trim along the leading edge?" when only the parachute was edited) are sometimes
cascade-labeled "no" although the underlying thing exists in the image.

This step re-adjudicates each negative row with GPT-OSS-120B under EXPLICIT scope semantics
(below), using the pair's verified facts as ground truth: fp_reason + negation_answer (the
single edit), the positive twin's question and premise checks (all true of the image), and
the region/global captions.

Label semantics enforced:
  R1. Judge each check AS WRITTEN against the actual scene.
  R2. The actual scene = the positive question's premises (all true) with exactly ONE edit
      applied, described by the reason.
  R3. "no" ONLY if the check asserts the edited/nonexistent thing, or its text explicitly
      anchors to it ("the harp", "on the harp").
  R4. A check that drops the edited entity and asks about something real is "yes" -- even
      if it appears after a "no" in the list.
  R5. A referent chain anchored to a nonexistent entity fails -> "no"
      ("Does the kite's tail have a color?" when there is no kite).

Output: the negative rows of INPUT_FILE plus answers_audited (json), audit_status
("ok" | "skipped" | "invalid" | "parse_failed" | "no_false_premise_left"), audit_n_changed,
audit_notes (json, per-changed-check reasons). Rows relabeled to zero "no" are QUARANTINED
(audit_status=no_false_premise_left), never auto-kept: that verdict disputes the false
premise itself, and step3b_finalize_checks.py drops those pairs.

Data-parallel sharding: run N_SHARDS single-GPU workers concurrently, each on its own GPU
(CUDA_VISIBLE_DEVICES=k SHARD_ID=k N_SHARDS=4 ...). Each worker writes its own checkpoint,
<OUTPUT_FILE stem>_shard<k>of<N>.parquet; merge them with step3b_merge_shards.py.
gpt-oss-120b fits on one large GPU, and one worker per GPU is much faster than tensor
parallelism.

Env:
  INPUT_FILE       output of step3b_decompose.py
  ANNOTATION_FILE  output of step2_loop_merge.py (source of the captions)
  OUTPUT_FILE      audited negative rows; also the resume checkpoint
  AUDIT_SCOPE      all (default) | suspicious (only rows flagged by the heuristic below)
  N_SHARDS, SHARD_ID   data-parallel sharding (default: one worker)
  RETRY            comma list of statuses to redo, e.g. "invalid,parse_failed"
  PAIR_IDS         debug: comma list of pair ids to audit
  MAX_ROWS         debug: only the first N targeted rows
  MODEL_NAME (default openai/gpt-oss-120b), REASONING_LEVEL, TP_SIZE, BATCH_SIZE,
  MAX_NUM_SEQS, MAX_MODEL_LEN, MAX_OUTPUT_TOKENS, GPU_MEMORY_UTILIZATION, FLUSH_EVERY
"""
from pathlib import Path
import json
import os
import re

import pandas as pd
from tqdm import tqdm

from common import atomic_write_parquet, bad_json_log_for, env_flag, require_env


INPUT_FILE = Path(require_env("INPUT_FILE"))
ANNOTATION_FILE = Path(require_env("ANNOTATION_FILE"))
AUDIT_SCOPE = os.environ.get("AUDIT_SCOPE", "all").strip().lower()
MAX_ROWS = int(os.environ.get("MAX_ROWS", "0"))
N_SHARDS = int(os.environ.get("N_SHARDS", "1"))
SHARD_ID = int(os.environ.get("SHARD_ID", "0"))
OUTPUT_FILE = Path(require_env("OUTPUT_FILE"))
if N_SHARDS > 1:
    OUTPUT_FILE = OUTPUT_FILE.with_name(
        f"{OUTPUT_FILE.stem}_shard{SHARD_ID}of{N_SHARDS}{OUTPUT_FILE.suffix}")
BAD_JSON_LOG = bad_json_log_for(OUTPUT_FILE)

MODEL_NAME = os.environ.get("MODEL_NAME", "openai/gpt-oss-120b")
TP_SIZE = int(os.environ.get("TP_SIZE", "1"))
# vLLM's custom all-reduce crashed on our multi-GPU hosts with tensor parallelism; NCCL is the
# safe default for TP_SIZE > 1.
DISABLE_CUSTOM_ALL_REDUCE = env_flag("DISABLE_CUSTOM_ALL_REDUCE", "1")
REASONING_LEVEL = os.environ.get("REASONING_LEVEL", "medium").strip().lower()
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "256"))
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "8192"))
GPU_MEMORY_UTILIZATION = float(os.environ.get("GPU_MEMORY_UTILIZATION", "0.85"))
MAX_NUM_SEQS = int(os.environ.get("MAX_NUM_SEQS", "128"))
# The audit reasons at length per check before the final JSON -- a small budget starves the
# reasoning and the JSON never arrives.
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "4096"))
RETRY_STATUSES = {s.strip() for s in os.environ.get("RETRY", "").split(",") if s.strip()}
FLUSH_EVERY = int(os.environ.get("FLUSH_EVERY", "2000"))
CAPTION_CHAR_CAP = 500

# ==============================================================================
# Heuristic triage (AUDIT_SCOPE=suspicious): a "no" check that never
# references any word unique to the negative question cannot be asserting the
# edit — candidate mislabel.
# ==============================================================================

_STOP = set("a an the is are does do of in on to and or with for at there this that it its".split())


def _words(t):
    return {w for w in re.findall(r"[a-z]+", str(t).lower()) if w not in _STOP and len(w) >= 3}


def _pfx(ws):
    return {w[:4] for w in ws}


def is_suspicious(row) -> bool:
    edit = _pfx(_words(row["question"]) - _words(row["orig_question_body"]))
    for q, a in zip(json.loads(row["sub_questions"]), json.loads(row["answers"])):
        if a == "no" and not (_pfx(_words(q)) & edit):
            return True
    return False


# ==============================================================================
# Judge prompt
# ==============================================================================

SYSTEM_PROMPT = """You audit yes/no labels on visual verification checks.

A question about an image contains exactly ONE false premise (one edited or invented
detail). You are given: the question, its checks with their CURRENT labels, and trusted
facts about what the image actually shows (the original true question, its true premises,
the reason describing the edit, and scene descriptions).

Decide the CORRECT label for every check using these rules:
R1. Judge each check AS WRITTEN against the actual scene.
R2. The actual scene satisfies every premise of the original question; exactly one detail
    was edited, described by the reason.
R3. Label "no" ONLY when the check's OWN WORDING names the edited or nonexistent detail:
    the entity itself ("the beaker"), its possessive ("the beaker's rim"), or an explicit
    attachment ("on the beaker", "behind the beaker").
R4. EVERY other check is judged by what the scene contains. If the asked-about thing
    exists in the scene — even though an earlier check attached it to the edited entity —
    the label is "yes". Definite references like "the marking", "the bands", "the trim"
    refer to the REAL scene object (the one from the original question), NOT to the failed
    attachment of an earlier check. Never propagate an earlier "no" forward.
R5. Only if the asked-about thing exists nowhere in the scene at all is the label "no".

Return ONLY JSON: {"labels": [{"label": "yes", "why": "..."}, ...]} — one item per check,
same order, "why" at most 15 words (write "agree" if you keep the current label).

Example 1:

Question: "What is the pattern on the curtains behind the harp?"
Reason: There is no harp; a piano stands in that corner.
Original true question: "What is the pattern on the curtains behind the piano?"
True premises: curtains exist; the curtains are behind the piano; the curtains have a pattern.
Checks with current labels:
1. Is there a harp? -> no
2. Are there curtains? -> yes
3. Are the curtains behind the harp? -> no
4. Do the curtains have a pattern? -> no
Output: {"labels": [
 {"label": "no", "why": "agree"},
 {"label": "yes", "why": "agree"},
 {"label": "no", "why": "agree"},
 {"label": "yes", "why": "curtains and their pattern exist; check does not mention the harp"}]}

Example 2 (definite references de-scope to the real object; never propagate a "no" forward):

Question: "What is the maximum temperature in degrees marked on the kettle?"
Reason: There is no kettle; only a glass teapot with temperature markings is present.
Original true question: "What is the maximum temperature in degrees marked on the teapot?"
True premises: a teapot exists; the teapot has temperature markings; the markings are in degrees.
Checks with current labels:
1. Is there a kettle? -> no
2. Is there a temperature marking on the kettle? -> no
3. Is the marking in degrees? -> no
Output: {"labels": [
 {"label": "no", "why": "agree"},
 {"label": "no", "why": "agree"},
 {"label": "yes", "why": "the teapot's marking is in degrees; check does not name the kettle"}]}"""


MAX_SUBQ = int(os.environ.get("MAX_SUBQ", "8"))

# ONE schema for every request. A per-request schema (minItems=maxItems=n) forces
# a distinct grammar per row, which fragments vLLM's batching.
# The exact count is validated in Python right
# after parsing (mismatch -> "invalid", retryable), which is where it belongs.
LABELS_SCHEMA = {
    "type": "object",
    "properties": {
        "labels": {
            "type": "array", "minItems": 1, "maxItems": MAX_SUBQ,
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string", "enum": ["yes", "no"]},
                    "why": {"type": "string", "maxLength": 120},
                },
                "required": ["label", "why"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["labels"],
    "additionalProperties": False,
}


def build_user_text(row) -> str:
    checks = json.loads(row["sub_questions"])
    labels = json.loads(row["answers"])
    lines = [f'Question: "{row["question"]}"',
             f"Reason: {row['fp_reason']}",
             f"False-premise answer: {row['negation_answer']}",
             f'Original true question: "{row["orig_question_body"]}"']
    pos_subqs = row.get("pos_sub_questions", "")
    if pos_subqs:
        lines.append("True premises: " + "; ".join(json.loads(pos_subqs)))
    facts = []
    for c in ("region_caption", "region_attr_caption", "region_rel_caption", "global_caption"):
        t = str(row.get(c, "") or "").strip()
        if t:
            facts.append(t[:CAPTION_CHAR_CAP])
    if facts:
        lines.append("Scene descriptions: " + " | ".join(facts))
    lines.append("Checks with current labels:")
    for i, (q, a) in enumerate(zip(checks, labels), 1):
        lines.append(f"{i}. {q} -> {a}")
    lines.append("Output:")
    return "\n".join(lines)


# ==============================================================================
# Main
# ==============================================================================

OUT_COLS = ["answers_audited", "audit_status", "audit_n_changed", "audit_notes"]


def build_working_df() -> pd.DataFrame:
    bank = pd.read_parquet(INPUT_FILE)
    bank["pair_id"] = bank["pair_id"].astype(int)

    # positive twin's checks = true premises of the actual scene
    pos = bank[(bank["side"] == "pos") & (bank["decomp_status"] == "ok")]
    pos_map = dict(zip(pos["pair_id"], pos["sub_questions"]))
    bank["pos_sub_questions"] = bank["pair_id"].map(pos_map).fillna("")

    # captions from the Step 2 annotation; pair_id IS its row index
    anno = pd.read_parquet(ANNOTATION_FILE, columns=[
        "region_caption", "region_attr_caption", "region_rel_caption", "global_caption"])
    for c in anno.columns:
        bank[c] = bank["pair_id"].map(anno[c])

    neg = bank[(bank["side"] == "neg") & (bank["decomp_status"] == "ok")].copy()
    if AUDIT_SCOPE == "suspicious":
        neg["audit_target"] = neg.apply(is_suspicious, axis=1)
    else:
        neg["audit_target"] = True
    pair_ids_env = os.environ.get("PAIR_IDS", "").strip()
    if pair_ids_env:  # targeted testing on specific pairs
        wanted = {int(x) for x in pair_ids_env.split(",")}
        neg["audit_target"] &= neg["pair_id"].isin(wanted)
    print(f"neg rows ok: {len(neg)} | targeted ({AUDIT_SCOPE}"
          f"{'+PAIR_IDS' if pair_ids_env else ''}): {int(neg['audit_target'].sum())}")

    targeted = neg[neg["audit_target"]]
    if MAX_ROWS:
        targeted = targeted.head(MAX_ROWS)
        neg = neg[neg.index.isin(targeted.index) | ~neg["audit_target"]]
    neg.loc[~neg.index.isin(targeted.index), "audit_status"] = "skipped"
    return neg.reset_index(drop=True)


def main():
    print(f"INPUT: {INPUT_FILE}\nOUTPUT: {OUTPUT_FILE}")
    print(f"AUDIT_SCOPE: {AUDIT_SCOPE} | MAX_ROWS: {MAX_ROWS or 'all'} | MODEL: {MODEL_NAME}")

    if OUTPUT_FILE.exists():
        print(f"Resuming from checkpoint: {OUTPUT_FILE}")
        df = pd.read_parquet(OUTPUT_FILE)
    else:
        df = build_working_df()
    df = df.reset_index(drop=True)
    for c in OUT_COLS:
        if c not in df.columns:
            df[c] = 0 if c == "audit_n_changed" else ""
    for c in ("answers_audited", "audit_status", "audit_notes"):
        df[c] = df[c].fillna("").astype(str)
    # pandas 3 str-dtype columns reject int assignment — keep this one numeric
    df["audit_n_changed"] = pd.to_numeric(df["audit_n_changed"], errors="coerce").fillna(0).astype(int)

    todo = [i for i in range(len(df))
            if df.at[i, "audit_status"] == "" or df.at[i, "audit_status"] in RETRY_STATUSES]
    if N_SHARDS > 1:
        todo = [i for k, i in enumerate(todo) if k % N_SHARDS == SHARD_ID]
        print(f"shard {SHARD_ID}/{N_SHARDS}: {len(todo)} rows of this worker's share")
    print(f"rows: {len(df)} | to audit: {len(todo)}")
    if not todo:
        atomic_write_parquet(df, OUTPUT_FILE)
        print("Nothing to do.")
        return

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    llm = LLM(model=MODEL_NAME, tensor_parallel_size=TP_SIZE,
              disable_custom_all_reduce=DISABLE_CUSTOM_ALL_REDUCE,
              max_model_len=MAX_MODEL_LEN, max_num_seqs=MAX_NUM_SEQS,
              trust_remote_code=True, gpu_memory_utilization=GPU_MEMORY_UTILIZATION)
    sys_text = f"Reasoning: {REASONING_LEVEL}\n\n" + SYSTEM_PROMPT

    def log_bad(ridx, raw, err):
        with BAD_JSON_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"row_idx": int(ridx), "pair_id": int(df.at[ridx, "pair_id"]),
                                "raw_output": raw, "error": repr(err)},
                               ensure_ascii=False) + "\n")

    def extract_json(raw):
        text = raw.strip()
        idx = text.rfind("assistantfinal")
        if idx != -1:
            text = text[idx + len("assistantfinal"):].strip()
        dec = json.JSONDecoder()
        for i, ch in enumerate(text):
            if ch == "{":
                try:
                    obj, _ = dec.raw_decode(text[i:])
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    continue
        raise json.JSONDecodeError("no JSON object", raw, 0)

    sampling = SamplingParams(
        temperature=0.3, top_p=0.9, max_tokens=MAX_OUTPUT_TOKENS,
        structured_outputs=StructuredOutputsParams(json=LABELS_SCHEMA))

    processed = 0
    for start in tqdm(range(0, len(todo), BATCH_SIZE), desc="Audit"):
        chunk = todo[start:start + BATCH_SIZE]
        prompts = []
        for ridx in chunk:
            messages = [{"role": "system", "content": sys_text},
                        {"role": "user", "content": build_user_text(df.iloc[ridx])}]
            prompts.append(tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True))
        outputs = llm.generate(prompts, sampling_params=sampling, use_tqdm=False)
        for ridx, out in zip(chunk, outputs):
            raw = out.outputs[0].text.strip()
            try:
                obj = extract_json(raw)
                items = obj.get("labels", [])
                old = json.loads(df.at[ridx, "answers"])
                if len(items) != len(old):
                    raise ValueError(f"label count {len(items)} != {len(old)}")
                new = [str(it["label"]).strip().lower() for it in items]
                if any(a not in ("yes", "no") for a in new):
                    raise ValueError("label outside yes/no")
                notes = [str(it.get("why", "")).strip() for it in items]
                changed = [i for i, (a, b) in enumerate(zip(old, new)) if a != b]
                if "no" not in new:
                    # judge disputes the false premise itself -> quarantine
                    df.at[ridx, "audit_status"] = "no_false_premise_left"
                else:
                    df.at[ridx, "audit_status"] = "ok"
                df.at[ridx, "answers_audited"] = json.dumps(new)
                df.at[ridx, "audit_n_changed"] = len(changed)
                df.at[ridx, "audit_notes"] = json.dumps(
                    [{"i": i, "old": old[i], "new": new[i], "why": notes[i]} for i in changed],
                    ensure_ascii=False)
            except Exception as e:
                log_bad(ridx, raw, e)
                df.at[ridx, "audit_status"] = ("invalid" if isinstance(e, ValueError)
                                            else "parse_failed")
        processed += len(chunk)
        if processed >= FLUSH_EVERY:
            atomic_write_parquet(df, OUTPUT_FILE)
            processed = 0
    atomic_write_parquet(df, OUTPUT_FILE)

    audited = df[df["audit_status"].isin(["ok", "no_false_premise_left"])]
    ch = pd.to_numeric(audited["audit_n_changed"], errors="coerce").fillna(0)
    print(f"\naudit_status: {df['audit_status'].value_counts(dropna=False).to_dict()}")
    print(f"audited rows with >=1 change: {int((ch > 0).sum())} / {len(audited)} "
          f"({100 * (ch > 0).mean():.1f}%)")
    if len(audited):
        dirs = {"no->yes": 0, "yes->no": 0}
        for notes in audited["audit_notes"]:
            for c in (json.loads(notes) if notes else []):
                dirs[f"{c['old']}->{c['new']}"] = dirs.get(f"{c['old']}->{c['new']}", 0) + 1
        print(f"change directions: {dirs}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
