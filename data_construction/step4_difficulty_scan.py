#!/usr/bin/env python3
"""
Final training set, difficulty scan: measure how often the base model already answers each
training row correctly.

For every row of the assembled multiple-choice file, run the base MLLM N_ROLLOUTS times at
high temperature on (training image + problem text) and record HOW MANY rollouts answered
correctly (n_correct, 0..N). NOTHING is dropped here -- per-row counts are stored in a
separate small parquet keyed by (pair_id, class), and step4_build_pool.py applies the filter:

    columns: pair_id, class, format, fp_change_type, iter_final, hardcore,
             answer, n_rollouts, n_correct, preds (list[str]), status

Scoring:
  - format=="mcq":    extract the answer letter A-E from each rollout (boxed{X} ->
                      "answer is X" -> trailing/standalone letter); correct iff == answer.
  - format=="relpos": vocabulary parsed from the problem line; prediction = the
                      vocabulary option whose (longest-first, span-masked) match occurs
                      LAST in the rollout text; correct iff it equals the answer text.

Images are resized into [MIN_PIXELS, MAX_PIXELS] exactly like EasyR1's dataset loader
(verl process_image), so difficulty is measured under the same visual budget training uses.

Sharding: one process per GPU. N_SHARDS/SHARD_ID slice the row set interleaved
(df.iloc[SHARD_ID::N_SHARDS], balanced across formats); each shard owns its output file,
<OUTPUT_FILE stem>_shard<k>of<N>.parquet, and is independently resumable (FLUSH_EVERY atomic
checkpoints; a rerun continues where status is empty, RETRY="load_failed" redoes failures).

Env:
  INPUT_FILE   output of step3a_assemble_mcq.py
  OUTPUT_FILE  pass-rate parquet (one per shard when N_SHARDS > 1)
  IMAGE_DIR    directory the `images` column is relative to
  MODEL_NAME   default Qwen/Qwen3-VL-8B-Instruct
  N_ROLLOUTS=8 TEMPERATURE=1.0 TOP_P=1.0 ENABLE_THINKING=0
  REASONING=1  append "Please reason step by step, and put your final answer within
               \\boxed{}." to every question and score the boxed answer; REASONING=0 asks
               for the answer directly
  TP_SIZE=1 N_SHARDS=1 SHARD_ID=0 BATCH_SIZE=128 MAX_MODEL_LEN=28672
  GPU_MEMORY_UTILIZATION=0.9 MIN_PIXELS=262144 MAX_PIXELS=16777216
  MAX_ROWS=0 (debug slice)  FLUSH_EVERY=1000  RETRY= (comma list of statuses)
  SAVE_RAW=0   1 keeps every rollout's raw text in a `raw_outputs` column, N keeps the first N
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import math
import os
import re

import pandas as pd
from mathruler.grader import extract_boxed_content
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

from common import atomic_write_parquet, env_flag, require_env, strip_think


INPUT_FILE = Path(require_env("INPUT_FILE"))
IMAGE_DIR = Path(require_env("IMAGE_DIR"))

MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen/Qwen3-VL-8B-Instruct")

N_ROLLOUTS = int(os.environ.get("N_ROLLOUTS", "8"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "1.0"))
TOP_P = float(os.environ.get("TOP_P", "1.0"))
ENABLE_THINKING = env_flag("ENABLE_THINKING", "0")
# Reasoning-based scan (default): the model reasons step by step and boxes its final answer,
# which is extracted with mathruler (with the GLM <|begin_of_box|> fallback). REASONING=0 is
# the terse ask-the-letter-directly scan. Reasoning rollouts need far more output tokens.
REASONING = env_flag("REASONING", "1")
REASONING_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "2048" if REASONING else "512"))
# Save the raw generation text per rollout into a `raw_outputs` column, for inspection.
# Off by default: with 8 rollouts per row this adds hundreds of MB.
SAVE_RAW = os.environ.get("SAVE_RAW", "0").strip().lower()
SAVE_RAW_N = (N_ROLLOUTS if SAVE_RAW in {"1", "true", "yes", "on", "all"}
              else int(SAVE_RAW) if SAVE_RAW.isdigit() else 0)

TP_SIZE = int(os.environ.get("TP_SIZE", "1"))
N_SHARDS = int(os.environ.get("N_SHARDS", "1"))
SHARD_ID = int(os.environ.get("SHARD_ID", "0"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "128"))
# Prompt+output token budget. The biggest images reach ~11k vision tokens at the training
# pixel bounds (EasyR1 allows 25k prompt tokens), so the budget has to be generous: vLLM
# rejects a request that does not fit.
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "28672"))
GPU_MEMORY_UTILIZATION = float(os.environ.get("GPU_MEMORY_UTILIZATION", "0.9"))
MIN_PIXELS = int(os.environ.get("MIN_PIXELS", "262144"))
MAX_PIXELS = int(os.environ.get("MAX_PIXELS", "16777216"))

MAX_ROWS = int(os.environ.get("MAX_ROWS", "0"))
FLUSH_EVERY = int(os.environ.get("FLUSH_EVERY", "1000"))
RETRY_STATUSES = {s.strip() for s in os.environ.get("RETRY", "").split(",") if s.strip()}

OUTPUT_FILE = Path(require_env("OUTPUT_FILE"))
if N_SHARDS > 1:
    OUTPUT_FILE = OUTPUT_FILE.with_name(
        f"{OUTPUT_FILE.stem}_shard{SHARD_ID}of{N_SHARDS}{OUTPUT_FILE.suffix}")

# Option list of a relative-position question.
RELPOS_RE = re.compile(
    r"(?:relative position|phrases that best answers the question):\s*(.+?)\.?\s*$",
    re.DOTALL,
)


# ------------------------------------------------------------------------------
# Image loading -- same resize policy as EasyR1's verl/utils/dataset.process_image
# ------------------------------------------------------------------------------

def load_image(rel_path: str) -> Image.Image:
    image = Image.open(IMAGE_DIR / rel_path)
    image.load()
    if (image.width * image.height) > MAX_PIXELS:
        f = math.sqrt(MAX_PIXELS / (image.width * image.height))
        image = image.resize((int(image.width * f), int(image.height * f)))
    if (image.width * image.height) < MIN_PIXELS:
        f = math.sqrt(MIN_PIXELS / (image.width * image.height))
        image = image.resize((int(image.width * f), int(image.height * f)))
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image


# ------------------------------------------------------------------------------
# Answer extraction / scoring
# ------------------------------------------------------------------------------

BOXED_RE = re.compile(r"boxed\{([^{}]*)\}")
ANSWER_IS_RE = re.compile(r"(?i)answer\s*(?:is|:)?\s*\**\s*\(?([A-E])(?![a-zA-Z])")
STANDALONE_RE = re.compile(r"(?<![a-zA-Z0-9])([A-E])(?![a-zA-Z0-9])")


def extract_final_answer(text: str) -> str:
    """Final-answer extraction: \\boxed{...} content via mathruler, then the GLM-style
    <|begin_of_box|>...<|end_of_box|> block."""
    text = strip_think(text)
    if "boxed" in text:
        boxed = extract_boxed_content(text)
        if boxed and boxed != "None":
            return boxed.strip()
    if "<|begin_of_box|>" in text:
        return text.split("<|begin_of_box|>")[1].split("<|end_of_box|>")[0].strip()
    return ""


def extract_letter(text: str) -> str:
    final = extract_final_answer(text)
    if final:
        lm = STANDALONE_RE.search(final)
        if lm:
            return lm.group(1)
    text = strip_think(text)
    m = BOXED_RE.search(text)
    if m:
        inner = m.group(1).strip()
        lm = STANDALONE_RE.search(inner)
        if lm:
            return lm.group(1)
    matches = ANSWER_IS_RE.findall(text)
    if matches:
        return matches[-1]
    # last standalone A-E token anywhere (models often end with just the letter)
    matches = STANDALONE_RE.findall(text)
    if matches:
        return matches[-1]
    return ""


def parse_relpos_options(problem: str):
    m = RELPOS_RE.search(problem)
    return [o.strip() for o in m.group(1).split(" / ")] if m else []


def extract_relpos(text: str, options) -> str:
    """Prediction = the option whose match occurs LAST; longer options claim their
    span first so 'no overlap' cannot be misread as 'overlap'. When a boxed final
    answer is present, match inside it only."""
    final = extract_final_answer(text)
    t = (final or strip_think(text)).lower()
    best, best_pos = "", -1
    for opt in sorted(options, key=len, reverse=True):
        o = opt.lower().strip().rstrip(".")
        if not o:
            continue
        pos = t.rfind(o)
        if pos == -1:
            continue
        t = t[:pos] + "#" * len(o) + t[pos + len(o):]   # mask the claimed span
        if pos > best_pos:
            best, best_pos = opt, pos
    return best


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().rstrip(".").lower()


def score_rollouts(fmt: str, answer: str, options, outputs) -> tuple[int, list]:
    preds = []
    n_correct = 0
    for text in outputs:
        if fmt == "relpos":
            pred = extract_relpos(text, options)
            ok = norm_text(pred) == norm_text(answer) and pred != ""
        else:
            pred = extract_letter(text)
            ok = pred == str(answer).strip().upper()
        preds.append(pred)
        n_correct += int(ok)
    return n_correct, preds


# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------

OUT_COLS = ["pair_id", "class", "format", "fp_change_type", "iter_final", "hardcore",
            "answer", "n_rollouts", "n_correct", "preds", "status"]
if SAVE_RAW_N:
    OUT_COLS.append("raw_outputs")


def main():
    print(f"INPUT_FILE : {INPUT_FILE}")
    print(f"OUTPUT_FILE: {OUTPUT_FILE}")
    print(f"MODEL_NAME : {MODEL_NAME}")
    print(f"rollouts   : n={N_ROLLOUTS} T={TEMPERATURE} top_p={TOP_P} "
          f"max_tokens={MAX_OUTPUT_TOKENS} thinking={ENABLE_THINKING} reasoning={REASONING}")
    print(f"shard      : {SHARD_ID}/{N_SHARDS}  TP={TP_SIZE}  batch={BATCH_SIZE}")

    src = pd.read_parquet(INPUT_FILE)
    if MAX_ROWS:
        src = src.iloc[:MAX_ROWS]
    src = src.iloc[SHARD_ID::N_SHARDS].reset_index(drop=True)
    print(f"rows in this shard: {len(src)}")

    info = pd.DataFrame(list(src["extra_info"]))
    if OUTPUT_FILE.exists():
        out = pd.read_parquet(OUTPUT_FILE)
        assert len(out) == len(src), \
            f"checkpoint rows ({len(out)}) != shard rows ({len(src)}); wrong INPUT_FILE/shard?"
        print(f"resuming: {int((out['status'] == 'ok').sum())} rows already done")
    else:
        out = pd.DataFrame({
            "pair_id": info["pair_id"].astype(int),
            "class": info["class"],
            "format": info.get("format", pd.Series(["mcq"] * len(src))),
            "fp_change_type": info["fp_change_type"],
            "iter_final": info["iter_final"].astype(int),
            "hardcore": info["hardcore"],
            "answer": src["answer"],
            "n_rollouts": N_ROLLOUTS,
            "n_correct": -1,
            "preds": [[] for _ in range(len(src))],
            "status": "",
            **({"raw_outputs": [[] for _ in range(len(src))]} if SAVE_RAW_N else {}),
        }, columns=OUT_COLS)

    todo = [i for i in range(len(out))
            if out.at[i, "status"] == "" or out.at[i, "status"] in RETRY_STATUSES]
    print(f"rows to process: {len(todo)}")
    if not todo:
        print("nothing to do.")
        return

    processor = AutoProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True)
    llm = LLM(model=MODEL_NAME,
              tensor_parallel_size=TP_SIZE,
              max_model_len=MAX_MODEL_LEN,
              gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
              limit_mm_per_prompt={"image": 1},
              trust_remote_code=True)
    sampling = SamplingParams(n=N_ROLLOUTS, temperature=TEMPERATURE, top_p=TOP_P,
                              max_tokens=MAX_OUTPUT_TOKENS)

    def build_prompt(problem: str) -> str:
        # problem starts with "<image>"; the chat template re-inserts vision tokens.
        text = problem.replace("<image>", "", 1)
        if REASONING:
            text = text + REASONING_SUFFIX
        messages = [{"role": "user",
                     "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        try:
            return processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=ENABLE_THINKING)
        except TypeError:  # chat template without enable_thinking kwarg
            return processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)

    pool = ThreadPoolExecutor(max_workers=16)
    processed = 0
    for start in tqdm(range(0, len(todo), BATCH_SIZE), desc="DifficultyScan"):
        chunk = todo[start:start + BATCH_SIZE]
        images = list(pool.map(
            lambda i: _try_load(src.at[i, "images"][0]), chunk))
        requests, req_rows = [], []
        for i, img in zip(chunk, images):
            if img is None:
                out.at[i, "status"] = "load_failed"
                continue
            requests.append({"prompt": build_prompt(src.at[i, "problem"]),
                             "multi_modal_data": {"image": [img]}})
            req_rows.append(i)

        try:
            results = llm.generate(requests, sampling_params=sampling, use_tqdm=False)
        except ValueError as e:
            # One oversized prompt aborts the whole batched call -> retry row by
            # row so only the offending row is skipped (status "too_long").
            print(f"[batch fallback] {e}")
            results, keep = [], []
            for i, req in zip(req_rows, requests):
                try:
                    results.append(llm.generate([req], sampling_params=sampling,
                                                use_tqdm=False)[0])
                    keep.append(i)
                except ValueError as e_row:
                    print(f"[too_long] shard row {i}: {e_row}")
                    out.at[i, "status"] = "too_long"
            req_rows = keep
        for i, res in zip(req_rows, results):
            texts = [o.text for o in res.outputs]
            fmt = out.at[i, "format"]
            options = parse_relpos_options(src.at[i, "problem"]) if fmt == "relpos" else None
            n_correct, preds = score_rollouts(fmt, out.at[i, "answer"], options, texts)
            out.at[i, "n_correct"] = n_correct
            out.at[i, "preds"] = preds
            if SAVE_RAW_N:
                out.at[i, "raw_outputs"] = texts[:SAVE_RAW_N]
            out.at[i, "status"] = "ok"

        processed += len(chunk)
        if processed >= FLUSH_EVERY:
            atomic_write_parquet(out, OUTPUT_FILE)
            processed = 0

    atomic_write_parquet(out, OUTPUT_FILE)
    done = out[out["status"] == "ok"]
    print(f"\nDone. ok: {len(done)} / {len(out)} "
          f"(load_failed: {int((out['status'] == 'load_failed').sum())})")
    if len(done):
        print("n_correct distribution (this shard):")
        print(done["n_correct"].value_counts().sort_index().to_string())
    print(f"Output: {OUTPUT_FILE}")


def _try_load(rel_path):
    try:
        return load_image(rel_path)
    except Exception as e:
        print(f"[image load failed] {rel_path}: {e}")
        return None


if __name__ == "__main__":
    main()
