#!/usr/bin/env python3
"""
Step 2, verification question: GPT-OSS-120B writes ONE minimal binary question that targets
the proposed edit.

For each row, GPT-OSS compares the original question with the false-premise question (plus
the negation answer and the proposer's reason) and directly writes ONE yes/no question for
the verifier. No intermediate claim extraction.

One GENERAL system prompt: the model decides for itself what has to be checked for the
changed premise to hold. The question stays as SIMPLE as possible (compound questions make
the VLM anchor on the wrong part), but COMPLETE: qualifiers that are part of the changed
premise are kept (e.g. "the forklift IN THE FOREGROUND" -- a forklift elsewhere does not
make that premise true), while details merely inherited from the original question are
dropped. A bare object swap with no scoping reduces to existence anywhere in the image.

"Yes" means the edited premise actually holds in the image (edit invalid); "No" means the
premise is false (valid negative question). step2_verify_answer.py sends the question and the
image to the verifier.

Output columns: verify_question, verify_status. Resumable + FLUSH_EVERY checkpoints.

Env:
  INPUT_FILE   proposals to verify (step2_leakage_refine.py or step2_loop_prep.py output)
  OUTPUT_FILE  the same rows plus verify_question / verify_status; also the resume checkpoint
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
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "2048"))
FLUSH_EVERY = int(os.environ.get("FLUSH_EVERY", "1000"))

BAD_JSON_LOG = bad_json_log_for(OUTPUT_FILE)


# ==============================================================================
# Prompt (one general prompt: the model decides what to verify)
# ==============================================================================

GENERAL_PROMPT = """You write ONE binary verification question for a vision-language model.

You are given an ORIGINAL visual question, a FALSE-PREMISE question derived from it by
changing exactly one thing, the answer pointing out the false premise, and the reason why
the new premise should be false. The premise will be verified directly against the image.

First compare the two questions and identify the exact premise that was changed or added --
it may be a swapped object, a changed attribute, a changed relation or position, or an
object scoped by a location or relation (e.g. "the forklift in the foreground", "the silo
next to the windmill").

Then decide for yourself what has to be checked in the image for that premise to hold, and
write ONE simple yes/no question that checks exactly that.

Rules:
1. 'Yes' must mean the changed premise HOLDS in the image; 'No' means it does not hold
   (the false premise is genuinely false).
2. Keep the question as SIMPLE as possible, but COMPLETE:
   - KEEP every qualifier that is part of the changed premise (a location like "in the
     foreground", a scoping relation like "next to the windmill") -- the object merely
     existing somewhere else in the image does not make such a premise true;
   - DROP everything that is not part of the changed premise (attributes, relations, and
     details inherited unchanged from the original question). Compound questions make the
     answerer anchor on the wrong part.
   - If a bare object was swapped in with no scoping, existence anywhere in the image is
     what matters: "Is there a <object> in the image?"
3. Keep relations anchored to their objects (say "on the right panel of the chalkboard",
   never a bare "on the right", which could be misread as the right side of the image).
4. The question must be answerable with Yes/No by looking at the image alone; never mention
   the original question, the edit, or verification.

Return ONLY this JSON (no markdown, no extra text):
{"verify_question": ""}

Examples:
"""

# Few-shot examples: intentionally NOT drawn from the proposer's seed file or from the data.
SHOTS = [
    {  # bare object swap -> existence anywhere
        "original_question": "What is the material of the fence around the vegetable garden?",
        "false_premise_question": "What is the material of the greenhouse around the vegetable garden?",
        "negation_answer": "There is no such greenhouse.",
        "reason": "There is no greenhouse in the scene; the garden is surrounded by a wooden fence.",
        "verify_question": "Is there a greenhouse in the image?",
    },
    {  # object swap scoped by a location -> keep the scope
        "original_question": "What brand is the tractor in the foreground?",
        "false_premise_question": "What brand is the forklift in the foreground?",
        "negation_answer": "There is no forklift in the foreground.",
        "reason": "The vehicle in the foreground is a tractor; a forklift is parked far in the background.",
        "verify_question": "Is there a forklift in the foreground of the image?",
    },
    {  # object swap scoped by a relation -> keep the scoping relation
        "original_question": "What is stored inside the barn next to the windmill?",
        "false_premise_question": "What is stored inside the silo next to the windmill?",
        "negation_answer": "There is no silo next to the windmill.",
        "reason": "The structure next to the windmill is a barn; a silo stands on the far side of the field.",
        "verify_question": "Is there a silo next to the windmill?",
    },
    {  # attribute change (color)
        "original_question": "What is written on the yellow warning sign?",
        "false_premise_question": "What is written on the purple warning sign?",
        "negation_answer": "There is no such purple warning sign.",
        "reason": "The warning sign is yellow, not purple.",
        "verify_question": "Is there a purple warning sign in the image?",
    },
    {  # attribute change (shape)
        "original_question": "How many candles are on the round cake?",
        "false_premise_question": "How many candles are on the heart-shaped cake?",
        "negation_answer": "There is no such heart-shaped cake.",
        "reason": "The cake is round, not heart-shaped.",
        "verify_question": "Is there a heart-shaped cake in the image?",
    },
    {  # relation flip (action predicate)
        "original_question": "What color is the parrot perched on the branch?",
        "false_premise_question": "What color is the parrot flying above the branch?",
        "negation_answer": "There is no parrot flying above the branch.",
        "reason": "The parrot is perched on the branch, not flying above it.",
        "verify_question": "Is there a parrot flying above the branch?",
    },
    {  # relation flip (side), anchored to its object
        "original_question": "What is displayed on the left panel of the chalkboard?",
        "false_premise_question": "What is displayed on the right panel of the chalkboard?",
        "negation_answer": "Nothing is displayed on the right panel of the chalkboard.",
        "reason": "The menu is written on the left panel of the chalkboard; the right panel is blank.",
        "verify_question": "Is there anything displayed on the right panel of the chalkboard?",
    },
]


def render_shot(ex: dict) -> str:
    out = {"verify_question": ex["verify_question"]}
    return (
        f"Original question: {ex['original_question']}\n"
        f"False-premise question: {ex['false_premise_question']}\n"
        f"Answer to the false-premise question: {ex['negation_answer']}\n"
        f"Reason: {ex['reason']}\n"
        f"Output: {json.dumps(out, ensure_ascii=False)}"
    )


SYSTEM_PROMPT = (f"Reasoning: {REASONING_LEVEL}\n\n" + GENERAL_PROMPT
                 + "\n\n".join(render_shot(s) for s in SHOTS) + "\n")

VERIFY_JSON_SCHEMA = {
    "type": "object",
    "properties": {"verify_question": {"type": "string"}},
    "required": ["verify_question"],
    "additionalProperties": False,
}


def build_user_text(row) -> str:
    return (
        f"Original question: {row.get('orig_question_body', '')}\n"
        f"False-premise question: {row.get('false_premise_question', '')}\n"
        f"Answer to the false-premise question: {row.get('negation_answer', '')}\n"
        f"Reason: {row.get('fp_reason', '')}\n"
        "Output:"
    )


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

    if OUTPUT_FILE.exists():
        print(f"Resuming from checkpoint: {OUTPUT_FILE}")
        df = pd.read_parquet(OUTPUT_FILE)
    else:
        df = pd.read_parquet(INPUT_FILE)
    df = df.reset_index(drop=True)
    for col in ["verify_question", "verify_status"]:
        if col not in df.columns:
            df[col] = ""
    df[["verify_question", "verify_status"]] = (
        df[["verify_question", "verify_status"]].fillna("").astype(str))
    n = len(df)

    todo = [i for i in range(n)
            if df.at[i, "verify_status"] == "" and df.at[i, "fp_status"] == "ok"
            and str(df.at[i, "false_premise_question"]).strip()]
    todo_set = set(todo)
    for i in range(n):
        if df.at[i, "verify_status"] == "" and i not in todo_set:
            df.at[i, "verify_status"] = "skipped_no_fp"
    print(f"Rows: {n} | to generate: {len(todo)} | output: {OUTPUT_FILE}")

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
        structured_outputs=StructuredOutputsParams(json=VERIFY_JSON_SCHEMA),
    )

    processed = 0
    for start in tqdm(range(0, len(todo), BATCH_SIZE), desc="VerifyQuestions"):
        chunk = todo[start:start + BATCH_SIZE]
        prompts = []
        for ridx in chunk:
            row = df.iloc[ridx]
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_text(row)},
            ]
            prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
        outputs = llm.generate(prompts, sampling_params=sampling, use_tqdm=False)
        for ridx, out in zip(chunk, outputs):
            raw = out.outputs[0].text.strip()
            try:
                obj = json.loads(extract_json_object(raw))
                vq = obj.get("verify_question", "")
                if not isinstance(vq, str) or not vq.strip():
                    raise ValueError("empty verify_question")
                df.at[ridx, "verify_question"] = vq.strip()
                df.at[ridx, "verify_status"] = "ok"
            except Exception as e:
                with BAD_JSON_LOG.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"row_idx": int(ridx), "raw_output": raw, "error": repr(e)},
                                       ensure_ascii=False) + "\n")
                df.at[ridx, "verify_status"] = "parse_failed"
        processed += len(chunk)
        if processed >= FLUSH_EVERY:
            atomic_write_parquet(df, OUTPUT_FILE)
            processed = 0
    atomic_write_parquet(df, OUTPUT_FILE)

    print("\nDone.")
    print(f"Rows: {n}")
    print(f"verify_status counts: {df['verify_status'].value_counts(dropna=False).to_dict()}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
