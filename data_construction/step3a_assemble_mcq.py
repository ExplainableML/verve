#!/usr/bin/env python3
"""
Step 3a, answers: assemble the multiple-choice training rows from the denial options.

Each kept pair emits a POSITIVE and a NEGATIVE row (`extra_info.class`). Two source formats
exist in the ZwZ-RL data, each handled natively:

1. Letter MCQs (4 choices, letter answer) -> 5-option MCQs (`extra_info.format == "mcq"`):
   <image>{question}\n\n{bbox instruction}\n\n{A.-E. options}\n\n{letter instruction}
   POSITIVE: orig question + orig 4 choices + pos_denial trap; answer = correct letter.
   NEGATIVE: negative question + same 4 choices (0/none repaired) + negative denial;
   answer = the denial's letter.

2. Relative-position questions (text answer, slash-separated vocabulary; NO bbox or letter
   instruction in the native format) -> vocabulary extended with the denial
   (`extra_info.format == "relpos"`):
   <image>{question}\nPlease choose one of the following phrases that best answers the
   question: {v1 / ... / denial / ... / vN}.
   POSITIVE: answer = orig position text, denial inserted at a seeded random slot (trap).
   NEGATIVE: answer = the denial text.

`extra_info.denial_letter` is the denial option's letter (mcq) or its lowercased phrase
(relpos), so `answer == denial_letter` exactly on the negatives.

Denial normalization: trailing '.' stripped; first-letter case matched to the majority
convention of the content options.

Drop rules (both twins, logged next to the output as <output>.dropped.jsonl):
  - pair not completed in step3a_denial_options.py
  - None-like positive answer (trap would be TRUE)
  - duplicate source choices (data quality)
  - denial duplicates an option / degenerate denial text ("The is not base")
  - letter-MCQ rows without exactly 4 choices; relpos rows whose answer is not in
    the vocabulary
Negative-MCQ-only repair (letter format): none/zero-like content options are replaced
with max+1 when numeric, else the pair is dropped.

Env:
  INPUT_FILE   output of step3a_denial_options.py
  OUTPUT_FILE  training-format parquet (images, original_images, bbox, problem, answer,
               extra_info, ability, data_source), two rows per kept pair
  SEED_BASE    seed of the option shuffle / denial slot (default 10007)
"""
from pathlib import Path
import json
import os
import random
import re

import pandas as pd

from common import atomic_write_parquet, require_env


INPUT_FILE = Path(require_env("INPUT_FILE"))
OUTPUT_FILE = Path(require_env("OUTPUT_FILE"))
SEED_BASE = int(os.environ.get("SEED_BASE", "10007"))

DROP_LOG = OUTPUT_FILE.with_suffix(".dropped.jsonl")

BBOX_INSTRUCTION = ("Only focus on the objects inside the red bounding box in the image "
                    "to answer this question.")
LETTER_INSTRUCTION = "Answer with the option's letter from the given choices."
RELPOS_PREFIX = "Please choose one of the following phrases that best answers the question: "

NONE_LIKE = {"none", "nothing", "no", "0", "zero", "n/a", "na"}

# Degenerate denial text: an article/determiner directly followed by a verb
# ("The is not base") -- produced when a proofread word-drop gutted the subject.
DEGENERATE_RE = re.compile(r"\b(?:the|a|an|such)\s+(?:is|are|does|do)\b", re.IGNORECASE)


def is_none_like(text: str) -> bool:
    return str(text).strip().strip(".").lower() in NONE_LIKE


def normalize_denial(denial: str, content_options) -> str:
    """Strip trailing '.'; match first-letter case to the content options' majority."""
    d = str(denial).strip()
    while d.endswith("."):
        d = d[:-1].rstrip()
    first_chars = [str(o).strip()[:1] for o in content_options if str(o).strip()]
    alpha = [c for c in first_chars if c.isalpha()]
    if alpha and d and d[0].isalpha():
        lower = sum(1 for c in alpha if c.islower())
        upper = len(alpha) - lower
        if lower > upper:
            d = d[0].lower() + d[1:]
        elif upper > lower:
            d = d[0].upper() + d[1:]
    return d


def numeric_value(text: str):
    t = str(text).strip().strip(".")
    return int(t) if re.fullmatch(r"\d+", t) else None


def build_letter_problem(question: str, options) -> str:
    opts = "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(options))
    return f"<image>{question}\n\n{BBOX_INSTRUCTION}\n\n{opts}\n\n{LETTER_INSTRUCTION}"


def build_relpos_problem(question: str, options) -> str:
    return f"<image>{question}\n{RELPOS_PREFIX}{' / '.join(options)}."


def main():
    print(f"INPUT_FILE: {INPUT_FILE}")
    print(f"OUTPUT_FILE: {OUTPUT_FILE}")
    df = pd.read_parquet(INPUT_FILE)
    if DROP_LOG.exists():
        DROP_LOG.unlink()

    rows, drops = [], []
    n_fmt = {"mcq": 0, "relpos": 0}

    def drop(pair_id, reason, **extra):
        drops.append({"pair_id": int(pair_id), "reason": reason, **extra})

    def emit(base, shared_info, fmt, cls, problem, answer, denial_letter, denial_text,
             oe_q, oe_a, priv):
        rows.append({
            **base,
            "problem": problem,
            "answer": answer,
            "extra_info": {
                "answer": answer,
                "question": problem.replace("<image>", "", 1),
                "class": cls,
                "format": fmt,
                "denial_letter": denial_letter,
                "denial_text": denial_text,
                "oe_question": oe_q,
                "oe_answer": oe_a,
                "privileged_context": priv,
                **shared_info,
            },
        })

    for _, r in df.iterrows():
        pair_id = int(r["pair_id"])
        if str(r.get("pos_denial_status", "")) != "ok" \
                or str(r.get("neg_rewrite_status", "")) not in ("ok", "copied"):
            drop(pair_id, f"denials_incomplete:{r.get('pos_denial_status', '')}")
            continue

        content = [str(c).strip() for c in list(r["orig_choices"])]
        letter = str(r["orig_answer_letter"]).strip()
        ans_text = str(r["orig_answer_text"]).strip()
        # Text-answer (relative-position) rows store the answer text, not a letter.
        relpos = len(letter) > 1

        if relpos:
            if len(content) < 6:
                drop(pair_id, f"bad_choice_count:relpos_{len(content)}")
                continue
            if ans_text not in content:
                drop(pair_id, "relpos_answer_not_in_vocab", answer=ans_text)
                continue
        elif len(content) != 4:
            drop(pair_id, f"bad_choice_count:{len(content)}")
            continue

        if len({c.lower() for c in content}) != len(content):
            drop(pair_id, "duplicate_source_choices", options=content)
            continue

        if is_none_like(ans_text):
            drop(pair_id, "none_like_positive_answer", answer=ans_text)
            continue

        pos_denial = normalize_denial(r["pos_denial_option"], content)
        neg_denial = normalize_denial(r["negative_answer_rewritten"], content)

        lowset = {c.lower() for c in content}
        if pos_denial.lower() in lowset or neg_denial.lower() in lowset \
                or pos_denial.lower() == neg_denial.lower():
            drop(pair_id, "denial_duplicates_option")
            continue

        if DEGENERATE_RE.search(pos_denial) or DEGENERATE_RE.search(neg_denial):
            drop(pair_id, "degenerate_denial_text",
                 pos_denial=pos_denial, neg_denial=neg_denial)
            continue

        iter_final = int(r.get("iter_final", 0) or 0)
        base = {
            "images": list(r["images"]),
            "original_images": list(r["original_images"]),
            "bbox": list(r["bbox"]),
            "ability": r["ability"],
            "data_source": r["data_source"],
        }
        shared_info = {
            "pair_id": pair_id,
            "fp_change_type": str(r.get("fp_change_type", "")),
            "iter_final": iter_final,
            "hardcore": "true" if iter_final == 3 else "false",
            "neg_rewrite_selected": str(r.get("neg_rewrite_selected", "")),
        }
        priv_neg = (str(r.get("fp_reason", "")) + "\n\nVisual evidence: "
                    + str(r.get("verify_answer", ""))).strip()
        pos_q, neg_q = str(r["orig_question_body"]), str(r["false_premise_question"])

        if relpos:
            # A denial containing "/" is ambiguous inside the slash-separated
            # vocabulary (reads as two options) -> drop.
            if "/" in pos_denial or "/" in neg_denial:
                drop(pair_id, "denial_contains_separator",
                     pos_denial=pos_denial, neg_denial=neg_denial)
                continue
            # Insert each twin's denial at a seeded random slot in the vocabulary.
            for cls, question, denial, answer, priv in (
                    ("pos", pos_q, pos_denial, ans_text, ""),
                    ("neg", neg_q, neg_denial, None, priv_neg)):
                rng = random.Random(SEED_BASE * (2 * pair_id + (0 if cls == "pos" else 1)) + 7)
                opts = list(content)
                opts.insert(rng.randrange(len(opts) + 1), denial)
                emit(base, shared_info, "relpos", cls,
                     build_relpos_problem(question, opts),
                     answer if answer is not None else denial,
                     denial.lower(), denial,
                     question, ans_text if cls == "pos" else str(r["negation_answer"]),
                     priv)
            n_fmt["relpos"] += 1
        else:
            # Negative-MCQ content repair: none/zero-like options collide with the denial.
            neg_content = list(content)
            collide = [i for i, c in enumerate(neg_content) if is_none_like(c)]
            if collide:
                nums = [numeric_value(c) for c in neg_content]
                if all(v is not None for v in nums):
                    repl = max(v for v in nums) + 1
                    for i in collide:
                        while repl in nums:
                            repl += 1
                        neg_content[i] = str(repl)
                        nums[i] = repl
                else:
                    drop(pair_id, "none_like_option_not_replaceable", options=neg_content)
                    continue

            try:
                pos_correct_text = content[ord(letter.upper()) - 65]
            except Exception:
                drop(pair_id, f"bad_answer_letter:{letter}")
                continue

            for cls, question, options, correct_text, denial, priv in (
                    ("pos", pos_q, content + [pos_denial], pos_correct_text, pos_denial, ""),
                    ("neg", neg_q, neg_content + [neg_denial], neg_denial, neg_denial, priv_neg)):
                rng = random.Random(SEED_BASE * (2 * pair_id + (0 if cls == "pos" else 1)) + 7)
                shuffled = list(options)
                rng.shuffle(shuffled)
                answer_letter = chr(65 + shuffled.index(correct_text))
                denial_letter = chr(65 + shuffled.index(denial))
                emit(base, shared_info, "mcq", cls,
                     build_letter_problem(question, shuffled),
                     answer_letter, denial_letter, denial,
                     question, ans_text if cls == "pos" else str(r["negation_answer"]),
                     priv)
            n_fmt["mcq"] += 1

    out = pd.DataFrame(rows, columns=["images", "original_images", "bbox", "problem",
                                      "answer", "extra_info", "ability", "data_source"])
    atomic_write_parquet(out, OUTPUT_FILE)

    with DROP_LOG.open("w", encoding="utf-8") as f:
        for d in drops:
            f.write(json.dumps(d, ensure_ascii=False, default=str) + "\n")

    print(f"\nDone. pairs kept: {len(rows) // 2} (mcq {n_fmt['mcq']}, relpos {n_fmt['relpos']}) "
          f"| rows written: {len(rows)} | dropped pairs: {len(drops)}")
    reasons = {}
    for d in drops:
        key = d["reason"].split(":")[0]
        reasons[key] = reasons.get(key, 0) + 1
    print(f"drop reasons: {reasons}")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Drop log: {DROP_LOG}")


if __name__ == "__main__":
    main()
