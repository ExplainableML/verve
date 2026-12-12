#!/usr/bin/env python3
"""
Preprocessing: extract the bare question and the correct-answer text from the ZwZ-RL training
parquet.

The raw `problem` column holds the question together with its instructions and options, and the
raw `answer` column is only a letter. The later steps need them apart:
  - orig_question_body : the question text alone
  - orig_choices       : the parsed choices (list[str])
  - orig_answer_letter : the correct option letter (e.g. "D")
  - orig_answer_text   : the text of the correct choice (e.g. "red")

orig_answer_text is what Step 1 (captioning) and Step 2 (the proposer) condition on.

Env:
  INPUT_FILE   ZwZ-RL training parquet (columns images, original_images, problem, answer, ...)
  OUTPUT_FILE  the same rows with the four columns above added
"""
from pathlib import Path
import json
import re
import pandas as pd

from common import require_env


INPUT_FILE = Path(require_env("INPUT_FILE"))
OUTPUT_FILE = Path(require_env("OUTPUT_FILE"))

# Rows whose choices could not be parsed are logged here for inspection.
LOG_PATH = OUTPUT_FILE.with_suffix(".empty_choices.jsonl")


IMAGE_TAG_RE = re.compile(r"^\s*<image>\s*", flags=re.IGNORECASE)

BBOX_INSTRUCTION_RE = re.compile(
    r"Only\s+focus\s+on\s+the\s+objects?\s+inside\s+the\s+red\s+bounding\s+box\s+"
    r"in\s+the\s+image\s+to\s+answer\s+this\s+question\.?",
    flags=re.IGNORECASE,
)

RELATION_INSTRUCTION_RE = re.compile(
    r"Please\s+identify\s+their\s+relative\s+position\s*:",
    flags=re.IGNORECASE,
)

ANSWER_LETTER_INSTRUCTION_RE = re.compile(
    r"Answer\s+with\s+the\s+option'?s\s+letter\s+from\s+the\s+given\s+choices\.?",
    flags=re.IGNORECASE,
)

OPTION_RE = re.compile(r"(?<!\w)([A-Z])\.\s*")


def clean_ws(text: str) -> str:
    if text is None:
        return ""
    text = str(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_choice(text: str) -> str:
    text = clean_ws(text)
    text = re.sub(r"^\*+\s*", "", text)      # strip leading "** " correct-answer marker
    text = re.sub(r"\s*\*+$", "", text)
    text = ANSWER_LETTER_INSTRUCTION_RE.sub("", text)
    return clean_ws(text)


def get_problem_text(row) -> str:
    problem = row.get("problem", "")
    if isinstance(problem, str) and problem.strip():
        return problem

    extra_info = row.get("extra_info", "")
    if isinstance(extra_info, str) and extra_info.strip():
        try:
            obj = json.loads(extra_info)
            q = obj.get("question", "")
            if isinstance(q, str):
                return q
        except Exception:
            pass

    return ""


def extract_question_body(problem: str) -> str:
    text = IMAGE_TAG_RE.sub("", problem or "").strip()

    m_rel = RELATION_INSTRUCTION_RE.search(text)
    if m_rel:
        return clean_ws(text[:m_rel.start()])

    m_bbox = BBOX_INSTRUCTION_RE.search(text)
    if m_bbox:
        return clean_ws(text[:m_bbox.start()])

    text = ANSWER_LETTER_INSTRUCTION_RE.sub("", text)

    option_matches = list(OPTION_RE.finditer(text))
    for m in option_matches:
        if m.group(1) == "A":
            return clean_ws(text[:m.start()])

    return clean_ws(text)


def extract_choices(problem: str):
    """Parse MCQ (or relation '/' style) choices into a list[str]."""
    text = IMAGE_TAG_RE.sub("", problem or "").strip()

    # Relation choices: "... Please identify their relative position: A / B / C."
    m_rel = RELATION_INSTRUCTION_RE.search(text)
    if m_rel:
        choice_text = text[m_rel.end():].strip().rstrip(".")
        return [clean_choice(x) for x in choice_text.split("/") if clean_choice(x)]

    # MCQ choices: "A. ...\nB. ...\nC. ..."
    text = ANSWER_LETTER_INSTRUCTION_RE.sub("", text)
    text = BBOX_INSTRUCTION_RE.sub(" ", text)

    option_matches = list(OPTION_RE.finditer(text))
    if not option_matches:
        return []

    start_idx = None
    for i, m in enumerate(option_matches):
        if m.group(1) == "A":
            start_idx = i
            break
    if start_idx is None:
        return []

    option_matches = option_matches[start_idx:]

    choices = []
    expected_ord = ord("A")
    for i, m in enumerate(option_matches):
        label = m.group(1)
        if ord(label) != expected_ord:
            break
        start = m.end()
        end = option_matches[i + 1].start() if i + 1 < len(option_matches) else len(text)
        choice = clean_choice(text[start:end])
        if choice:
            choices.append(choice)
        expected_ord += 1

    return choices


def get_answer_text(answer_letter, choices):
    """Map a correct-option letter to its choice text. Falls back to the raw letter."""
    letter = str(answer_letter or "").strip()
    if len(letter) == 1 and letter.isalpha():
        idx = ord(letter.upper()) - ord("A")
        if 0 <= idx < len(choices):
            return choices[idx]
    return letter


def log_empty_choice_row(source_file: Path, row_idx: int, row, question_body: str):
    record = {
        "source_file": str(source_file),
        "row_idx": int(row_idx),
        "orig_question_body": question_body,
        "problem": row.get("problem", ""),
        "answer": row.get("answer", ""),
        "extra_info": row.get("extra_info", ""),
        "ability": row.get("ability", ""),
        "data_source": row.get("data_source", ""),
    }
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def process_one_file(input_path: Path, output_path: Path):
    print(f"\nReading: {input_path}")
    df = pd.read_parquet(input_path)

    question_bodies = []
    all_choices = []
    all_answer_letters = []
    all_answer_texts = []
    empty_choice_count = 0

    for row_idx, row in df.iterrows():
        problem = get_problem_text(row)

        question_body = extract_question_body(problem)
        choices = extract_choices(problem)
        answer_letter = str(row.get("answer", "")).strip()
        answer_text = get_answer_text(answer_letter, choices)

        question_bodies.append(question_body)
        all_choices.append(choices)
        all_answer_letters.append(answer_letter)
        all_answer_texts.append(answer_text)

        if len(choices) == 0:
            empty_choice_count += 1
            log_empty_choice_row(input_path, row_idx, row, question_body)

    df["orig_question_body"] = question_bodies
    df["orig_choices"] = all_choices
    df["orig_answer_letter"] = all_answer_letters
    df["orig_answer_text"] = all_answer_texts

    print(f"Writing: {output_path}")
    df.to_parquet(output_path, index=False)

    num_rows = len(df)
    num_empty_body = (df["orig_question_body"].astype(str).str.len() == 0).sum()
    num_empty_answer = (df["orig_answer_text"].astype(str).str.len() == 0).sum()

    print("Done.")
    print(f"Rows: {num_rows}")
    print(f"Empty orig_question_body: {num_empty_body}")
    print(f"Empty orig_answer_text: {num_empty_answer}")
    print(f"Rows logged with empty choices: {empty_choice_count}")

    print("\nExamples:")
    for i in range(min(3, len(df))):
        print("-" * 80)
        print("orig_question_body:", df.iloc[i]["orig_question_body"])
        print("orig_answer_letter:", df.iloc[i]["orig_answer_letter"])
        print("orig_answer_text  :", df.iloc[i]["orig_answer_text"])
        print("orig_choices      :", df.iloc[i]["orig_choices"])


def main():
    if LOG_PATH.exists():
        LOG_PATH.unlink()

    process_one_file(INPUT_FILE, OUTPUT_FILE)

    if LOG_PATH.exists():
        print(f"\nRows with unparsed choices logged to:\n{LOG_PATH}")


if __name__ == "__main__":
    main()
