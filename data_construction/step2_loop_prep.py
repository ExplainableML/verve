#!/usr/bin/env python3
"""
Step 2, loop helper: extract the WORKING SUBSET for the next round of the propose-verify loop.

A round re-checks only the rows that were RE-PROPOSED in the previous round
(visual_regen_status == "ok" in INPUT_FILE), because those carry fresh, unverified edits.
The subset gets its verification / re-proposal bookkeeping columns reset so the verification
question, the verifier and the re-proposal process every row again, plus an `orig_row_idx`
column (position in the full round-1 file) so step2_loop_merge.py can write results back.

Env:
  INPUT_FILE   previous round's step2_repropose.py output (the full file for round 2)
  OUTPUT_FILE  subset parquet for the next round
"""
from pathlib import Path

import pandas as pd

from common import atomic_write_parquet, require_env


INPUT_FILE = Path(require_env("INPUT_FILE"))
OUTPUT_FILE = Path(require_env("OUTPUT_FILE"))

RESET_EMPTY = [
    "verify_question", "verify_status",                         # step2_verify_question.py
    "verify_answer", "verify_verdict", "verify_answer_status",  # step2_verify_answer.py
    "visual_regen_status",                                      # step2_repropose.py
    "fp_question_bad", "negation_answer_bad", "fp_reason_bad", "fp_change_type_bad",
]


def main():
    df = pd.read_parquet(INPUT_FILE)
    df = df.reset_index(drop=True)
    if "orig_row_idx" not in df.columns:
        df["orig_row_idx"] = df.index.astype("int64")

    work = df[df["visual_regen_status"].fillna("").astype(str) == "ok"].copy()
    print(f"INPUT_FILE rows: {len(df)} | re-proposed last round -> working subset: {len(work)}")

    for col in RESET_EMPTY:
        if col in work.columns:
            work[col] = ""
    work = work.reset_index(drop=True)
    atomic_write_parquet(work, OUTPUT_FILE)
    print(f"Written: {OUTPUT_FILE} ({len(work)} rows)")


if __name__ == "__main__":
    main()
