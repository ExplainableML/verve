#!/usr/bin/env python3
"""
Step 2, loop helper: merge the rounds of the propose-verify loop into the FINAL annotation file
and write per-round statistics.

Env:
  BASE_FILE    round-1 result over all rows (round-1 step2_repropose.py output)
  ITER_FILES   comma list of the later rounds' step2_repropose.py SUBSET outputs, in order
               (round 2, round 3); empty for a single round
  OUTPUT_FILE  final merged parquet
  STATS_FILE   markdown stats report (default: next to OUTPUT_FILE)

Merge rule ("always take the last round's version"):
  - fp fields (false_premise_question / negation_answer / fp_reason / fp_change_type) and the
    *_bad provenance columns are overwritten only for rows RE-PROPOSED in that round.
  - verify_* columns are overwritten for every row the round re-checked (so a row whose
    final check said "no" carries that clean verdict).
  - iter_final = index of the last round that re-proposed the row (0 = accepted in round 1).

Rows with iter_final equal to the last round were re-proposed after their final rejection and
never verified again; they are kept (see the README).
"""
from pathlib import Path
import os

import pandas as pd

from common import atomic_write_parquet, require_env


BASE_FILE = Path(require_env("BASE_FILE"))
ITER_FILES = [Path(p) for p in os.environ.get("ITER_FILES", "").split(",") if p.strip()]
OUTPUT_FILE = Path(require_env("OUTPUT_FILE"))
STATS_FILE = Path(os.environ.get("STATS_FILE", str(OUTPUT_FILE.with_suffix("")) + "_stats.md"))

FP_COLS = ["false_premise_question", "negation_answer", "fp_reason", "fp_change_type",
           "fp_question_bad", "negation_answer_bad", "fp_reason_bad", "fp_change_type_bad"]
VERIFY_COLS = ["verify_question", "verify_answer", "verify_verdict", "verify_status",
               "visual_regen_status"]


def main():
    base = pd.read_parquet(BASE_FILE).reset_index(drop=True)
    n = len(base)
    base["iter_final"] = 0
    regen1 = base["visual_regen_status"].fillna("").astype(str) == "ok"
    base.loc[regen1, "iter_final"] = 1

    lines = ["# Propose-verify loop stats", "",
             f"round 1: {n} rows"]
    flagged1 = int((base["verify_verdict"].fillna("").astype(str) == "yes").sum())
    lines.append(f"- round 1: rejected {flagged1}, re-proposed {int(regen1.sum())} "
                 f"({100*flagged1/max(1,n):.1f}% of all rows)")

    prev_regen = int(regen1.sum())
    for k, f in enumerate(ITER_FILES, start=2):
        it = pd.read_parquet(f).reset_index(drop=True)
        idx = it["orig_row_idx"].astype(int).to_numpy()
        flagged = it["verify_verdict"].fillna("").astype(str) == "yes"
        regen = it["visual_regen_status"].fillna("").astype(str) == "ok"
        pf = int((it["visual_regen_status"].fillna("").astype(str) == "parse_failed").sum())
        n_in, n_fl, n_rg = len(it), int(flagged.sum()), int(regen.sum())
        rate = 100 * n_fl / max(1, n_in)
        lines.append(f"- round {k}: re-checked {n_in} (the rows re-proposed in round "
                     f"{k-1}), rejected again {n_fl} ({rate:.1f}%), re-proposed {n_rg}"
                     + (f", parse_failed {pf}" if pf else ""))

        # verify columns: every re-checked row carries its latest verdict.
        for col in VERIFY_COLS:
            base.loc[idx, col] = it[col].to_numpy()
        # fp fields + provenance + iter_final: only rows regenerated in THIS iteration.
        ridx = it.loc[regen, "orig_row_idx"].astype(int).to_numpy()
        for col in FP_COLS:
            base.loc[ridx, col] = it.loc[regen, col].to_numpy()
        base.loc[ridx, "iter_final"] = k
        prev_regen = n_rg

    # A row regenerated in an iteration counts as "regenerated" in the final file.
    base["visual_regen_status"] = ""
    base.loc[base["iter_final"] > 0, "visual_regen_status"] = "ok"

    dist = base["iter_final"].value_counts().sort_index().to_dict()
    lines += ["",
              f"final iter_final distribution (last round that re-proposed the row): {dist}",
              f"- 0 = accepted in round 1: {dist.get(0, 0)}",
              *(f"- {k} = last re-proposed in round {k}: {v}" for k, v in dist.items() if k > 0),
              "",
              f"residual: the {prev_regen} rows re-proposed in the final round are "
              "unverified (no further check ran after them)."]

    atomic_write_parquet(base, OUTPUT_FILE)
    STATS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWritten: {OUTPUT_FILE}")
    print(f"Stats  : {STATS_FILE}")


if __name__ == "__main__":
    main()
