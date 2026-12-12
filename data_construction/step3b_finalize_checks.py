#!/usr/bin/env python3
"""
Step 3b, golden verification Q&As: build the final per-check table from the decomposition and
the audited negative labels (CPU).

1. Flatten the per-question rows of step3b_decompose.py into one row per check, keeping only
   decomp_status == "ok" questions. Guarantees enforced here (hard failures if violated):
     - positive-side questions are all-"yes";
     - every negative-side question has at least one "no";
     - sub_questions and answers have equal length.
   The order of the checks within a question is preserved (dependency order).

2. Write the audited negative labels (step3b_audit_labels.py) back:
     - negative questions with audit_status == "ok": labels replaced by answers_audited;
     - pairs whose negative question is QUARANTINED (no_false_premise_left) or invalid are
       dropped ENTIRELY (both sides): a quarantined question has zero "no" left, i.e. the
       audit disputes the false premise itself;
     - positive questions and un-audited negative questions pass through unchanged.

Output: one row per (pair_id, side, subq_idx):
  pair_id, side, question, subq_idx, n_subq, sub_question, answer,
  fp_change_type, iter_final, hardcore.

Env:
  INPUT_FILE   output of step3b_decompose.py
  AUDIT_FILE   output of step3b_audit_labels.py (merged with step3b_merge_shards.py)
  OUTPUT_FILE  the golden verification Q&As, one row per check
"""
from pathlib import Path
import json

import pandas as pd

from common import atomic_write_parquet, require_env


INPUT_FILE = Path(require_env("INPUT_FILE"))
AUDIT_FILE = Path(require_env("AUDIT_FILE"))
OUTPUT_FILE = Path(require_env("OUTPUT_FILE"))


def flatten(df: pd.DataFrame) -> pd.DataFrame:
    status = df["decomp_status"].value_counts(dropna=False).to_dict()
    print(f"decomp_status: {status}")
    ok = df[df["decomp_status"] == "ok"].reset_index(drop=True)

    rows = []
    bad = 0
    for _, r in ok.iterrows():
        subqs = json.loads(r["sub_questions"])
        answers = json.loads(r["answers"])
        if len(subqs) != len(answers):
            bad += 1
            continue
        side = str(r["side"])
        if side == "pos" and any(a != "yes" for a in answers):
            raise SystemExit(f"GUARANTEE VIOLATED: positive pair {r['pair_id']} has a non-yes label")
        if side == "neg" and "no" not in answers:
            raise SystemExit(f"GUARANTEE VIOLATED: negative pair {r['pair_id']} has no 'no' label")
        iter_final = int(r.get("iter_final", 0) or 0)
        for i, (q, a) in enumerate(zip(subqs, answers)):
            rows.append({
                "pair_id": int(r["pair_id"]),
                "side": side,
                "question": str(r["question"]),
                "subq_idx": i,
                "n_subq": len(subqs),
                "sub_question": q,
                "answer": a,
                "fp_change_type": str(r.get("fp_change_type", "")),
                "iter_final": iter_final,
                "hardcore": "true" if iter_final == 3 else "false",
            })
    flat = pd.DataFrame(rows)
    print(f"question rows kept: {len(ok)} (skipped length-mismatch: {bad})")
    print(f"check rows: {len(flat)} "
          f"(pos {int((flat.side == 'pos').sum())} / neg {int((flat.side == 'neg').sum())})")
    return flat


def apply_audit(flat: pd.DataFrame, audit: pd.DataFrame) -> pd.DataFrame:
    print(f"flat: {len(flat)} check rows, {flat['pair_id'].nunique()} pairs")
    print(f"audit: {len(audit)} neg rows | status {audit['audit_status'].value_counts().to_dict()}")

    ok = audit[audit["audit_status"] == "ok"]
    drop_pairs = set(audit.loc[audit["audit_status"].isin(
        ["no_false_premise_left", "invalid"]), "pair_id"].astype(int))
    print(f"patching from {len(ok)} audited rows; dropping {len(drop_pairs)} pairs entirely")

    # (pair_id, subq_idx) -> audited answer, for the neg side
    patch = {}
    n_flip = 0
    for _, r in ok.iterrows():
        pid = int(r["pair_id"])
        old = json.loads(r["answers"])
        new = json.loads(r["answers_audited"])
        assert len(old) == len(new), f"pair {pid}: audited len mismatch"
        for i, (a, b) in enumerate(zip(old, new)):
            patch[(pid, i)] = b
            if a != b:
                n_flip += 1
    print(f"label flips in audit: {n_flip}")

    is_neg = flat["side"] == "neg"
    keys = list(zip(flat["pair_id"].astype(int), flat["subq_idx"].astype(int)))
    new_answers = []
    n_applied = n_changed = 0
    for (key, neg, ans) in zip(keys, is_neg, flat["answer"]):
        if neg and key in patch:
            n_applied += 1
            if patch[key] != ans:
                n_changed += 1
            new_answers.append(patch[key])
        else:
            new_answers.append(ans)
    flat["answer"] = new_answers
    print(f"flat neg rows patched: {n_applied} | answers changed: {n_changed}")
    assert n_changed == n_flip, f"changed {n_changed} != audit flips {n_flip}"

    before = flat["pair_id"].nunique()
    flat = flat[~flat["pair_id"].astype(int).isin(drop_pairs)].reset_index(drop=True)
    print(f"pairs: {before} -> {flat['pair_id'].nunique()} after dropping quarantined/invalid")

    # sanity: every patched neg group still contains >=1 "no"
    patched_pairs = {p for p, _ in patch}
    neg_groups = flat[flat["side"] == "neg"].groupby("pair_id")["answer"]
    no_no = [int(pid) for pid, g in neg_groups if "no" not in set(g) and int(pid) in patched_pairs]
    assert not no_no, f"neg pairs with zero 'no' after patch: {no_no[:10]}"
    return flat


def main():
    print(f"INPUT_FILE: {INPUT_FILE}")
    print(f"AUDIT_FILE: {AUDIT_FILE}")
    print(f"OUTPUT_FILE: {OUTPUT_FILE}")
    flat = flatten(pd.read_parquet(INPUT_FILE))
    flat = apply_audit(flat, pd.read_parquet(AUDIT_FILE))
    atomic_write_parquet(flat, OUTPUT_FILE)
    print(f"answers: {flat['answer'].value_counts().to_dict()}")
    print(f"mean checks per question: {flat.groupby(['pair_id', 'side']).size().mean():.2f}")
    print(f"Output: {OUTPUT_FILE} ({len(flat)} rows)")


if __name__ == "__main__":
    main()
