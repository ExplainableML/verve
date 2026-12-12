#!/usr/bin/env python3
"""
Final training set, pool: keep the rows the base model neither always solves nor (for
positives) never solves, and attach the golden verification Q&As.

  source rows   step3a_assemble_mcq.py output (a positive and a negative row per pair)
  filter        from the difficulty scan (N rollouts of the base model per row):
                positives are kept iff 1 <= n_correct <= N-1, negatives iff n_correct <= N-1.
                A row every rollout gets right carries no learning signal; a positive that no
                rollout gets right is most often beyond the model at this resolution.
                Negatives that no rollout rejects are kept: they are the failure this
                training targets.
  goldens       step3b_finalize_checks.py output, attached as extra_info.sub_questions /
                sub_answers / n_subq (JSON strings). Pairs without goldens (dropped by the
                label audit) keep their row; the OPSV reward then scores them on the answer
                alone.

The text of the rows is not edited here; step4_build_training_set.py cuts the final set and
writes the plain / OPSV prompts.

Audits: survivor counts, denial-letter invariant, golden-label sanity (positives all-yes,
negatives have a no).

Env:
  INPUT_FILE       output of step3a_assemble_mcq.py
  PASS_RATE_FILES  comma list of step4_difficulty_scan.py outputs (all shards)
  CHECKS_FILE      output of step3b_finalize_checks.py
  OUTPUT_FILE      the pool, same schema as INPUT_FILE
"""
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from common import atomic_write_parquet, fmt_of, require_env


INPUT_FILE = Path(require_env("INPUT_FILE"))
PASS_RATE_FILES = [Path(p.strip()) for p in require_env("PASS_RATE_FILES").split(",") if p.strip()]
CHECKS_FILE = Path(require_env("CHECKS_FILE"))
OUTPUT_FILE = Path(require_env("OUTPUT_FILE"))


def build_golden_map(checks: pd.DataFrame) -> dict:
    checks = checks.sort_values(["pair_id", "side", "subq_idx"])
    golden = {}
    for (pid, side), g in checks.groupby(["pair_id", "side"], sort=False):
        qs = list(g["sub_question"])
        ans = [a.strip().lower() for a in g["answer"]]
        assert set(ans) <= {"yes", "no"}, f"({pid},{side}): non-yes/no label {ans}"
        assert len(qs) == g["n_subq"].iloc[0] == len(g), f"({pid},{side}): n_subq mismatch"
        if side == "pos":
            assert all(a == "yes" for a in ans), f"({pid},pos): non-yes label"
        else:
            assert "no" in ans, f"({pid},neg): zero 'no' labels"
        golden[(int(pid), side)] = (qs, ans)
    return golden


def load_keep() -> dict:
    """(pair_id, class) -> whether the row survives the difficulty filter."""
    rates = pd.concat([pd.read_parquet(p) for p in PASS_RATE_FILES], ignore_index=True)
    bad = rates[rates["status"] != "ok"]
    if len(bad):
        print(f"rows without a usable scan (dropped): {bad['status'].value_counts().to_dict()}")
    rates = rates[rates["status"] == "ok"]
    keep = {}
    for pid, cls, nc, n in zip(rates["pair_id"], rates["class"], rates["n_correct"],
                               rates["n_rollouts"]):
        lo = 1 if cls == "pos" else 0
        keep[(int(pid), cls)] = lo <= nc <= n - 1
    n_pos = sum(v for (_, c), v in keep.items() if c == "pos")
    n_neg = sum(v for (_, c), v in keep.items() if c == "neg")
    print(f"scanned rows: {len(keep)} | survivors: {n_pos} pos, {n_neg} neg")
    return keep


def main():
    keep = load_keep()
    src = pd.read_parquet(INPUT_FILE)
    mask = pd.Series([keep.get((int(e["pair_id"]), e["class"]), False) for e in src["extra_info"]],
                     index=src.index)
    is_relpos = pd.Series([fmt_of(e) == "relpos" for e in src["extra_info"]], index=src.index)
    # mcq rows first, then relpos rows, each in source order
    pool = pd.concat([src[mask & ~is_relpos], src[mask & is_relpos]], ignore_index=True)
    cls_counts = Counter(e["class"] for e in pool["extra_info"])
    fmt_counts = Counter(fmt_of(e) for e in pool["extra_info"])
    print(f"pool rows: {len(pool)} = {cls_counts['pos']} pos + {cls_counts['neg']} neg "
          f"(mcq {fmt_counts['mcq']} + relpos {fmt_counts['relpos']})")

    golden = build_golden_map(pd.read_parquet(CHECKS_FILE))
    new_extra, n_covered, n_missing = [], 0, 0
    for _, row in pool.iterrows():
        ei = dict(row["extra_info"])
        pid, cls = int(ei["pair_id"]), ei["class"]
        ans_norm = str(row["answer"]).strip()
        if fmt_of(ei) == "relpos":
            ans_norm = ans_norm.lower()
        assert (ans_norm == ei["denial_letter"]) == (cls == "neg"), \
            f"pair {pid}/{cls}: denial-letter invariant broken"
        entry = golden.get((pid, cls))
        if entry is not None:
            qs, ans = entry
            ei["sub_questions"] = json.dumps(qs)
            ei["sub_answers"] = json.dumps(ans)
            ei["n_subq"] = str(len(qs))
            n_covered += 1
        else:
            n_missing += 1
        new_extra.append(ei)
    pool = pool.copy()
    pool["extra_info"] = new_extra
    print(f"golden coverage: {n_covered} | missing: {n_missing} "
          f"({100 * n_missing / max(1, len(pool)):.2f}%)")

    atomic_write_parquet(pool, OUTPUT_FILE)

    chk = pd.read_parquet(OUTPUT_FILE)
    assert len(chk) == len(pool)
    ct = Counter(e["fp_change_type"] for e in chk["extra_info"])
    print("fp_change_type: " + " ".join(f"{k}={100 * v / len(chk):.1f}%"
                                        for k, v in sorted(ct.items(), key=lambda x: -x[1])))
    print(f"Output: {OUTPUT_FILE} ({len(chk)} rows)")


if __name__ == "__main__":
    main()
