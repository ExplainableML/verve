#!/usr/bin/env python3
"""
Final training set: cut the 2:1 positive-to-negative set from the pool and write it once per
training mode.

  RATIO=2to1 (default)  ALL positives of the pool + half as many negatives
  RATIO=1to1            equal numbers of positives and negatives, same total size
Where a class is subsampled, selection is DETERMINISTIC-STRATIFIED: within each format
stratum (mcq / relpos) take the first N by pair_id, N proportional to the stratum's share --
so the set keeps the pool's mcq/relpos mix and is reproducible without a seed.

Two files with the same rows are written; they differ only in the prompt text:
  <OUTPUT_PREFIX>_plain.parquet   plain mode (EasyR1 examples/format_prompt/perception.jinja)
  <OUTPUT_PREFIX>_opsv.parquet    OPSV mode  (.../perception_opsv.jinja)

Text edits, applied to `problem` AND `extra_info.question`:
  both    MCQ rows: the region cue becomes "The question refers to the region marked by the
          red bounding box."   (relpos rows carry no cue)
  opsv    MCQ rows: the trailing "Answer with the option's letter from the given choices."
          is DELETED (the OPSV format prompt ends with it)
  plain   the trailing line is KEPT (the plain format prompt does not add it)

`extra_info` is reduced to the fields the trainer and the reward read (EXTRA_INFO_KEYS).

Audits per file: class/format counts, ratio, cue replacement == number of MCQ rows, tail
handling, denial-letter invariant (letter for mcq, lowercase phrase for relpos), goldens
present, no old-cue remnant.

Env:
  INPUT_FILE     the pool (step4_downscale_images.py output)
  OUTPUT_PREFIX  path prefix of the two output files, e.g. /data/VERVE-Data/train_s57
  RATIO          2to1 (default) | 1to1
"""
import os
from collections import Counter
from pathlib import Path

import pandas as pd

from common import atomic_write_parquet, fmt_of, require_env


INPUT_FILE = Path(require_env("INPUT_FILE"))
OUTPUT_PREFIX = require_env("OUTPUT_PREFIX")
RATIO = os.environ.get("RATIO", "2to1").strip().lower()
assert RATIO in {"2to1", "1to1"}, f"bad RATIO: {RATIO}"

CUE_OLD = "Only focus on the objects inside the red bounding box in the image to answer this question."
CUE_NEW = "The question refers to the region marked by the red bounding box."
TAIL = "Answer with the option's letter from the given choices."

EXTRA_INFO_KEYS = ["question", "class", "format", "denial_letter", "denial_text", "pair_id",
                   "fp_change_type", "sub_questions", "sub_answers"]


def edit_text(text, is_mcq, delete_tail, stats):
    if is_mcq:
        assert CUE_OLD in text
        text = text.replace(CUE_OLD, CUE_NEW, 1)
        stats["cue"] += 1
        if delete_tail:
            assert text.rstrip().endswith(TAIL)
            text = text.rstrip()[: -len(TAIL)].rstrip()
            stats["tail"] += 1
    return text


def stratified_take(df, n_take):
    """First-N by pair_id within each format stratum, N proportional."""
    fmts = pd.Series([fmt_of(e) for e in df["extra_info"]], index=df.index)
    pids = pd.Series([int(e["pair_id"]) for e in df["extra_info"]], index=df.index)
    parts = []
    strata = sorted(fmts.unique())
    counts = {f: (fmts == f).sum() for f in strata}
    tot = sum(counts.values())
    takes = {f: round(n_take * counts[f] / tot) for f in strata}
    takes[strata[-1]] += n_take - sum(takes.values())  # rounding remainder
    for f in strata:
        sub = df[fmts == f]
        parts.append(sub.loc[pids[fmts == f].sort_values().index[: takes[f]]])
    out = pd.concat(parts)
    assert len(out) == n_take
    return out, {f: takes[f] for f in strata}


def main():
    pool = pd.read_parquet(INPUT_FILE)
    cls = pd.Series([e["class"] for e in pool["extra_info"]], index=pool.index)
    pos, neg = pool[cls == "pos"], pool[cls == "neg"]
    print(f"pool: {len(pos)} pos + {len(neg)} neg")

    if RATIO == "2to1":
        neg, t = stratified_take(neg, len(pos) // 2)
        print(f"2to1 neg strata: {t}")
    else:
        n_half = (len(pos) + len(pos) // 2) // 2
        pos, t_pos = stratified_take(pos, n_half)
        neg, t_neg = stratified_take(neg, n_half)
        print(f"1to1 pos strata: {t_pos} | neg strata: {t_neg}")
    base = pd.concat([pos, neg]).reset_index(drop=True)

    for variant, delete_tail in (("plain", False), ("opsv", True)):
        stats = {"cue": 0, "tail": 0}
        qstats = {"cue": 0, "tail": 0}
        probs, extras = [], []
        for _, row in base.iterrows():
            ei = dict(row["extra_info"])
            is_mcq = fmt_of(ei) == "mcq"
            probs.append(edit_text(row["problem"], is_mcq, delete_tail, stats))
            ei["question"] = edit_text(ei["question"], is_mcq, delete_tail, qstats)
            extras.append({k: ei.get(k) for k in EXTRA_INFO_KEYS})
        out = base.copy()
        out["problem"] = probs
        out["extra_info"] = extras
        f = Path(f"{OUTPUT_PREFIX}_{variant}.parquet")
        atomic_write_parquet(out, f)

        # ---- audit ----
        chk = pd.read_parquet(f)
        cc = Counter(e["class"] for e in chk["extra_info"])
        fc = Counter(fmt_of(e) for e in chk["extra_info"])
        n_mcq = fc.get("mcq", 0)
        assert stats["cue"] == qstats["cue"] == n_mcq
        assert (stats["tail"] == n_mcq) if delete_tail else (stats["tail"] == 0)
        assert not any(CUE_OLD in x for x in chk["problem"])
        assert all((TAIL in x) == ((fmt_of(e) == "mcq") and not delete_tail)
                   for x, e in zip(chk["problem"], chk["extra_info"]))
        n_golden = sum(1 for e in chk["extra_info"] if e.get("sub_questions"))
        for x, e in zip(chk["answer"], chk["extra_info"]):
            a = str(x).strip()
            if fmt_of(e) == "relpos":
                a = a.lower()
            assert (a == e["denial_letter"]) == (e["class"] == "neg")
        print(f"[{f.name}] {len(chk)} rows = {cc['pos']} pos + {cc['neg']} neg "
              f"(ratio {cc['pos'] / cc['neg']:.2f}) | mcq {n_mcq} relpos {fc.get('relpos', 0)} "
              f"| goldens {n_golden} ({100 * n_golden / len(chk):.1f}%) | audit OK")


if __name__ == "__main__":
    main()
