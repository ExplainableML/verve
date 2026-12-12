#!/usr/bin/env python3
"""
Step 3b, golden verification Q&As: merge the shard checkpoints of step3b_audit_labels.py into
one audited parquet.

Each shard worker audits a disjoint slice of the rows but carries the full row set, so
merging = take, per row, the audited result from whichever shard produced one. Rows nobody
audited keep their original (usually "skipped") state.

Usage:
  OUTPUT_FILE=checks_audit.parquet python step3b_merge_shards.py \
      checks_audit_shard0of4.parquet checks_audit_shard1of4.parquet ...
"""
from pathlib import Path
import sys

import pandas as pd

from common import atomic_write_parquet, require_env


OUTPUT_FILE = Path(require_env("OUTPUT_FILE"))
AUDITED = {"ok", "no_false_premise_left", "invalid", "parse_failed"}
COLS = ("audit_status", "answers_audited", "audit_n_changed", "audit_notes")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    paths = [Path(a) for a in sys.argv[1:]]

    base = pd.read_parquet(paths[0])
    print(f"base: {paths[0].name} rows={len(base)}")
    merged = 0
    for p in paths[1:]:
        other = pd.read_parquet(p)
        if len(other) != len(base):
            raise SystemExit(f"row-count mismatch: {p.name} has {len(other)}, base {len(base)}")
        take = other[COLS[0]].isin(AUDITED) & ~base[COLS[0]].isin(AUDITED)
        for col in COLS:
            base.loc[take, col] = other.loc[take, col]
        merged += int(take.sum())
        print(f"  merged {int(take.sum())} audited rows from {p.name}")

    atomic_write_parquet(base, OUTPUT_FILE)
    print(f"\ntotal merged in: {merged}")
    print(f"{COLS[0]}: {base[COLS[0]].value_counts(dropna=False).to_dict()}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
