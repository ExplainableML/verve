#!/usr/bin/env python3
"""
Final training set, image tail: downscale the largest relative-position images.

The relative-position questions are asked on the full original image, and the largest of
these images produce prompts too long to train on. Every image referenced by a relpos row
whose raw area exceeds MAX_AREA (12,845,056 px = 16,384 vision tokens) is therefore
re-encoded at MAX_AREA (aspect preserved, LANCZOS, JPEG q95) into

    IMAGE_DIR/images_ds13/<basename>          (new directory; the originals are untouched)

and the `images` path of those rows is repointed to "images_ds13/<basename>", which resolves
through the same IMAGE_DIR as every other training image. `original_images` is left
unchanged.

Audits: all outputs <= MAX_AREA with the aspect preserved; every image path of the output
parquet resolves.

Env:
  INPUT_FILE   output of step4_build_pool.py
  OUTPUT_FILE  the same rows with the oversized relpos images repointed
  IMAGE_DIR    directory the `images` column is relative to
  MAX_AREA     pixel budget (default 12845056)
"""
import math
import os
from pathlib import Path

import pandas as pd
from PIL import Image

from common import atomic_write_parquet, fmt_of, require_env

Image.MAX_IMAGE_PIXELS = None

INPUT_FILE = Path(require_env("INPUT_FILE"))
OUTPUT_FILE = Path(require_env("OUTPUT_FILE"))
IMAGE_DIR = Path(require_env("IMAGE_DIR"))
SUBDIR = "images_ds13"
OUT_DIR = IMAGE_DIR / SUBDIR
MAX_AREA = int(os.environ.get("MAX_AREA", str(12_845_056)))   # 16,384 vision tokens * 784 px


def main():
    df = pd.read_parquet(INPUT_FILE)

    # 1. find every oversized image referenced by relpos rows
    rel_imgs = {r[0] for r, e in zip(df["images"], df["extra_info"]) if fmt_of(e) == "relpos"}
    print(f"unique relpos image refs: {len(rel_imgs)}")
    oversized = {}
    for rel in sorted(rel_imgs):
        src = IMAGE_DIR / rel
        with Image.open(src) as im:
            w, h = im.size
        if w * h > MAX_AREA:
            oversized[rel] = (src, w, h)
    print(f"oversized (> {MAX_AREA / 1e6:.1f}MP): {len(oversized)}")

    # 2. re-encode
    OUT_DIR.mkdir(exist_ok=True)
    n_done = 0
    for rel, (src, w, h) in oversized.items():
        dst = OUT_DIR / Path(rel).name
        if not dst.exists():
            s = math.sqrt(MAX_AREA / (w * h))
            nw, nh = int(w * s), int(h * s)
            im = Image.open(src).convert("RGB").resize((nw, nh), Image.LANCZOS)
            assert nw * nh <= MAX_AREA and abs(nw / nh - w / h) < 0.02
            im.save(dst, "JPEG", quality=95)
        n_done += 1
    print(f"re-encoded: {n_done} -> {OUT_DIR}")

    # 3. repoint
    remap = {rel: f"{SUBDIR}/{Path(rel).name}" for rel in oversized}
    assert len(set(remap.values())) == len(remap), f"basename collision in {SUBDIR}"
    n_hit = 0
    new_imgs = []
    for imgs in df["images"]:
        lst = list(imgs)
        if lst and lst[0] in remap:
            lst = [remap[lst[0]]] + lst[1:]
            n_hit += 1
        new_imgs.append(lst)
    df = df.copy()
    df["images"] = new_imgs
    atomic_write_parquet(df, OUTPUT_FILE)

    chk = pd.read_parquet(OUTPUT_FILE, columns=["images"])
    miss = sum(1 for i in chk["images"] if not (IMAGE_DIR / i[0]).exists())
    assert miss == 0, f"{miss} unresolvable image paths"
    print(f"[{OUTPUT_FILE.name}] repointed {n_hit} rows, all paths resolve")


if __name__ == "__main__":
    main()
