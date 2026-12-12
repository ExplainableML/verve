"""Helpers shared by the data-construction scripts."""
from pathlib import Path
import json
import os
import re

from PIL import Image


def require_env(name: str) -> str:
    """Value of a required environment variable; exits with a clear message when unset."""
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(f"Environment variable {name} is required (see the script's docstring).")
    return value


def env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in {"1", "true", "yes", "on"}


def atomic_write_parquet(df, path):
    """Write to a temp file and rename, so an interrupted run never leaves a half-written
    checkpoint behind."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def bad_json_log_for(output_file) -> Path:
    """Unparseable model outputs are logged next to the output parquet."""
    return Path(output_file).with_suffix(".bad_json.jsonl")


def extract_json_object(raw_text: str) -> str:
    """Text of the LAST JSON object in a model output. GPT-OSS answers in the Harmony format,
    where the final message follows an `assistantfinal` marker and the reasoning before it may
    contain braces of its own."""
    text = raw_text.strip()
    marker = "assistantfinal"
    idx = text.rfind(marker)
    if idx != -1:
        text = text[idx + len(marker):].strip()

    decoder = json.JSONDecoder()
    candidates = []
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, end = decoder.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            candidates.append(text[i:i + end])
    if not candidates:
        raise json.JSONDecodeError("No JSON object found", raw_text, 0)
    return candidates[-1]


def strip_think(text: str) -> str:
    """Drop a leading <think>...</think> block, in case a thinking model emits one although
    thinking is disabled."""
    return re.sub(r"^\s*<think>.*?</think>\s*", "", text, flags=re.S).strip()


def load_image_rgb(path):
    with Image.open(path) as img:
        return img.convert("RGB")


def fmt_of(extra_info) -> str:
    """Question format of a training row: "relpos" (relative-position question with a phrase
    answer) or "mcq" (lettered options)."""
    return "relpos" if extra_info.get("format") == "relpos" else "mcq"
