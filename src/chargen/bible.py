"""Turn tagger + VLM output into an editable character bible."""
from __future__ import annotations

import json
import re

from .models import CharacterBible, Tag
from .tags import SUBJECT_TAGS, classify, split_tags

ANALYZE_PROMPT = (
    "Describe the main character in this illustration. Answer with JSON only, using these keys: "
    '"subject" (one of "1girl", "1boy", "1other"), '
    '"appearance" (one sentence: hair, eyes, build, skin, distinguishing marks), '
    '"outfit" (one sentence listing every clothing item and accessory), '
    '"style" (one sentence: art style, line work, coloring).'
)
_SUBJECTS = {"1girl", "1boy", "1other"}


def parse_json_block(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return {}
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def default_trigger(project_name: str, suffix: str = "chr") -> str:
    return re.sub(r"[^a-z0-9]", "", project_name.lower()) + suffix


def _text(value) -> str:
    """VLM JSON is loosely typed (null, lists, nested objects); these strings end up in every prompt."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ", ".join(t for t in (_text(v) for v in value) if t)
    if isinstance(value, dict):
        return ", ".join(f"{k}: {_text(v)}" for k, v in value.items() if _text(v))
    return str(value).strip()


def build_bible(tag_text: str, vlm_text: str) -> CharacterBible:
    tags = split_tags(tag_text)
    info = parse_json_block(vlm_text)
    subject = info.get("subject")
    if not (isinstance(subject, str) and subject in _SUBJECTS):
        subject = next((t for t in tags if t in _SUBJECTS), "1girl")
    return CharacterBible(
        subject=subject,
        tags=[Tag(name=t, category=classify(t)) for t in tags if t not in SUBJECT_TAGS],
        description=_text(info.get("appearance")),
        outfit=_text(info.get("outfit")),
        style=_text(info.get("style")),
    )
