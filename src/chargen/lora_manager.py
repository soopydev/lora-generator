"""Reads what LoRA Manager (github.com/willmiao/ComfyUI-Lora-Manager), the ComfyUI extension, knows about each LoRA, for
the character designer's catalog (design 2026-12-17).

From its <name>.metadata.json next to each LoRA, and never by asking it: many of its GET requests change something, also
"excluded" and those for a LoRA's details, and its list is empty while it starts. chargen only ever reads the files.
The catalog works without them: with its "centralized" storage setting they are elsewhere."""
from __future__ import annotations

import html
import json
import logging
import os
import re
import statistics
from dataclasses import dataclass
from pathlib import Path

from .rating import minor_words

log = logging.getLogger("chargen.lora_manager")

MAX_TEXT = 600
MAX_PROMPTS = 3
ADULT_LEVEL = 8  # Civitai: 1 PG, 2 PG-13, 4 R, 8 X, 16 XXX
_LORA = re.compile(r"<lora:[^:>]+:(-?\d*\.?\d+)")


@dataclass(frozen=True)
class LmLora:
    file: str                 # as ComfyUI names it
    title: str
    base_model: str           # "Illustrious", "Anima", "Unknown", ...
    tags: tuple[str, ...]
    words: tuple[str, ...]    # Civitai's trained words: often a whole caption per entry
    description: str          # plain text, written by whoever uploaded it
    prompts: tuple[str, ...]  # of the example images
    strength: float | None
    preview: str              # an image or video on the disk, "" for none
    preview_time: int         # when that file was changed
    nsfw_level: int           # of the preview; 0: unknown
    adult: bool
    favorite: bool
    excluded: bool            # the user excluded it in LoRA Manager
    minors: tuple[str, ...]   # minor-coded words in all of these texts, before they are cut


def read(folders: list[str], names: list[str], before: dict[str, LmLora] | None = None) -> dict[str, LmLora]:
    """What it knows about ComfyUI's LoRAs: folders are ComfyUI's, names its file names below them. before: the last
    result, kept for a file that cannot be read right now (LoRA Manager may be writing it)."""
    out = {}
    for name in names:
        rel = name.replace("\\", "/")
        lora = next((f for d in folders if (f := Path(d) / rel).is_file()), None)  # as ComfyUI: the first folder wins
        if lora is None:
            continue
        try:
            out[name] = _lora(name, lora, _dict(json.loads(lora.with_suffix(".metadata.json").read_text(encoding="utf-8"))))
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as e:
            log.warning("LoRA Manager's file of %s cannot be read: %s", name, e)
            if before and name in before:
                out[name] = before[name]
    return out


def _lora(name: str, lora: Path, info: dict) -> LmLora:
    civitai = _dict(info.get("civitai"))
    prompts = [p for i in _list(civitai.get("images")) if (p := _text(_dict(_dict(i).get("meta")).get("prompt"), None))]
    level = info.get("preview_nsfw_level")
    level = level if isinstance(level, int) else 0
    preview, changed = _preview(info.get("preview_url"))
    title, tags = _text(info.get("model_name")) or lora.stem, _texts(info.get("tags"))
    words = _texts(civitai.get("trainedWords")) or _texts(info.get("trainedWords"))
    description = _plain(info.get("modelDescription"))
    return LmLora(
        file=name, title=title, base_model=_text(info.get("base_model")),
        tags=tags, words=words, description=_cut(description), prompts=tuple(_cut(p) for p in prompts[:MAX_PROMPTS]),
        strength=_strength(info.get("usage_tips"), prompts), preview=preview, preview_time=changed, nsfw_level=level,
        adult=_dict(civitai.get("model")).get("nsfw") is True or level >= ADULT_LEVEL,
        favorite=info.get("favorite") is True, excluded=info.get("exclude") is True,
        minors=tuple(minor_words(", ".join((title, *tags, *words, description, *prompts)))))


def _dict(v) -> dict:
    return v if isinstance(v, dict) else {}


def _list(v) -> list:
    return v if isinstance(v, list) else []


def _text(v, limit: int | None = 200) -> str:
    return " ".join(v.split())[:limit] if isinstance(v, str) else ""


def _texts(v) -> tuple[str, ...]:
    return tuple(t for x in _list(v) if (t := _text(x, MAX_TEXT)))


def _cut(text: str) -> str:
    return text if len(text) <= MAX_TEXT else text[:MAX_TEXT].rsplit(" ", 1)[0]


def _plain(v) -> str:
    """Civitai's HTML as one line of text."""
    if not isinstance(v, str):
        return ""
    text = re.sub(r"</?(?:p|br|li|h\d|div|ul|ol)\b[^>]*>", " ", v)
    return " ".join(html.unescape(re.sub(r"<[^>]*>", "", text)).split())


def _strength(tips, prompts: list[str]) -> float | None:
    """The user's usage tip, else the middle of the strengths in example prompts that use no other LoRA.
    Examples above 1.5 or below 0 show the ends of a slider, not how it is usually set: None."""
    try:
        tips = _dict(json.loads(tips))
    except (TypeError, ValueError):
        tips = {}
    number = lambda key: v if isinstance(v := tips.get(key), (int, float)) and not isinstance(v, bool) and v else None
    if (s := number("strength")) is not None:
        return float(s)
    if limits := [s for s in (number("strength_min"), number("strength_max")) if s is not None]:
        # a slider that works both ways ("-3 to 3") has no usual strength
        return sum(limits) / len(limits) if min(limits) * max(limits) > 0 else None
    used = [float(m[0]) for p in prompts if len(m := _LORA.findall(p)) == 1]
    return statistics.median(used) if used and all(0 < s <= 1.5 for s in used) else None


def _preview(path) -> tuple[str, int]:
    """(the file, when it was changed); ("", 0) when it is not there."""
    if not isinstance(path, str) or not os.path.isabs(path):
        return "", 0
    try:
        return path, os.stat(path).st_mtime_ns
    except (OSError, ValueError):
        return "", 0
