"""Caption building. The run options decide which traits the trigger absorbs (pruned) vs. stay explicit."""
from __future__ import annotations

import re

from .models import CharacterBible, RunOptions, Shot, TagCategory
from .prompts import style_phrase
from .tags import SUBJECT_TAGS, classify, split_tags
from .vocab import AXES, AXIS_ORDER, FACE_FRAMINGS


def planned_tags(shot: Shot) -> list[str]:
    out: list[str] = []
    for axis in AXIS_ORDER:
        if axis == "pose" and shot.framing in FACE_FRAMINGS:
            continue
        value = AXES[axis].get(getattr(shot, axis))  # an imported image's axis can be UNKNOWN
        if value is not None:
            out += split_tags(value.tag)
    return out


def _dedup(items: list[str]) -> list[str]:
    return [t for t in dict.fromkeys(items) if t]


def normalize_trigger(trigger: str) -> str:
    """The trigger must be the same token sequence in tags and in natural language (Qwen3 is case-sensitive)."""
    return " ".join(trigger.split()).lower()


def has_trigger(text: str, trigger: str) -> bool:
    """The trigger is in a prompt, as a whole word."""
    return bool(trigger) and re.search(rf"(?<![\w]){re.escape(trigger)}(?![\w])", text) is not None


def build_tag_caption(shot: Shot, bible: CharacterBible, options: RunOptions) -> str:
    trigger = normalize_trigger(bible.trigger)
    prune = {TagCategory.IDENTITY}
    drop = set(bible.tags_in(TagCategory.IDENTITY)) | SUBJECT_TAGS | {trigger}
    extra: list[str] = []
    alt_outfit, alt_style = split_tags(shot.outfit or ""), split_tags(shot.style or "")

    if alt_outfit:
        extra += alt_outfit
    else:
        prune.add(TagCategory.OUTFIT)
        drop |= set(bible.tags_in(TagCategory.OUTFIT))
        if options.outfit_mode == "varied" and trigger:
            extra.append(f"{trigger} outfit")

    if alt_style:
        extra += alt_style
    else:
        prune.add(TagCategory.STYLE)
        drop |= set(bible.tags_in(TagCategory.STYLE))

    # Only what the tagger saw in the image: renders do not always follow the plan (spike 1), and a
    # caption claiming "from behind" for a frontal image would teach the LoRA the wrong angle.
    body = [t for t in shot.tagger_tags if t not in drop and classify(t) not in prune]
    return ", ".join(_dedup([bible.subject, "solo", trigger, *extra, *body]))


def nl_instruction(shot: Shot, bible: CharacterBible, options: RunOptions) -> str:
    trigger = normalize_trigger(bible.trigger)
    alt_style = split_tags(shot.style or "")
    rules = [
        f'Refer to the character only as "{trigger}".',
        "Do not describe hair color, hairstyle, eye color or other permanent physical features.",
    ]
    if split_tags(shot.outfit or ""):
        rules.append("Describe the clothing briefly.")
    elif options.outfit_mode == "varied":
        rules.append(f'Say that the character wears the "{trigger} outfit" without describing it.')
    else:
        rules.append("Do not describe the clothing.")
    if alt_style:
        rules.append(f"Mention that the image is drawn in a {style_phrase(', '.join(alt_style))} style.")
    else:
        rules.append("Do not describe the art style.")
    return (
        "Write one or two sentences describing this image as a caption for training an image generation model. "
        "Describe the pose, camera framing and angle, facial expression and the setting. "
        + " ".join(rules)
        + " Output only the caption."
    )


_QUOTES = "\"'“”‘’"


def clean_nl(text: str, trigger: str) -> str:
    trigger = normalize_trigger(trigger)
    t = re.sub(r"^\s*caption\s*:\s*", "", text.strip(), flags=re.IGNORECASE)
    t = " ".join(t.split())
    word = re.escape(trigger) if trigger else None
    if word:
        # The instruction quotes the trigger, so the VLM tends to echo '"trigger"' / '"trigger outfit"'.
        t = re.sub(rf"[{_QUOTES}]({word}(?:\s+outfit)?)[{_QUOTES}]", r"\1", t, flags=re.IGNORECASE)
    # Strip outer quotes only when they are the only pair, i.e. they really wrap the whole caption.
    if len(t) >= 2 and t[0] in _QUOTES and t[-1] in _QUOTES and sum(ch in _QUOTES for ch in t) == 2:
        t = t[1:-1].strip()
    if not word:
        return t
    # Whole-word, case-insensitive: "Atarichr" becomes the exact trigger; "Anna" does not count as "ann".
    t = re.sub(rf"\b{word}\b", lambda _: trigger, t, flags=re.IGNORECASE)
    if not re.search(rf"\b{word}\b", t):
        t = f"{trigger}, {t[:1].lower()}{t[1:]}" if t else trigger
    return t
