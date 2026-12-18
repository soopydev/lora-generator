"""Reference images for Qwen-Image-2.1 edit prompts.

A prompt names its references by role ({concept}, {front}, {person1}); the order the references are passed in decides
their <imageN> number. Adding or dropping a reference therefore never breaks a prompt or a user's prompt override."""
from __future__ import annotations

import re
from dataclasses import dataclass

POSE_GUIDE = "pose_guide"  # role of the rendered stick figure (chargen.poses)


@dataclass(frozen=True)
class Ref:
    role: str                  # placeholder name, unique per render
    label: str                 # what the "<imageN> is ..." line says about it
    panel: str | None = None   # the approved sheet panel the image comes from
    source: int | None = None  # index into Project.inputs() (the uploaded references)
    portrait: int | None = None  # index into the shot's cast: an Anima portrait of that pool person (interactions)
    project: str | None = None   # the project `panel` belongs to, when not this one (a cast character's sheet)


def numbering(refs: list[Ref]) -> dict[str, str]:
    roles = [r.role for r in refs]
    if len(set(roles)) != len(roles):
        raise ValueError(f"duplicate reference roles: {roles}")
    return {r.role: f"<image{i}>" for i, r in enumerate(refs, start=1)}


def ref_lines(refs: list[Ref]) -> list[str]:
    numbering(refs)  # duplicate roles fail every render, not only those with a prompt override
    return [f"<image{i}> is {r.label}." for i, r in enumerate(refs, start=1)]


_PLACEHOLDER = re.compile(r"\{(\w+)\}")


def render(text: str, refs: list[Ref]) -> str:
    """{role} -> <imageN> for the roles in refs; any other brace text is left alone."""
    tags = numbering(refs)
    return _PLACEHOLDER.sub(lambda m: tags.get(m.group(1), m.group(0)), text)


def legend(refs: list[Ref]) -> list[tuple[str, str]]:
    return [(f"<image{i}>", r.role) for i, r in enumerate(refs, start=1)]
