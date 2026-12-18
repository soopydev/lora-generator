"""POV concept outputs (first-person actions, 2026-12-06): prompts, sizes, captions, checks, plans, Test rows.

`uv run python -m tests.golden_pov_cases --write` rewrites tests/golden/pov.json. Do that only on purpose, when a
change to POV flows is intended (read the new file through: every prompt, by eye)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from chargen.kinds.concept import CONCEPT as K
from chargen.models import Candidate, CastSlot, ConceptBible, Panel, Person, RunOptions, Shot
from tests.golden_concept_cases import ANNA, BEN, BAD_TAGS, OVERRIDE, PERSON_FIELDS, _project

GOLDEN = Path(__file__).parent / "golden" / "pov.json"
VIEWER = Person(gender="1boy", age="adult", skin="light skin", hair_color="black hair", outfit="suit",
                role="holds out banknotes to her")
RIKA = CastSlot(role="takes the money", character="rika", trigger="rikachr", subject="1girl", share=50,
                identity=["red eyes", "long hair", "black hair"])
GOOD_TAGS = ["1girl", "1boy", "pov", "pov hands", "banknote", "red hair", "short hair", "smile", "cafe",
             "anime coloring"]
PLAIN_TAGS = ["1girl", "solo", "pov", "banknote", "white background", "simple background"]
BIBLES = {
    "pov_hands_one": ConceptBible(concept_type="action", camera="pov", trigger="paycpt", tags=["banknote"], people=1,
                                  description="She takes the money the viewer holds out.", views=["front", "below"],
                                  viewer=CastSlot(role="holds out banknotes to her", gender="1boy"),
                                  viewer_body=[True, False]),
    "pov_two": ConceptBible(concept_type="action", camera="pov", trigger="tapecpt", people=2, genders="women",
                            setting="in a hospital corridor", views=["below", "front"], viewer_body=[False, True],
                            slots=[CastSlot(role="holds the tape out towards the viewer"), CastSlot(gender="1girl")]),
    "pov_character": ConceptBible(concept_type="action", camera="pov", trigger="paycpt", tags=["banknote"], people=1,
                                  views=["front", "front"], viewer=CastSlot(role="holds out banknotes to her"),
                                  viewer_body=[True, True], slots=[RIKA]),
}


def _shots(p) -> list[Shot]:
    axes = K.axes(p)
    out = []
    for i, angle in enumerate(axes["angle"]):
        for j, expression in enumerate(list(axes["expression"])[:2]):
            cast = [ANNA, BEN][: p.bible.people] if (i + j) % 2 == 0 else [BEN, ANNA][: p.bible.people]
            slot = p.bible.cast_slots()[0]
            if slot.character and j == 0:  # the cast character plays person 1
                cast = [Person(gender=slot.subject, character=slot.character, trigger=slot.trigger,
                               identity=list(slot.identity), role=slot.role), *cast[1:]]
            out.append(Shot(id=f"g_{angle}_{expression}", framing="full_body", angle=angle, pose="action",
                            expression=expression,
                            background=list(axes["background"])[(i * 3 + j) % len(axes["background"])],
                            cast=cast, viewer=VIEWER, tagger_tags=GOOD_TAGS,
                            style="watercolor (medium)" if j == 1 else None))
    return out


def _case(key: str, bible: ConceptBible) -> dict:
    options = RunOptions(style_mode="varied", alt_style_share=0.4, include_sheet=False, reg_images=True)
    p = _project(key, bible, options)
    p.input_sizes = [(1256, 1672), (1920, 1080)]
    flags = [Candidate(id=c, seed=0, tags=tags) for c, tags in (("b", BAD_TAGS), ("g", GOOD_TAGS), ("p", PLAIN_TAGS))]
    out: dict = {"analyze_prompt": K.analyze_prompt(p), "panel_keys": K.panel_keys(p), "panels": {}, "shots": {},
                 "plans": {}}
    for k in K.panel_keys(p):
        refs = K.panel_refs(p, k)
        panel = Panel(key=k, notes="the banknotes are fanned out")
        out["panels"][k] = {"refs": [r.role for r in refs], "label": K.panel_label(p, k),
                            "size": list(K.panel_size(p, k)), "prompt": K.panel_prompt(p, panel, refs),
                            "override": K.panel_prompt(p, Panel(key=k, prompt_override=OVERRIDE), refs),
                            "flags": [K.mismatches(p, panel, c) for c in flags]}
    shots = _shots(p)
    p.shots = shots
    for s in shots:
        refs = K.shot_refs(p, s)
        out["shots"][s.id] = {"refs": [(r.role, r.label, r.panel) for r in refs], "prompt": K.shot_prompt(p, s, refs),
                              "reframe": K.reframe(p, s), "size": list(K.shot_size(p, s)),
                              "background_fix": K.background_fix(p, s, ["white background", "simple background"]),
                              "tags": K.tag_caption(p, s), "nl": K.nl_instruction(p, s),
                              "flags": [K.mismatches(p, s, c) for c in flags]}
    for seed in (0, 7):
        q = p.model_copy(update={"options": options.model_copy(update={"seed": seed, "shot_count": 8})})
        include = {f: True for f in ("id", "framing", "angle", "pose", "expression", "background", "style")} | {
            "cast": {"__all__": PERSON_FIELDS | {"role"}}, "viewer": PERSON_FIELDS | {"role"}}
        out["plans"][str(seed)] = [s.model_dump(mode="json", include=include) for s in K.generate_shots(q)]
    out["suggest"] = K.suggest_prompts(p)
    return out


def pov_golden() -> dict:
    return {key: _case(key, bible) for key, bible in BIBLES.items()}


if __name__ == "__main__" and "--write" in sys.argv:
    GOLDEN.parent.mkdir(exist_ok=True)
    GOLDEN.write_text(json.dumps(pov_golden(), indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {GOLDEN}")
