"""Character-flow outputs recorded before the concept refactor (2026-12-03).

`uv run python -m tests.golden_cases --write` rewrites tests/golden/character.json. Do that only on purpose, when a
change to the character flow is intended. Refactors change the call sites below, never the JSON."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from chargen.kinds.character import CHARACTER as K
from chargen.models import Candidate, CharacterBible, Panel, Project, RunOptions, Shot, Tag, TagCategory as C
from chargen.prompts import ORIGINAL, refs_for
from chargen.vocab import AXES, AXIS_ORDER, PANEL_KEYS

GOLDEN = Path(__file__).parent / "golden" / "character.json"
BIBLE = CharacterBible(
    trigger="atarichr", subject="1girl", description="short silver hair, green eyes", outfit="red hoodie",
    style="soft cel shading",
    tags=[Tag(name="blue hair", category=C.IDENTITY), Tag(name="school uniform", category=C.OUTFIT),
          Tag(name="anime coloring", category=C.STYLE)],
)
TAGGER = ["1girl", "solo", "blue hair", "school uniform", "smile", "indoors", "table", "anime coloring", "from side"]
BAD_TAGS = ["2girls", "full body", "white background", "from side", "portrait"]
OPTIONS = {"fixed_locked": RunOptions(), "varied_varied": RunOptions(outfit_mode="varied", style_mode="varied")}
PLAN_FIELDS = [*AXIS_ORDER, "id", "outfit", "style"]
OVERRIDE = "Use {front} and {original}, follow {pose_guide}; keep {x} and {}."


def _shots() -> list[Shot]:
    out, i = [], 0
    for framing in AXES["framing"]:
        for angle in AXES["angle"]:
            for pose in ("standing", "walking", "looking_back", "sitting"):
                i += 1
                out.append(Shot(id=f"g{i:03d}", framing=framing, angle=angle, pose=pose, expression="smile",
                                background=["white", "cafe", "night"][i % 3], tagger_tags=TAGGER))
    out.append(Shot(id="alt", framing="upper_body", angle="front", pose="waving", expression="angry",
                    background="park", outfit="pajamas", style="watercolor (medium)", tagger_tags=TAGGER))
    out.append(Shot(id="ovr", framing="full_body", angle="front", pose="standing", expression="smile",
                    background="white", prompt_override="custom prompt"))
    return out


def character_golden() -> dict:
    """Everything goes through the character kind, so the golden test covers that layer too."""
    shots = _shots()
    p = Project(name="g", bible=BIBLE, shots=shots)
    bad = Candidate(id="c", seed=0, tags=BAD_TAGS)
    data: dict = {"shots": {}, "panels": {}, "captions": {}, "mismatches": {}, "plans": {}}
    for s in shots:
        refs = K.shot_refs(p, s)
        data["shots"][s.id] = {"refs": [r.role for r in refs], "prompt": K.shot_prompt(p, s, refs)}
        data["mismatches"][s.id] = K.mismatches(p, s, bad)
    for key in PANEL_KEYS:
        data["mismatches"][f"panel/{key}"] = K.mismatches(p, Panel(key=key), bad)
        for with_front in (False, True):
            refs = refs_for(ORIGINAL, "front") if with_front else refs_for(ORIGINAL)
            data["panels"][f"{key}/{with_front}"] = K.panel_prompt(p, Panel(key=key, notes="long braid"), refs)
    for name, opts in OPTIONS.items():
        po = p.model_copy(update={"options": opts})
        for s in shots:
            data["captions"][f"{name}/{s.id}"] = [K.tag_caption(po, s), K.nl_instruction(po, s)]
        for seed in (0, 7):
            for n in (5, 40, 100):
                o = opts.model_copy(update={"seed": seed, "shot_count": n})
                plan = K.generate_shots(p.model_copy(update={"options": o}))
                data["plans"][f"{name}/{seed}/{n}"] = [{f: getattr(s, f) for f in PLAN_FIELDS} for s in plan]
    data["suggest"] = K.suggest_prompts(p)
    data["kind"] = _kind_section(p)
    return data


def _kind_section(p: Project) -> dict:
    """The rest of the kind interface: panel refs and sizes, sheet items, overrides with {role} placeholders."""
    out: dict = {"default_trigger": K.default_trigger(p), "export_prefix": K.export_prefix,
                 "analyze_prompt": K.analyze_prompt(p), "panel_keys": K.panel_keys(p)}
    for key in PANEL_KEYS:
        refs = K.panel_refs(p, key)
        out[f"panel/{key}"] = {"refs": [r.role for r in refs], "size": list(K.panel_size(p, key)),
                               "label": K.panel_label(p, key),
                               "override": K.panel_prompt(p, Panel(key=key, prompt_override=OVERRIDE), refs)}
    for s in _shots()[:24]:
        refs = K.shot_refs(p, s)
        out[f"shot/{s.id}"] = {"size": list(K.shot_size(p, s)),
                               "override": K.shot_prompt(p, s.model_copy(update={"prompt_override": OVERRIDE}), refs)}
    q = p.model_copy(deep=True)
    for i, panel in enumerate(q.panels):
        panel.candidates = [Candidate(id="c", seed=0, status="done", path=f"sheet/{panel.key}.png")]
        panel.approved = "c" if i != 2 else None  # one panel not approved
    for cap in (4, 6):
        for include in (True, False):
            q.options = RunOptions(sheet_cap=cap, include_sheet=include)
            out[f"sheet_shots/{cap}/{include}"] = [s.model_dump(mode="json", include={*PLAN_FIELDS, "panel", "approved"})
                                                   for s in K.sheet_shots(q)]
    return out


if __name__ == "__main__" and "--write" in sys.argv:
    GOLDEN.parent.mkdir(exist_ok=True)
    GOLDEN.write_text(json.dumps(character_golden(), indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {GOLDEN}")
