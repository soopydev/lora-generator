"""Concept outputs (outfits, one-person actions) recorded before interaction concepts (2026-12-05).

`uv run python -m tests.golden_concept_cases --write` rewrites tests/golden/concept.json. Do that only on purpose,
when a change to these flows is intended. Interactions (actions with 2+ people) are deliberately not covered."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from chargen.kinds.concept import CONCEPT as K
from chargen.models import Candidate, ConceptBible, Panel, Person, Project, RunOptions, Shot

GOLDEN = Path(__file__).parent / "golden" / "concept.json"
ANNA = Person(gender="1girl", age="young adult", skin="dark skin", hair_color="red hair", hair_style="short hair",
              outfit="hoodie, shorts")
BEN = Person(gender="1boy", age="adult", body="muscular", hair_color="black hair", hair_style="buzz cut",
             outfit="t-shirt, jeans")
TAGGER = ["1girl", "solo", "serafuku", "red neckerchief", "red hair", "short hair", "smile", "cafe", "from side",
          "anime coloring", "waving", "covered navel"]
BAD_TAGS = ["2girls", "grey skin", "bald", "full body", "white background", "from side", "blue hair", "pleated skirt"]
PERSON_FIELDS = {"gender", "age", "body", "skin", "hair_color", "hair_style", "outfit"}  # as recorded
OVERRIDE = "Use {concept} and {front}, keep {x} and {}."
BIBLES = {
    "outfit_both": ConceptBible(concept_type="outfit", trigger="serafukucpt", tags=["serafuku", "red neckerchief"],
                                description="A white sailor uniform.", genders="both"),
    "outfit_women": ConceptBible(concept_type="outfit", trigger="Serafuku Cpt", tags=["serafuku"], genders="women"),
    "outfit_men": ConceptBible(concept_type="outfit", trigger="suitcpt", tags=["suit"], genders="men",
                               setting="in an office"),
    "action_solo": ConceptBible(concept_type="action", trigger="wavecpt", tags=["waving"], people=1,
                                description="Waving with one hand."),
    "action_solo_set": ConceptBible(concept_type="action", trigger="wavecpt", people=1, genders="women",
                                    setting="at a bar counter"),
}


def _project(key: str, bible: ConceptBible, options: RunOptions) -> Project:
    p = Project(name=f"g_{key}", bible=bible, input_images=["input/ref1.png", "input/ref2.png"], options=options)
    for pl in p.panels:  # every panel approved, so references resolve
        pl.candidates = [Candidate(id="c", seed=0, status="done", path=f"sheet/{pl.key}_c.png")]
        pl.approved = "c"
    return p


def _shots(p: Project) -> list[Shot]:
    axes = K.axes(p)
    out = []
    for i, angle in enumerate(axes["angle"]):
        for j, framing in enumerate(axes["framing"]):
            out.append(Shot(id=f"g_{angle}_{framing}", framing=framing, angle=angle,
                            pose=list(axes["pose"])[(i + j) % len(axes["pose"])],
                            expression=list(axes["expression"])[i % len(axes["expression"])],
                            background=list(axes["background"])[(i * 3 + j) % len(axes["background"])],
                            cast=[BEN if (i + j) % 2 else ANNA], tagger_tags=TAGGER,
                            style="watercolor (medium)" if i == 3 else None))
    return out


def _case(key: str, bible: ConceptBible) -> dict:
    options = RunOptions(style_mode="varied", alt_style_share=0.4, include_sheet=False, reg_images=True)
    p = _project(key, bible, options)
    bad = Candidate(id="c", seed=0, tags=BAD_TAGS)
    good = Candidate(id="g", seed=0, tags=TAGGER)
    out: dict = {"default_trigger": K.default_trigger(p), "analyze_prompt": K.analyze_prompt(p),
                 "panel_keys": K.panel_keys(p), "panels": {}, "shots": {}, "plans": {}}
    for k in K.panel_keys(p):
        refs = K.panel_refs(p, k)
        panel = Panel(key=k, notes="a bow at the back")
        out["panels"][k] = {"refs": [r.role for r in refs], "label": K.panel_label(p, k),
                            "size": list(K.panel_size(p, k)), "source": K.panel_source(p, k),
                            "prompt": K.panel_prompt(p, panel, refs),
                            "override": K.panel_prompt(p, Panel(key=k, prompt_override=OVERRIDE), refs),
                            "flags": [K.mismatches(p, panel, bad), K.mismatches(p, panel, good)]}
    shots = _shots(p)
    p.shots = shots
    for s in shots:
        refs = K.shot_refs(p, s)
        out["shots"][s.id] = {"refs": [(r.role, r.label, r.panel) for r in refs], "prompt": K.shot_prompt(p, s, refs),
                              "override": K.shot_prompt(p, s.model_copy(update={"prompt_override": OVERRIDE}), refs),
                              "reframe": K.reframe(p, s), "size": list(K.shot_size(p, s)),
                              "tags": K.tag_caption(p, s), "nl": K.nl_instruction(p, s),
                              "flags": [K.mismatches(p, s, bad), K.mismatches(p, s, good)]}
    for seed in (0, 7):
        for n in (5, 40):
            q = p.model_copy(update={"options": options.model_copy(update={"seed": seed, "shot_count": n})})
            include = {f: True for f in ("id", "framing", "angle", "pose", "expression", "background", "style",
                                         "outfit")} | {"cast": {"__all__": PERSON_FIELDS}}
            out["plans"][f"{seed}/{n}"] = [s.model_dump(mode="json", include=include) for s in K.generate_shots(q)]
    out["suggest"] = K.suggest_prompts(p)
    return out


def concept_golden() -> dict:
    return {key: _case(key, bible) for key, bible in BIBLES.items()}


if __name__ == "__main__" and "--write" in sys.argv:
    GOLDEN.parent.mkdir(exist_ok=True)
    GOLDEN.write_text(json.dumps(concept_golden(), indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {GOLDEN}")
