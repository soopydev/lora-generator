"""Character projects: one illustration, a turnaround sheet, the character in varied shots."""
from __future__ import annotations

from .. import prompts
from ..bible import ANALYZE_PROMPT, build_bible, default_trigger
from ..captions import build_tag_caption, nl_instruction
from ..coverage import candidate_mismatches
from ..lora_grid import suggest_prompts
from ..models import Candidate, Shot
from ..plan_fit import plan_axes, plan_outfits
from ..shotlist import PAIR, add_fill_shot, generate_shots
from ..vocab import (AXES, FRAMING_SIZE, PANEL_AS_SHOT, PANEL_KEYS, PANEL_LABEL, PANEL_SIZE,
                     SHEET_DATASET_PRIORITY)


class CharacterKind:
    export_prefix = "character"

    def default_trigger(self, p):
        return default_trigger(p.name)

    def analyze_prompt(self, p):
        return ANALYZE_PROMPT

    def analyze_inputs(self, p):
        return p.inputs()

    def build_bible(self, p, results):
        return build_bible(*results[0])

    def after_analyze(self, p):
        pass

    def panel_keys(self, p):
        return PANEL_KEYS

    def panel_label(self, p, key):
        return PANEL_LABEL[key]

    def panel_source(self, p, key):
        return None if key == "front" else "front"

    def panel_size(self, p, key):
        return PANEL_SIZE[key]

    def panel_refs(self, p, key):
        return prompts.panel_refs(key)

    def panel_prompt(self, p, panel, refs):
        return prompts.panel_prompt(panel.key, panel.notes, p.bible, refs, panel.prompt_override)

    def sheet_shots(self, p) -> list[Shot]:
        """Approved panels that go into the dataset (RunOptions.include_sheet, capped by sheet_cap)."""
        shots = []
        if p.options.include_sheet:
            for key in SHEET_DATASET_PRIORITY[: p.options.sheet_cap]:
                path = p.panel(key).approved_path()
                if path:
                    shots.append(Shot(id=f"sheet_{key}", panel=key, **PANEL_AS_SHOT[key],
                                      candidates=[Candidate(id="panel", seed=0, status="done", path=path)],
                                      approved="panel"))
        return shots

    def axes(self, p):
        return AXES

    def pair(self, p):
        return PAIR

    def generate_shots(self, p):
        options = p.options.model_copy(update={"alt_outfits": plan_outfits(p)})
        axes = plan_axes(p, full := self.axes(p))
        return generate_shots(options, axes=axes, fitted=axes is not full)

    def fill_shot(self, p, axis, value, rng):
        return add_fill_shot(p, axis, value, rng, axes=plan_axes(p, self.axes(p), keep=(axis, value)))

    def shot_refs(self, p, shot):
        return prompts.shot_refs(shot)

    def shot_prompt(self, p, shot, refs):
        return prompts.shot_prompt(shot, p.bible, refs)

    def shot_size(self, p, shot):
        return FRAMING_SIZE[shot.framing]

    def reframe(self, p, shot):
        return None

    def background_fix(self, p, shot, tags):
        return None  # scene-first prompts already fixed character backgrounds (spike: 10/10)

    def mismatches(self, p, item, cand):
        return [] if getattr(item, "imported", False) else candidate_mismatches(item, cand)

    def tag_caption(self, p, shot):
        return build_tag_caption(shot, p.bible, p.options)

    def nl_instruction(self, p, shot):
        return nl_instruction(shot, p.bible, p.options)

    def suggest_prompts(self, p):
        return suggest_prompts(p)


CHARACTER = CharacterKind()
