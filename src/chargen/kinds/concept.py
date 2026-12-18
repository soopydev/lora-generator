"""Concept projects (an outfit or an action): a mannequin sheet (or, with the mannequins off, the references as
the view panels), random generic people, inverted captions."""
from __future__ import annotations

import random

from .. import concept_prompts as cp
from ..concept_prompts import concept_axes, is_interaction, is_pov
from ..bible import default_trigger
from ..cast import sample_casts, sample_interaction_casts, sample_viewers
from ..concept_bible import analyze_prompt, build_concept_bible
from ..concept_captions import concept_mismatches, nl_instruction, tag_caption
from ..concept_vocab import (ACTION_PANELS, CONCEPT_PANEL_LABEL, MALE, POV_VIEW_LABEL, VIEW_LABEL, concept_panel_keys,
                             panel_size, pov_size, shot_size, value_genders, view_index)
from ..lora_grid import suggest_concept_prompts
from ..models import Panel, Person
from ..plan_fit import plan_axes
from ..shotlist import add_fill_shot, generate_shots

def rebuild_panels(p) -> None:
    """The panel set for the bible's concept type, sex option, people count and mannequin option; panels that stay
    keep their images. Callers refuse the change once panels have drawn images (cp.sheet_drawn). With the mannequins
    on, the references approved as their own panels (mannequins off) are dropped: those panels are drawn again."""
    b = p.bible
    if p.source == "lora":  # drawn by the old LoRA: there is no sheet
        return
    old = {x.key: x for x in p.panels}
    p.panels = [old.get(k) or Panel(key=k)
                for k in concept_panel_keys(b.concept_type, b.genders, b.people, len(p.inputs()), b.camera,
                                            b.mannequins)]
    if b.mannequins:
        refs = set(p.inputs())
        for panel in p.panels:
            panel.candidates = [c for c in panel.candidates if c.path not in refs]
            if panel.candidate(panel.approved) is None:
                panel.approved = None


def _ref_size(p, i: int | None) -> tuple[int, int] | None:
    """A reference's recorded (w, h); None for projects made before sizes were recorded."""
    return p.input_sizes[i] if i is not None and i < len(p.input_sizes) else None


CAST_AXIS = "cast."  # coverage / fill-in axis names for cast traits, e.g. "cast.hair_color"


class ConceptKind:
    export_prefix = "concept"

    @staticmethod
    def _outfit(p) -> bool:
        return p.bible.concept_type == "outfit"

    def default_trigger(self, p):
        return default_trigger(p.name, "cpt")  # a plain name ("serafuku") is a word the base model already knows

    def analyze_prompt(self, p):
        return analyze_prompt(p.bible.concept_type)

    def analyze_inputs(self, p):
        return p.inputs()

    def build_bible(self, p, results):
        return build_concept_bible(p.bible.concept_type, results)

    # ---------- mannequin sheet ----------
    def panel_keys(self, p):
        # a project made before the male panels, or a group action made before view panels, keeps its own set
        present = {pl.key for pl in p.panels}
        b = p.bible
        keys = concept_panel_keys(b.concept_type, b.genders, b.people, len(p.inputs()), b.camera,
                                  b.mannequins) + ACTION_PANELS
        return [k for k in dict.fromkeys(keys) if k in present]

    def panel_source(self, p, key):
        return None if view_index(key) is not None else cp.panel_source(key)

    def panel_label(self, p, key):
        if (i := view_index(key)) is not None:
            labels = POV_VIEW_LABEL if is_pov(p) else VIEW_LABEL
            return f"reference {i + 1}, {labels[cp.panel_view(p, key)]}"
        return CONCEPT_PANEL_LABEL.get(key, key.replace("_", " "))  # e.g. a panel from an older version

    def after_analyze(self, p):
        rebuild_panels(p)  # the analysis decides how many people, hence the panel set

    def panel_size(self, p, key):
        if is_pov(p) and (i := view_index(key)) is not None:
            return pov_size(_ref_size(p, i), p.bible.people)
        return panel_size(key.removesuffix(MALE), p.bible.people)

    def panel_refs(self, p, key):
        return cp.panel_refs(p, key)

    def panel_prompt(self, p, panel, refs):
        return cp.panel_prompt(p, panel, refs)

    def sheet_shots(self, p):
        return []  # mannequin panels would teach the LoRA mannequins, the references their own people

    # ---------- shot list ----------
    def axes(self, p):
        axes = concept_axes(p.bible)
        views = {cp.panel_view(p, pl.key) for pl in p.panels if view_index(pl.key) is not None}
        if views:  # an interaction plans only the angles its view panels show
            axes = {**axes, "angle": {k: v for k, v in axes["angle"].items() if k in views}}
        if is_pov(p):  # a POV keeps its panel's crop: one framing (coverage skips it, nothing is reframed)
            axes = {**axes, "framing": {"full_body": axes["framing"]["full_body"]}}
        return axes

    def pair(self, p) -> tuple[str, str]:
        return ("pose", "angle") if self._outfit(p) else ("framing", "angle")  # an action has a single "pose"

    def new_casts(self, p, count: int, seed, gender: str | None = None,
                  characters: bool = True) -> list[list[Person]]:
        """gender: draw everyone as that gender (a fill-in forced to a one-gender trait). characters: put the cast
        characters of an interaction into their share of the casts."""
        pool = p.options.subject_pool
        if self._outfit(p):  # the concept is the outfit: no outfit list is ever drawn, shared or per gender
            pool = {d: v for d, v in pool.items() if d.partition(":")[0] != "outfit"}
        if gender:
            pool = {**pool, "gender": [gender]}
        seed = f"{p.name}:{seed}"  # seed 0 projects differ too
        if is_interaction(p):
            return sample_interaction_casts(pool, p.bible.cast_slots(), count, seed, characters)
        return sample_casts(pool, [p.bible.people] * count, seed)

    def new_viewers(self, p, count: int, seed) -> list[Person | None]:
        """POV: a viewer per shot (gender, skin, outfit for the sleeves), else None."""
        if not is_pov(p):
            return [None] * count
        return sample_viewers(p.options.subject_pool, p.bible.viewer, count, f"{p.name}:{seed}")

    def deal(self, p, shots, seed) -> None:
        """New people (and a POV viewer) for these shots, in one draw so the pool's balance holds."""
        casts, viewers = self.new_casts(p, len(shots), seed), self.new_viewers(p, len(shots), seed)
        for shot, cast, viewer in zip(shots, casts, viewers):
            shot.cast, shot.viewer = cast, viewer

    def generate_shots(self, p):
        options = p.options.model_copy(update={"outfit_mode": "fixed"})  # the concept decides the clothing
        axes = plan_axes(p, full := self.axes(p))
        shots = generate_shots(options, axes=axes, pair=self.pair(p), fitted=axes is not full)
        self.deal(p, shots, p.options.seed)
        return shots

    def fill_shot(self, p, axis, value, rng):
        """One more shot (appended to p.shots); axis "cast.<trait>" forces that trait on its first pool person."""
        rng = rng or random.Random()
        trait = axis[len(CAST_AXIS):] if axis and axis.startswith(CAST_AXIS) else None
        axis, forced = (None, None) if trait else (axis, value)
        shot = add_fill_shot(p, axis, forced, rng, axes=plan_axes(p, self.axes(p), keep=(axis, forced)))
        cast = self.new_casts(p, 1, rng.random())[0]
        genders = value_genders(p.options.subject_pool, trait, value) if trait else []
        slots = p.bible.cast_slots() if is_interaction(p) else []
        fixed = lambda j: slots[j].gender if j < len(slots) else ""
        # the first pool person who may have the trait: cast characters keep their look, a slot's set gender stays
        i = next((j for j, c in enumerate(cast) if not c.is_character()
                  and (not genders or not fixed(j) or fixed(j) in genders)), None)
        if trait and i is not None:
            if genders and cast[i].gender not in genders:
                # a one-gender trait (buzz cut) or a gender: the person is redrawn as a gender that may have it, so
                # their other traits fit too (batch B review: a relabelled "1boy" kept a sundress and twin braids)
                person = self.new_casts(p, 1, rng.random(), gender=rng.choice(genders), characters=False)[0][i]
                cast[i] = person.model_copy(update={"role": cast[i].role})
            setattr(cast[i], trait, value)
        shot.cast = cast
        # only POV draws one more number: a scene project's fill-ins stay as they were
        shot.viewer = self.new_viewers(p, 1, rng.random())[0] if is_pov(p) else None
        return shot

    def shot_refs(self, p, shot):
        return cp.shot_refs(p, shot)

    def shot_prompt(self, p, shot, refs):
        return cp.shot_prompt(p, shot, refs)

    def reframe(self, p, shot):
        return cp.reframe_prompt(p, shot)

    def background_fix(self, p, shot, tags):
        return cp.background_fix_prompt(p, shot, tags)

    def shot_size(self, p, shot):
        if is_pov(p):  # the shape of the reference its panel copies
            return pov_size(_ref_size(p, view_index(cp.view_panel(p, shot))), max(1, len(shot.cast)))
        return shot_size(shot.framing, max(1, len(shot.cast)))

    # ---------- review, captions, test ----------
    def mismatches(self, p, item, cand):
        return [] if getattr(item, "imported", False) else concept_mismatches(p, item, cand)

    def tag_caption(self, p, shot):
        return tag_caption(shot, p.bible, p.options)

    def nl_instruction(self, p, shot):
        return nl_instruction(shot, p.bible, p.options)

    def suggest_prompts(self, p):
        return suggest_concept_prompts(p)


CONCEPT = ConceptKind()
