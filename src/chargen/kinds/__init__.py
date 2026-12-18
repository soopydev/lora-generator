"""What differs between a character project and a concept project.

The pipeline, the routes and the pages ask the project's kind instead of importing character-specific code; everything
else (worker, store, export, training, the Test grid) is shared."""
from __future__ import annotations

import random
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from ..models import Candidate, Panel, Project, Shot
    from ..refs import Ref
    from ..vocab import AxisValue


class Kind(Protocol):
    export_prefix: str  # dataset/<prefix>_bible.json, <prefix>_sheet.png

    def default_trigger(self, p: Project) -> str: ...
    def analyze_prompt(self, p: Project) -> str: ...
    def analyze_inputs(self, p: Project) -> list[str]:
        """The inputs the analysis describes (one VLM run each): what build_bible reads."""
    def build_bible(self, p: Project, results: list[tuple[str, str]]): ...  # (tags, VLM text) per input image
    def after_analyze(self, p: Project) -> None:
        """Called with the new bible in place, before the analysis is saved (concepts: the panel set)."""
    def panel_keys(self, p: Project) -> list[str]: ...
    def panel_label(self, p: Project, key: str) -> str: ...
    def panel_source(self, p: Project, key: str) -> str | None:
        """The panel that must be approved before this one is drawn (None: drawn first, from the inputs)."""
    def panel_size(self, p: Project, key: str) -> tuple[int, int]: ...
    def panel_refs(self, p: Project, key: str) -> list[Ref]: ...
    def panel_prompt(self, p: Project, panel: Panel, refs: list[Ref]) -> str: ...
    def sheet_shots(self, p: Project) -> list[Shot]: ...
    def axes(self, p: Project) -> dict[str, dict[str, AxisValue]]: ...
    def pair(self, p: Project) -> tuple[str, str]:
        """The two axes whose value combination a plan should not repeat."""
    def generate_shots(self, p: Project) -> list[Shot]: ...
    def fill_shot(self, p: Project, axis: str | None, value: str | None, rng: random.Random | None) -> Shot: ...
    def shot_refs(self, p: Project, shot: Shot) -> list[Ref]: ...
    def shot_prompt(self, p: Project, shot: Shot, refs: list[Ref]) -> str: ...
    def shot_size(self, p: Project, shot: Shot) -> tuple[int, int]: ...
    def reframe(self, p: Project, shot: Shot) -> str | None:
        """A zoom prompt when the shot is rendered full body first and then zoomed in a second edit, else None."""
    def background_fix(self, p: Project, shot: Shot, tags: list[str]) -> str | None:
        """A prompt for a second edit when the finished shot (read by the tagger) lost its planned scene, else None."""
    def mismatches(self, p: Project, item: Panel | Shot, cand: Candidate) -> list[str]: ...
    def tag_caption(self, p: Project, shot: Shot) -> str: ...
    def nl_instruction(self, p: Project, shot: Shot) -> str: ...
    def suggest_prompts(self, p: Project) -> list[str]: ...


def kind_of(p: Project) -> Kind:
    # Kind modules are imported here, never at module level: they import export / coverage / lora_grid, which
    # import this package back.
    if p.source == "lora":  # drawn by an old LoRA: no sheet and no references
        from .translated import TRANSLATED_CHARACTER, TRANSLATED_CONCEPT
        return TRANSLATED_CONCEPT if p.kind == "concept" else TRANSLATED_CHARACTER
    if p.kind == "concept":
        from .concept import CONCEPT
        return CONCEPT
    if p.source == "import":  # a dataset of existing images: references instead of a sheet
        from .imported import IMPORTED_CHARACTER
        return IMPORTED_CHARACTER
    from .character import CHARACTER
    return CHARACTER
