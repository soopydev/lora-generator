"""Run the whole pipeline headless, auto-approving the first candidate everywhere. First real milestone."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

from .captions import normalize_trigger
from .export import export_dataset
from .models import Project, Stage
from .pipeline import Pipeline, PipelineError, Target, item_for
from .store import ProjectStore
from .vocab import PANEL_KEYS


def _accept(store: ProjectStore, name: str, target: Target, cid: str) -> None:
    def apply(p: Project):
        item = item_for(p, target)
        c = item.candidate(cid)
        if c.status != "done":
            raise PipelineError(f"{target[0]} {target[1]} failed: {c.error}")
        item.approved = cid
    store.update(name, apply)


def run_spike(store: ProjectStore, pipeline: Pipeline, input_path: Path, name: str, shots: int = 5,
              trigger: str | None = None, log: Callable[..., None] = print) -> Path:
    t0 = time.monotonic()
    step = lambda msg: log(f"[{time.monotonic() - t0:6.1f}s] {msg}")
    store.create(name, input_path.name, input_path.read_bytes())

    step("analyze")
    pipeline.analyze(name)

    def setup(p: Project):
        if trigger:
            p.bible.trigger = normalize_trigger(trigger)
        p.options.shot_count = shots
        p.stage = Stage.SHEET
    store.update(name, setup)
    p = store.load(name)
    step(f"bible: subject={p.bible.subject} trigger={p.bible.trigger}")
    step(f"  tags: {[f'{t.name} [{t.category}]' for t in p.bible.tags]}")
    step(f"  appearance: {p.bible.description} | outfit: {p.bible.outfit} | style: {p.bible.style}")

    for key in PANEL_KEYS:
        step(f"sheet panel {key}")
        (cid,) = pipeline.queue_candidates(name, ("panel", key), 1)
        pipeline.render_panel(name, key, cid)
        _accept(store, name, ("panel", key), cid)
    pipeline.finish_sheet(name)

    for shot in [s for s in store.load(name).shots if s.panel is None]:
        step(f"shot {shot.id}: {shot.framing}/{shot.angle}/{shot.pose}/{shot.expression}/{shot.background}")
        (cid,) = pipeline.queue_candidates(name, ("shot", shot.id), 1)
        pipeline.render_shot(name, shot.id, cid)
        _accept(store, name, ("shot", shot.id), cid)

    for shot in store.load(name).shots:
        step(f"caption {shot.id}")
        pipeline.caption_shot(name, shot.id)
        s = store.load(name).shot(shot.id)
        if s.caption_error:
            raise PipelineError(f"caption {shot.id}: {s.caption_error}")
        step(f"  tags: {s.tags_caption}")
        step(f"  nl:   {s.nl_caption}")

    out = export_dataset(store, name)
    step(f"done -> {out}")
    return out
