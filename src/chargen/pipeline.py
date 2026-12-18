"""Stage logic. Each method loads state, does ComfyUI work without holding the lock, then records results."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import os
import random
import subprocess
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import httpx
from PIL import Image, ImageOps

from . import civitai
from .basalt import Basalt, BasaltError
from .captions import clean_nl, normalize_trigger
from .civitai_api import Cancelled, CivitaiClient, CivitaiError, Unanswered
from .comfy import ComfyError, ComfyOffline, JobResult, parse_outputs
from .concept_prompts import uses_depth, uses_references
from .concept_vocab import view_index
from .dataset import MAX_ROUNDS, meter, pending, pick_references, plan_topup, read_axes, set_references
from .corrections import change, change_core, core_names, set_reading
from .depth import depth_workflow, letterbox
from .designer import Designer
from .errors import AdultsOnlyError, PipelineError
from .export import ExportError, dataset_items, export_dataset, flatten_on_white
from .kinds import kind_of
from .kinds.translated import next_checkpoint, original_prompt, probe_prompt, source_negative
from .knowledge import KnowledgeError, KnowledgeStore
from .lora_catalog import Catalog
from .lora_grid import GRID_SIZE, Epoch, epoch_label, find_epochs, grid_workflow, link_lora, read_run
from .models import (
    Answer, Candidate, ChosenLora, CivitaiUpload, Correction, FitAnswer, GridCell, ProbeCell, Project, Shot, Stage, Tag, TagChange, TrainRun,
)
from .llm_prompts import ANALYZE, ANALYZE_CONCEPT, CAPTION, CHARACTER_SCHEMA, PLAN, concept_schema
from .plan_check import drawing, fingerprint, questions
from .plan_fit import replan, set_fit
from .poses import skeleton_for
from .refs import POSE_GUIDE, Ref
from .scenes import Scene, SceneImage, SceneStore, box_problems, regions_json, scene_workflow, with_triggers
from .settings import basalt_settings, civitai_key
from .source_lora import LoraInfo, read_lora, readable_tags, source_workflow
from .store import ProjectStore
from . import backends
from . import training as training_proc
from .training import (
    TRAINING_DIR, TrainingCancelled, TrainingError, TrainSettings, convert_lora, lora_name, parse_progress, run_training,
)
from .tags import classify, normalize, split_tags
from .vision import doubts, parse_answer, question
from .workflow import (
    WorkflowError, check_ref_wiring, drop_refs_beyond, find_node, has_node, load_workflow, node_titles, patched, ref_slots,
    set_input, validate_against, with_control,
)

log = logging.getLogger("chargen.pipeline")

Target = tuple[str, str]  # ("panel", key) or ("shot", shot_id)
SAVE_PAUSE = 1.0  # seconds between tries to save the id of something just created on Civitai
ORIGINAL = "original"  # GridCell.epoch of the old LoRA's column (translated projects)


@dataclass(frozen=True)
class SceneUse:
    """One LoRA of one person in a scene: the chosen epoch's file and the strength the scene uses."""
    path: Path
    project: str
    chosen: ChosenLora
    strength: float


@dataclass
class ScenePlan:
    scene: Scene  # its captions start with the people's triggers
    people: list[list[SceneUse]]
    model: str
    key: str
    layout: dict
    warnings: list[str]  # box overlaps, LoRAs trained on another base: shown, never blocking


def _check_adults_only(p: Project, load=None, prompts: list[str] = ()) -> None:
    """Raise AdultsOnlyError when p (nsfw/explicit) holds minor-coded tags (rating.check; load gives the cast
    characters' projects), or these hand-written prompts (the Test grid's) do."""
    from .rating import ADULT_ONLY, generation_block, minor_words
    if message := generation_block(p, load):
        raise AdultsOnlyError(message)
    if p.rating in ADULT_ONLY:
        bad = [f"prompt {i}: {', '.join(found)}" for i, text in enumerate(prompts, start=1)
               if (found := minor_words(text))]
        if bad:
            raise AdultsOnlyError(f"{p.rating} projects are adults only: " + "; ".join(bad))


def shown_candidate(s: Shot) -> Candidate | None:
    """The image a correction of the shot is about: the approved one, else the newest."""
    if s.approved_path():
        return s.candidate(s.approved)
    return next((c for c in reversed(s.candidates) if c.status == "done"), None)


def concerns(change: TagChange, s: Shot, c: Candidate) -> bool:
    """Whether the change would do anything on this image: a missing tag is not there yet, a wrong one is."""
    tags = c.tags or (s.tagger_tags if c.id == s.approved else [])
    return (change.tag not in tags) if change.op == "add" else (change.tag in tags)


def answered_image(p: Project, a: Answer) -> Candidate | None:
    """The image an answer is about; None when the shot is gone or shows another picture by now."""
    s = _item_or_none(p, ("shot", a.shot))
    c = shown_candidate(s) if s else None
    return c if c is not None and (c.id, c.path) == (a.candidate, a.path) else None


def _add_rule(p: Project, rule: TagChange, core: bool) -> None:
    if rule.op == "add":
        raise PipelineError("a rule ignores or renames a tag: one that is in every image belongs to the core tags")
    if not core and rule.tag in core_names(p):  # the app would go on looking for a tag that no reading has any more
        raise PipelineError(f"“{rule.tag}” is one of the bible's tags: also change the bible's tags, or change only "
                            "single images")
    if rule not in p.rules:
        p.rules = [*p.rules, rule]


def _check_question(p: Project, text: str) -> None:
    """Raise AdultsOnlyError when an nsfw/explicit project would ask the vision model about a minor."""
    from .rating import ADULT_ONLY, minor_words
    if p.rating in ADULT_ONLY and (found := minor_words(text)):
        raise AdultsOnlyError(f"{p.rating} projects are adults only: {', '.join(found)} in the question or in a "
                              "knowledge entry it uses")


def _check_panel_target(p: Project, target: Target) -> None:
    """Mannequins off: the panels are the references (use_references), never rendered or replaced."""
    if target[0] == "panel" and uses_references(p):
        raise PipelineError("the references are the panels: there is nothing to render or replace")


_ONCE_MORE = " Only the word yes or the word no."  # the same question would get the same answer
ERRORS = (ComfyError, BasaltError, WorkflowError, PipelineError, httpx.HTTPError, OSError)

def _backend_of(model: str) -> "backends.Backend":
    if (b := backends.for_model(model)) is None:
        raise PipelineError(f"no training backend for {model}: choose an Anima or MOSS-Image base model")
    return b


def switch_model(p: Project, model: str) -> None:
    """model becomes the grid's base model; a negative that is the old backend's default becomes the new one's (a
    hand-written one is kept)."""
    old, new = backends.for_model(p.grid.model), _backend_of(model)
    if old is not None and old.key != new.key and p.grid.negative == old.negative:
        p.grid.negative = new.negative
    p.grid.model = model


REQUIRED_TITLES = {
    "describe": ["IN_IMAGE", "OUT_TAGS"],
    "sheet": ["IN_PROMPT", "IN_REF_1", "IN_REF_2", "IN_LATENT", "IN_SEED", "OUT_IMAGE"],
    "shot": ["IN_PROMPT", "IN_REF_1", "IN_REF_2", "IN_REF_3", "IN_REF_4", "IN_LATENT", "IN_SEED", "OUT_IMAGE"],
    "test": ["IN_MODEL", "IN_LORA", "IN_PROMPT", "IN_NEGATIVE", "IN_LATENT", "IN_SEED", "OUT_IMAGE"],
    "moss_test": ["IN_MODEL", "IN_LORA", "IN_PROMPT", "IN_NEGATIVE", "IN_LATENT", "IN_SEED", "OUT_IMAGE"],
    "sdxl_lora": ["IN_CHECKPOINT", "IN_LORA", "IN_PROMPT", "IN_NEGATIVE", "IN_LATENT", "IN_SEED", "OUT_IMAGE"],
}


@dataclass
class Workflows:
    describe: dict
    sheet: dict
    shot: dict
    test: dict  # Anima: one image with one LoRA (backends.ANIMA.template)
    moss_test: dict  # the same for MOSS-Image
    sdxl_lora: dict  # an old LoRA on its own checkpoint (translated projects)

    @classmethod
    def load(cls, directory: Path | str) -> "Workflows":
        d = Path(directory)
        missing = [k for k in REQUIRED_TITLES if not (d / f"{k}.json").exists()]
        if missing:
            raise WorkflowError(f"missing workflow templates in {d}: {', '.join(m + '.json' for m in missing)}")
        return cls(**{k: load_workflow(d / f"{k}.json") for k in REQUIRED_TITLES})


def check_workflows(wfs: Workflows, object_info: dict | None = None) -> list[str]:
    from .settings import moss_unets
    problems: list[str] = []
    for kind, titles in REQUIRED_TITLES.items():
        wf = getattr(wfs, kind)
        problems += [f"{kind}.json: missing node titled {t}" for t in titles if not has_node(wf, t)]
        counts = Counter(t for t in node_titles(wf).values() if t.startswith(("IN_", "OUT_")))
        problems += [f"{kind}.json: {n} nodes titled {t!r}" for t, n in counts.items() if n > 1]
        if kind in ("sheet", "shot"):
            try:
                ref_slots(wf)
            except WorkflowError as e:
                problems.append(f"{kind}.json: {e}")
            problems += [f"{kind}.json: {m}" for m in check_ref_wiring(wf)]
        if kind == "describe":
            if has_node(wf, "OUT_TEXT"):  # it would load a second model onto the card with every tagger pass
                problems.append("describe.json: still has the nodes of Qwen3-VL (IN_VLM_PROMPT, OUT_TEXT): take them out")
        if object_info is not None and kind != "sdxl_lora" and (kind != "moss_test" or moss_unets(object_info)):
            # without any MOSS model check_moss warns once instead of a problem per missing MOSS piece; the app puts
            # the project's own checkpoint and LoRA into sdxl_lora, and its nodes are ComfyUI's core ones
            problems += [f"{kind}.json: {m}" for m in validate_against(wf, object_info)]
    return problems


def _record(p: Project, c: Candidate, fields: dict) -> None:
    """Write a job's results into its candidate; a tagger reading with the project's corrections applied."""
    for k, v in fields.items():
        if k == "tags":
            set_reading(p, c, v)
        else:
            setattr(c, k, v)


def item_for(project: Project, target: Target):
    kind, key = target
    return project.panel(key) if kind == "panel" else project.shot(key)


def _item_or_none(project: Project, target: Target):
    try:
        return item_for(project, target)
    except KeyError:
        return None


def _out_rel(target: Target, cid: str) -> str:
    kind, key = target
    return f"sheet/{key}_{cid}.png" if kind == "panel" else f"shots/{key}_{cid}.png"


def _readable(path: Path) -> bool:
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return False


def compose_sheet(paths: list[Path], height: int = 1024, gap: int = 16) -> Image.Image:
    imgs = []
    for p in paths:
        with Image.open(p) as im:
            im = flatten_on_white(ImageOps.exif_transpose(im))  # a phone's reference stands as it is shown
            imgs.append(im.resize((round(im.width * height / im.height), height), Image.LANCZOS))
    canvas = Image.new("RGB", (sum(i.width for i in imgs) + gap * (len(imgs) + 1), height + 2 * gap), "white")
    x = gap
    for im in imgs:
        canvas.paste(im, (x, gap))
        x += im.width + gap
    return canvas


class Pipeline:
    def __init__(self, store: ProjectStore, comfy, workflows: Workflows, rng: random.Random | None = None,
                 training_dir: Path = TRAINING_DIR, llm: Basalt | None = None):
        self.training_dir = training_dir
        self.store = store
        self.comfy = comfy
        self.llm = llm or Basalt(store.root, basalt_settings(store.root))  # starts nothing before the first question
        self.wf = workflows
        self.rng = rng or random.Random()
        self.scenes = SceneStore(store.root)
        self.knowledge = KnowledgeStore(store.root)
        self.catalog = Catalog(self)
        self.designer = Designer(self)
        self._comfy_off_until = 0.0
        self._civitai_lock = threading.Lock()  # one prepare at a time, and none while an upload starts
        self._upload_stop = threading.Event()  # the running upload was cancelled (stop_upload)
        self.civitai_progress: dict[str, str] = {}  # project -> what its running upload is doing

    # ---------- helpers ----------
    def _upload(self, name: str, rel: str) -> str:
        return self.comfy.upload_image(self.store.path(name, rel), f"chargen_{name}_{rel.replace('/', '_')}")

    def _set(self, name: str, target: Target, cid: str, **fields) -> None:
        def apply(p: Project):
            item = _item_or_none(p, target)
            c = item.candidate(cid) if item is not None else None
            if c is None:  # the user deleted or rebuilt the shot meanwhile; the result has no owner any more
                log.info("dropping result for %s/%s: no longer in the project", target, cid)
                return
            _record(p, c, fields)
        self.store.update(name, apply)

    # ---------- the card: ComfyUI's models and the AI's (basalt.py) do not fit on it together ----------
    def _run_gpu(self, wf: dict, on_queued: Callable[[str], None] | None = None) -> JobResult:
        """Every ComfyUI job but the tagger's, which runs on the CPU and may run while the AI's model is loaded."""
        self.llm.unload()
        return self.comfy.run(wf, on_queued=on_queued)

    def _llm_turn(self) -> None:
        """Before every question: ComfyUI holds no models. Cheap while the AI has the card."""
        if time.monotonic() < self._comfy_off_until:
            return
        try:
            holds = self.comfy.holds_models()
        except ComfyOffline:  # it holds nothing. Windows takes 2 s to say so: not again for every question
            self._comfy_off_until = time.monotonic() + 10
            return
        if holds:
            self.llm.unload()  # loaded when the user's own ComfyUI work came between two questions
            self.comfy.release()

    def _tags(self, name: str, rel: str) -> str:
        return self._read_tags(self._upload(name, rel))

    def _read_tags(self, uploaded: str) -> str:
        wf = patched(self.wf.describe)
        set_input(wf, "IN_IMAGE", "image", uploaded)
        return self.comfy.run_on_cpu(wf).text("OUT_TAGS")

    def tagger_words(self) -> frozenset[str] | None:
        """Every tag the tagger can read, from the list next to its model in ComfyUI; None when it is not found."""
        if (known := getattr(self, "_tagger_words", None)) is None:
            try:
                model = next(n["inputs"].get("model", "") for n in self.wf.describe.values() if "Tagger" in n.get("class_type", ""))
                folders = self.comfy.folder_paths().get("custom_nodes", [])
                file = next((f for d in folders for f in Path(d).glob(f"*/models/{model}.csv")), None)
                if file is None:
                    return None
                with file.open(encoding="utf-8", newline="") as f:  # tag_id,name,category,count
                    known = self._tagger_words = frozenset(normalize(row["name"]) for row in csv.DictReader(f))
            except (ComfyError, OSError, ValueError, KeyError, StopIteration) as e:
                log.info("the tagger's word list cannot be read: %s", e)
                return None
        return known

    def _describe(self, p: Project, rel: str, prompt: str, system: str, schema: dict | None = None) -> tuple[str, str]:
        """(the tagger's tags, the AI's text) of one image."""
        _check_question(p, prompt)
        tags = self._tags(p.name, rel)
        self._llm_turn()
        return tags, self.llm.ask(prompt, self.store.path(p.name, rel), system=system, think=True, schema=schema)

    def _render(self, template: dict, prompt: str, refs: list[str], size: tuple[int, int], seed: int,
                on_queued: Callable[[str], None]) -> bytes:
        wf = patched(template)
        if len(refs) > ref_slots(wf):
            raise WorkflowError(f"workflow has {ref_slots(wf)} IN_REF slots, {len(refs)} needed")
        for i, ref in enumerate(refs, start=1):
            set_input(wf, f"IN_REF_{i}", "image", ref)
        drop_refs_beyond(wf, len(refs))
        set_input(wf, "IN_PROMPT", "prompt", prompt)
        set_input(wf, "IN_LATENT", "width", size[0])
        set_input(wf, "IN_LATENT", "height", size[1])
        seed_inputs = wf[find_node(wf, "IN_SEED")]["inputs"]  # KSampler: seed; RandomNoise (Turbo graph): noise_seed
        seed_inputs["noise_seed" if "noise_seed" in seed_inputs else "seed"] = seed
        files = self._run_gpu(wf, on_queued=on_queued).images.get("OUT_IMAGE")
        if not files:
            raise ComfyError("workflow produced no OUT_IMAGE")
        return self.comfy.download(files[0])

    def _run_candidate(self, name: str, target: Target, cid: str, produce: Callable[[Callable[[str], None]], bytes]) -> None:
        on_queued = lambda pid: self._set(name, target, cid, job_id=pid)
        rel = _out_rel(target, cid)
        try:
            self.adults_only(name)  # queued before the project changed: still refused
            data = produce(on_queued)
            self.store.path(name, rel).write_bytes(data)
        except Exception as e:  # whatever happens, the candidate must not stay "queued"
            if not isinstance(e, ERRORS):
                log.exception("unexpected error rendering %s/%s", target, cid)
            self._set(name, target, cid, status="failed", error=str(e) or type(e).__name__)
            return
        self._set(name, target, cid, status="done", path=rel, error=None, tags=self._tags_or_empty(name, rel))

    def _tags_or_empty(self, name: str, rel: str) -> list[str]:
        """Best effort: a failed tagger pass must never fail the render it describes."""
        try:
            return split_tags(self._tags(name, rel))
        except Exception:
            log.warning("tagger pass failed for %s/%s", name, rel, exc_info=True)
            return []

    # ---------- questions about an image (vision.py) ----------
    def ask_visible(self, p: Project, rel: str, look: str, tags: list[str]) -> bool | None:
        """The AI's answer to "is this clearly visible?", with the knowledge entries of the tags; None when it gave
        no usable one. An entry's images are not sent: with them it said yes to what only they showed (test at the end of
        docs/plans/2026-12-13-ai-corrections-design.md). AdultsOnlyError before anything is sent when an adults-only project would ask about a minor."""
        q = question(look, self.knowledge.for_tags(tags))
        _check_question(p, q)
        image = self.store.path(p.name, rel)
        for text in (q, q + _ONCE_MORE):
            self._llm_turn()
            if (answer := parse_answer(self.llm.ask(text, image, max_tokens=8))) is not None:
                return answer
        return None

    def _suits(self, p: Project, q: str) -> float | None:
        """How sure the AI is of yes to a question about the plan, 0 to 1; None: no usable answer."""
        _check_question(p, q)
        for text in (q, q + _ONCE_MORE):
            self._llm_turn()
            if (sure := self.llm.certainty(text, system=PLAN)) is not None:
                return sure
        return None

    def second_opinion(self, name: str, sids: list[str] | None) -> None:
        """Worker job behind a batch of renders: the AI looks at what the tagger flagged on these shots (None: on
        all, also where an earlier answer was unusable), once per image and tag. It only records answers; the review
        page shows them next to the flags."""
        refused = None
        p = self.store.load(name)
        for sid, cid in [(s.id, c.id) for s in p.shots if sids is None or s.id in sids for c in s.candidates]:
            p = self.store.load(name)  # the user may have rejected, corrected or deleted it since
            shot = _item_or_none(p, ("shot", sid))
            cand = shot.candidate(cid) if shot and not shot.rejected else None
            if cand is None or cand.status != "done" or not cand.path or not self.store.path(name, cand.path).is_file():
                continue
            for tag, look in doubts(p, shot, cand, again=sids is None):
                try:
                    seen = self.ask_visible(p, cand.path, look, [tag])
                except AdultsOnlyError as e:  # this question only (a knowledge entry); reported when the rest is done
                    refused = e
                    continue

                def record(p: Project):
                    s = _item_or_none(p, ("shot", sid))
                    if c := s.candidate(cid) if s else None:
                        c.opinions = {**c.opinions, tag: seen}
                self.store.update(name, record)
        if refused:
            raise refused

    def start_correction(self, name: str, change: TagChange, look: str, sid: str | None = None) -> str:
        """Record a correction to ask about, marked queued (the caller submits ask_correction): one image, or every
        approved image it could concern. Returns its id; PipelineError when there is nothing to ask."""
        _check_question(self.store.load(name), f"{change.tag}, {change.to}, {look}")

        def apply(p: Project) -> str:
            shots = [p.shot(sid)] if sid else dataset_items(p)
            pairs = [(s, c) for s in shots if (c := shown_candidate(s)) is not None]
            todo = [(s, c) for s, c in pairs if concerns(change, s, c)]
            if not todo:
                has = "already has" if change.op == "add" else "does not have"
                raise PipelineError(f"{sid} {has} the tag {change.tag}" if sid else
                                    f"every approved image has the tag {change.tag}" if change.op == "add" and pairs
                                    else f"no approved image has the tag {change.tag}")
            c = Correction(id=f"q{uuid.uuid4().hex[:8]}", change=change, look=" ".join(look.split()), queued=True,
                           items=[Answer(shot=s.id, candidate=c.id, path=c.path or "") for s, c in todo])
            p.corrections.append(c)
            return c.id
        return self.store.update(name, apply)

    def requeue_correction(self, name: str, cid: str) -> None:
        """Ask again about the images without a usable answer."""
        def apply(p: Project):
            c = p.correction(cid)
            if c.queued:
                raise PipelineError("the AI is already looking at these images")
            for a in c.items:
                a.done = a.done and a.seen is not None
            c.queued, c.error = True, None
        self.store.update(name, apply)

    def ask_correction(self, name: str, cid: str) -> None:
        """Worker job: one yes/no question per image of the correction; every answer is saved at once."""
        error = None
        try:
            p = self.store.load(name)
            c = next((x for x in p.corrections if x.id == cid), None)
            if c is None or not c.queued:
                return
            about = [x for x in (c.change.to, c.change.tag) if x]
            for a in c.items:
                if a.done:
                    continue
                p = self.store.load(name)
                if all(x.id != cid for x in p.corrections):  # dismissed meanwhile
                    return
                if (cand := answered_image(p, a)) is None:
                    continue
                # a missing file is no reason to leave out the other images: it counts as no usable answer
                seen = (self.ask_visible(p, cand.path, c.look or about[0], about)
                        if self.store.path(name, cand.path).is_file() else None)

                def record(p: Project, a=a, seen=seen):
                    for x in (i for o in p.corrections if o.id == cid for i in o.items):
                        if (x.shot, x.candidate) == (a.shot, a.candidate):
                            x.done, x.seen = True, seen
                self.store.update(name, record)
        except Exception as e:  # shown on the page with "ask again"; the correction and its answers stay
            if not isinstance(e, ERRORS):
                log.exception("unexpected error asking about %s/%s", name, cid)
            error = str(e) or type(e).__name__
        self._end_correction(name, cid, error)

    def _end_correction(self, name: str, cid: str, error: str | None) -> None:
        def apply(p: Project):
            for c in p.corrections:
                if c.id == cid:
                    c.queued, c.error = False, error
        self.store.update(name, apply)

    def apply_correction(self, name: str, cid: str, items: list[tuple[str, str]], rule: bool, core: bool) -> int:
        """Accept a correction: on these images (shot, candidate), or as a project rule for every image; core: the
        bible's core tags change too. Returns how many images it was written to (0 for a rule)."""
        def apply(p: Project) -> int:
            c = p.correction(cid)
            if c.queued:
                raise PipelineError("the AI is still looking at these images")
            targets = [x for a in c.items if (a.shot, a.candidate) in items and (x := answered_image(p, a))]
            if not rule and not targets:
                raise PipelineError("tick at least one image")

            def edit():
                if rule:
                    _add_rule(p, c.change, core)
                else:
                    for x in targets:
                        x.fixes = [*x.fixes, c.change]
                if core:
                    change_core(p, c.change)
            change(p, edit)
            p.corrections = [x for x in p.corrections if x.id != cid]
            return 0 if rule else len(targets)
        return self.store.update(name, apply)

    def fix_image(self, name: str, sid: str, fix: TagChange, cid: str | None = None) -> None:
        """Correct one image without asking: its approved (else newest) candidate, or the one given."""
        def apply(p: Project):
            s = p.shot(sid)
            c = s.candidate(cid) if cid else shown_candidate(s)
            if c is None:
                raise PipelineError(f"{sid} has no image to correct")
            if not (c.tags or c.read or (c.id == s.approved and s.tagger_tags)):
                raise PipelineError(f"the tagger has not read {sid} yet: caption it first")
            if not concerns(fix, s, c):
                raise PipelineError(f"{sid} {'already has' if fix.op == 'add' else 'does not have'} the tag {fix.tag}")
            change(p, lambda: setattr(c, "fixes", [*c.fixes, fix]))
        self.store.update(name, apply)

    def undo_fix(self, name: str, sid: str, fix: TagChange, cid: str | None = None) -> None:
        def apply(p: Project):
            s = p.shot(sid)
            if (c := s.candidate(cid) if cid else shown_candidate(s)) is not None:
                change(p, lambda: setattr(c, "fixes", [x for x in c.fixes if x != fix]))
        self.store.update(name, apply)

    def add_rule(self, name: str, rule: TagChange, core: bool = False) -> None:
        def apply(p: Project):
            def edit():
                _add_rule(p, rule, core)
                if core:
                    change_core(p, rule)
            change(p, edit)
        self.store.update(name, apply)

    def delete_rule(self, name: str, rule: TagChange, core: bool = False) -> None:
        """core: give a renamed core tag its old name back too."""
        def apply(p: Project):
            def edit():
                p.rules = [x for x in p.rules if x != rule]
                if core and rule.op == "rename":
                    change_core(p, TagChange(op="rename", tag=rule.to, to=rule.tag))
            change(p, edit)
        self.store.update(name, apply)

    def free_gpu(self) -> None:
        """Before a training: the AI's model leaves the card, or PipelineError; ComfyUI's do as far as it answers, and
        this returns once they have (/free only sets a flag; a MOSS training measures the free VRAM next)."""
        try:
            self.llm.unload(sure=True)
        except BasaltError as e:
            raise PipelineError(str(e)) from e
        try:
            self.comfy.free_for_training()
        except Exception:
            log.info("could not ask ComfyUI to free its VRAM", exc_info=True)

    def _renderable(self, job: dict) -> dict:
        """A no-LoRA job (a portrait) with a model ComfyUI has: the grid's when ComfyUI lists it (or lists nothing),
        else a model of its backend, else of any backend ComfyUI has (e.g. a new project, which defaults to MOSS, on
        an Anima-only ComfyUI). A default negative follows the model's backend."""
        by = self.render_models()
        if not any(by.values()) or any(job["model"] in ms for ms in by.values()):
            return job
        old = backends.for_model(job["model"])
        for b in [*([old] if old else []), *backends.BACKENDS.values()]:
            if listed := by.get(b.key):
                model = b.default_model if b.default_model in listed else listed[0]
                negative = b.negative if old is not None and job["negative"] == old.negative else job["negative"]
                return {**job, "model": model, "negative": negative}
        return job

    def _template(self, model: str) -> dict:
        """The one-image, one-LoRA template of the base model's backend (Anima's when it has none)."""
        return getattr(self.wf, (backends.for_model(model) or backends.ANIMA).template)

    def training_models(self, model: str = "") -> dict[str, Path | None]:
        """The files training on this base model needs (its backend's; Anima when it has none), from ComfyUI's model
        folders; None where missing, or for all of them when ComfyUI is down."""
        try:
            folders = self.comfy.folder_paths()
        except Exception:
            log.info("could not ask ComfyUI for its model folders", exc_info=True)
            folders = {}
        return (backends.for_model(model) or backends.ANIMA).training_models(folders, model)

    def _ref_path(self, name: str, project: Project, ref: Ref, shot: Shot | None = None) -> str:
        """Project-relative image for a reference; pose guides are rendered on first use."""
        if ref.source is not None:
            return project.inputs()[ref.source]
        if ref.role == POSE_GUIDE:
            if shot is None:
                raise PipelineError("a pose guide reference needs its shot")
            rel = f"shots/pose_{shot.pose}_{shot.angle}_{shot.framing}.png"
            path = self.store.path(name, rel)
            if not path.exists():
                skeleton_for(shot.pose, shot.angle, shot.framing).save(path)
            return rel
        if ref.panel is None:
            raise PipelineError(f"reference {ref.role!r} has no image: neither an upload nor a sheet panel")
        return self._approved_panel(project, ref.panel)

    def _ref_upload(self, name: str, project: Project, ref: Ref, shot: Shot | None = None) -> str:
        """Upload a reference's image; returns ComfyUI's name for it."""
        if ref.project is not None:  # a cast character's sheet panel, from its own project
            try:
                other = self.store.load(ref.project)
            except (OSError, ValueError) as e:
                raise PipelineError(f"cast character {ref.project!r} cannot be loaded: {e}") from e
            if other.kind != "character":
                raise PipelineError(f"cast character {ref.project!r} is not a character project")
            try:
                return self._upload(ref.project, self._approved_panel(other, ref.panel))
            except (PipelineError, KeyError) as e:
                raise PipelineError(f"cast character {ref.project!r}: {e}") from e
        if ref.portrait is not None:
            if shot is None:
                raise PipelineError("a portrait reference needs its shot")
            return self._upload(name, self._portrait(name, project, shot, ref.portrait))
        return self._upload(name, self._ref_path(name, project, ref, shot))

    def _portrait(self, name: str, project: Project, shot: Shot, index: int) -> str:
        """The portrait of person `index` of the shot (the project's grid model), rendered on first use
        (portraits.py)."""
        from .portraits import portrait_job, portrait_rel
        from .regularize import reg_workflow  # test.json without its LoRA
        rel = portrait_rel(project, shot, index)
        path = self.store.path(name, rel)
        if not path.exists():
            try:
                job = self._renderable(portrait_job(project, shot, index))
                files = self._run_gpu(reg_workflow(self._template(job["model"]), job)).images.get(
                    "OUT_IMAGE")
                if not files:
                    raise ComfyError("workflow produced no OUT_IMAGE")
                tmp = path.with_suffix(".tmp")  # a portrait cut short must never count as rendered
                tmp.write_bytes(self.comfy.download(files[0]))
                os.replace(tmp, path)
            except ERRORS as e:
                raise PipelineError(f"portrait of person {index + 1}: {e}") from e
        return rel

    def render_portraits(self, name: str, shot_ids: list[str]) -> None:
        """Render the missing portraits of these shots in one go, before their edits: one Anima load instead of a
        model swap per shot. Best effort: a failure here is retried, and reported, by the shot that needs it."""
        p = self.store.load(name)
        try:
            _check_adults_only(p, self.cast_loader(p))
        except AdultsOnlyError:  # the shots that need them are refused too, and say why
            return
        for sid in dict.fromkeys(shot_ids):
            if self.comfy.stopped():  # stopped from the queue page: the shots render (or fail) their own
                return
            shot = _item_or_none(p, ("shot", sid))
            for ref in (kind_of(p).shot_refs(p, shot) if shot is not None else []):
                if ref.portrait is not None:
                    try:
                        self._portrait(name, p, shot, ref.portrait)
                    except PipelineError:
                        log.info("portrait for %s/%s failed; its shot will retry", name, sid, exc_info=True)

    def _approved_panel(self, project: Project, key: str) -> str:
        path = project.panel(key).approved_path()
        if not path:
            raise PipelineError(f"the {key} panel must be approved first")
        return path

    def cast_loader(self, p: Project):
        """The adults-only guard's view of p's cast characters: their projects, loaded now. Call it before a
        store.update of p: loading takes the character's lock, and two project locks are never held at once."""
        found = {}
        for slot in (p.bible.cast_slots() if p.kind == "concept" else []):
            if slot.character and slot.character not in found:
                try:
                    found[slot.character] = self.store.load(slot.character)
                except (OSError, ValueError):  # gone or unreadable: the guard falls back to the cast snapshot
                    found[slot.character] = None
        return found.get

    def adults_only(self, name: str, prompts: list[str] = ()) -> None:
        """Raise AdultsOnlyError when project name may not generate now (outside any lock)."""
        p = self.store.load(name)
        _check_adults_only(p, self.cast_loader(p), prompts)

    # ---------- candidates ----------
    def _new_candidates(self, item, n: int) -> list[str]:
        ids = []
        for _ in range(n):
            c = Candidate(id=f"c{uuid.uuid4().hex[:8]}", seed=self.rng.randrange(2**32))
            item.candidates.append(c)
            ids.append(c.id)
        return ids

    def queue_candidates(self, name: str, target: Target, n: int) -> list[str]:
        load = self.cast_loader(self.store.load(name))

        def apply(p: Project):
            _check_adults_only(p, load)
            _check_panel_target(p, target)
            return self._new_candidates(item_for(p, target), n)
        return self.store.update(name, apply)

    def queue_new_shots(self, name: str) -> list[tuple[str, str]]:
        """In one locked update: every planned shot without candidates gets its candidates, stage -> REVIEW.
        Two concurrent "Generate" clicks therefore queue each shot once. Returns (shot_id, cid) pairs."""
        load = self.cast_loader(self.store.load(name))

        def apply(p: Project):
            _check_adults_only(p, load)
            pairs = [(s.id, cid) for s in p.shots if s.panel is None and not s.candidates
                     for cid in self._new_candidates(s, p.options.candidates_per_shot)]
            p.stage = Stage.REVIEW
            return pairs
        return self.store.update(name, apply)

    def top_up(self, name: str, force: bool = False) -> list[tuple[str, str]]:
        """The Dataset page's Top up (design 2026-12-09), in one locked update: plan the dataset's gap
        (dataset.gap) as fill-in shots, and give them, and any planned shot never generated, their candidates.
        Returns the (shot id, cid) pairs to render. force: top up although MAX_ROUNDS top-ups in a row did not fill
        the dataset (the count starts again)."""
        p = self.store.load(name)
        load, problem = self.cast_loader(p), self.source_problem(p)

        def apply(p: Project):
            _check_adults_only(p, load)
            if problem:
                raise PipelineError(f"{problem}: put it back, or choose other checkpoints on the probe page")
            k = kind_of(p)
            if p.stage in (Stage.NEW, Stage.BIBLE):
                raise PipelineError("finish the bible first")
            if p.stage == Stage.SHEET:  # its composite and sheet items are made by the sheet page's Done
                raise PipelineError("finish the probe first (choose a strength and checkpoints)" if p.source == "lora"
                                    else "finish the sheet first (Done on the sheet page)")
            if missing := [x for x in k.panel_keys(p) if not p.panel(x).approved_path()]:
                raise PipelineError("approve the sheet first: " + ", ".join(missing))
            if p.source == "import" and not p.input_images:
                raise PipelineError("choose at least one reference image first")
            if p.topup_rounds >= MAX_ROUNDS and not force:
                raise PipelineError(f"{MAX_ROUNDS} top-ups in a row did not fill the dataset: look at the review "
                                    "page first (are the edits failing?), then top up anyway")
            unrendered = [s for s in pending(p) if not s.candidates]  # planned and never generated
            shots = unrendered + plan_topup(p, k, self.rng)
            if not shots:
                raise PipelineError("nothing to top up: the dataset is full, or its planned shots wait for review")
            if p.source == "lora":  # one load per checkpoint instead of one every few images
                shots.sort(key=lambda s: s.checkpoint)
            p.topup_rounds = 1 if force else p.topup_rounds + 1
            if p.stage == Stage.SHOTLIST:
                p.stage = Stage.REVIEW
            return [(s.id, cid) for s in shots for cid in self._new_candidates(s, p.options.candidates_per_shot)]
        return self.store.update(name, apply)

    def queue_dataset_job(self, name: str) -> None:
        """The Dataset page's Train: mark a finish_dataset job queued (the caller submits it), atomically, so a
        double click or a "train when full" already queued never trains twice."""
        def apply(p: Project):
            if p.stage in (Stage.NEW, Stage.BIBLE):
                raise PipelineError("finish the bible first: the captions need its trigger word")
            if p.dataset_queued:
                raise PipelineError("a dataset training is already queued")
            if p.training.active():
                raise PipelineError("a training is already queued or running")
            p.dataset_queued = True
            p.dataset_error = None
        self.store.update(name, apply)

    def dataset_filled(self, name: str) -> bool:
        """After the dataset changed: True exactly once when the meter is full and "train when full" is on; the
        caller queues finish_dataset (marked queued here). A meter that is not full re-arms it; a full one ends the
        run of top-ups. A fill during a training is queued behind it (one worker). Never before the bible is done:
        the captions need its trigger word."""
        def apply(p: Project):
            if not meter(p).full:
                p.full_fired = False
                return False
            p.topup_rounds = 0
            if p.full_fired or not p.options.target.train_when_full or p.stage in (Stage.NEW, Stage.BIBLE):
                return False
            p.full_fired = True
            if p.dataset_queued:  # a Train already queued covers this fill
                return False
            p.dataset_queued = True
            p.dataset_error = None
            return True
        return self.store.update(name, apply)

    def train_when_full(self, name: str) -> None:
        """Worker job after the tagger read new images: their reading may be what fills the coverage rules."""
        if self.dataset_filled(name):
            self.finish_dataset(name)

    def finish_dataset(self, name: str) -> None:
        """Worker job (the Dataset page's Train, or "train when full"): caption what has no caption, export, then
        train in this same job: with the last training's settings when it used the Test page's base model, else
        that model's defaults. A refusal, a failure or a Stop is shown on the Dataset page (Project.dataset_error),
        not as a worker error."""
        class Stopped(Exception):
            pass

        def check_stop():
            if self.comfy.stopped():  # the queue page's Stop: nothing after it may start a training
                raise Stopped
        run_id = None
        try:
            p = self.store.load(name)
            if p.stage in (Stage.NEW, Stage.BIBLE):
                raise PipelineError("finish the bible first: the captions need its trigger word")
            if p.training.active():  # export replaces dataset/, which a training reads
                raise PipelineError("a training is already queued or running")
            sids = self.queue_captions(name)
            for i, sid in enumerate(sids):
                if self.comfy.stopped():
                    for rest in sids[i:]:
                        self._unqueue_caption(name, rest)
                    raise Stopped
                self.caption_shot(name, sid)
            check_stop()
            p = self.store.load(name)
            if failed := [s.id for s in dataset_items(p) if s.caption_error]:
                raise PipelineError("captioning failed for " + ", ".join(failed) + ": see the captions page")
            export_dataset(self.store, name)
            self.store.update(name, lambda p: setattr(p, "stage", Stage.DONE))
            check_stop()
            t, model = p.training, p.grid.model or p.training.model
            if t.status == "idle" or t.model != model:  # a first training on this model: its defaults
                d = _backend_of(model).defaults
                epochs, dim, lr, reg = d.epochs, d.dim, d.lr, p.options.reg_images
            else:
                epochs, dim, lr, reg = t.epochs, t.dim, t.lr, t.reg
            run_id = self.queue_training(name, epochs, dim, lr, reg, model)
            check_stop()
        except Exception as e:
            if isinstance(e, Stopped):
                message = "stopped"
            else:
                if not isinstance(e, (ExportError, *ERRORS)):
                    log.exception("unexpected error preparing the training of %s", name)
                message = str(e) or type(e).__name__

            def record(p: Project):
                p.dataset_error = message
                if run_id and p.training.id == run_id and p.training.status == "queued":
                    p.training.status, p.training.error = "cancelled", None
            self.store.update(name, record)
            return
        finally:
            self.store.update(name, lambda p: setattr(p, "dataset_queued", False))
        self.store.update(name, lambda p: setattr(p, "dataset_error", None))
        self.train(name, run_id)

    def queue_captions(self, name: str, shot_id: str | None = None, only_missing: bool = True) -> list[str]:
        """Atomically flag dataset items for captioning and return their ids; items already queued are skipped.
        With only_missing, items that already have both captions (possibly hand-edited) are left alone."""
        def apply(p: Project):
            ids = []
            for s in dataset_items(p):
                if (shot_id is not None and s.id != shot_id) or s.caption_queued:
                    continue
                if only_missing and s.tags_caption and s.nl_caption and not s.caption_error:
                    continue
                s.caption_queued = True
                ids.append(s.id)
            return ids
        return self.store.update(name, apply)

    def approve(self, name: str, target: Target, cid: str) -> None:
        def apply(p: Project):
            item = item_for(p, target)
            c = item.candidate(cid)
            if c is None or c.status != "done":
                raise PipelineError(f"candidate {cid} is not ready")
            if target[0] == "shot":
                item.rejected = False
                if item.approved != cid:  # the caption described the previous image
                    item.tags_caption = item.nl_caption = ""
                    item.tagger_tags = item.tagger_read = []
                    item.caption_error = None
            item.approved = cid
        self.store.update(name, apply)

    def check_references(self, p: Project) -> None:
        """PipelineError when a reference that is its own view panel (use_references) cannot be read as an image:
        the upload never checked the contents."""
        for panel in p.panels:
            i = view_index(panel.key)
            if i is not None and i < len(p.inputs()) and not _readable(self.store.path(p.name, p.inputs()[i])):
                raise PipelineError(f"reference {i + 1} cannot be read as an image: make a new project with "
                                    "another file")

    def use_references(self, name: str) -> None:
        """Mannequins off: each view panel's image is its own reference, approved as it is; nothing is rendered."""
        def apply(p: Project):
            if not uses_references(p):
                raise PipelineError("this project draws a mannequin sheet")
            self.check_references(p)
            for panel in p.panels:
                i = view_index(panel.key)
                if i is None or i >= len(p.inputs()):
                    continue
                cid = f"ref{i + 1}"
                if panel.candidate(cid) is None:
                    panel.candidates.append(Candidate(id=cid, seed=0, status="done", path=p.inputs()[i]))
                panel.approved = cid
        self.store.update(name, apply)

    def depth_map(self, name: str, index: int, size: tuple[int, int]) -> str:
        """The depth map of reference `index`, letterboxed to `size`: project-relative. The raw map is made once
        (input/depth_<i>.png, never one of the references)."""
        p = self.store.load(name)
        raw = self.store.path(name, f"input/depth_{index + 1}.png")
        if not raw.exists():
            res = self._run_gpu(depth_workflow(self._upload(name, p.inputs()[index])))
            files = res.images.get("OUT_DEPTH")
            if not files:
                raise ComfyError("the depth workflow produced no OUT_DEPTH")
            tmp = raw.with_suffix(".tmp")
            tmp.write_bytes(self.comfy.download(files[0]))
            os.replace(tmp, raw)  # a crash mid-write leaves no half map to be cached
        # control2: edge-continued bars; maps cached as control_view* (black bars) are not reused
        rel = f"sheet/control2_view{index + 1}_{size[0]}x{size[1]}.png"
        out = self.store.path(name, rel)
        if not out.exists():
            tmp = out.with_suffix(".tmp")
            letterbox(raw, size).save(tmp, "PNG")
            os.replace(tmp, out)
        return rel

    def add_upload(self, name: str, target: Target, data: bytes) -> str:
        p = self.store.load(name)
        _check_panel_target(p, target)
        item_for(p, target)  # unknown target: KeyError before anything is written
        cid = f"u{uuid.uuid4().hex[:8]}"
        rel = _out_rel(target, cid)
        try:
            with Image.open(io.BytesIO(data)) as im:
                im = ImageOps.exif_transpose(im)
                has_alpha = "A" in im.getbands() or "transparency" in im.info
                im.convert("RGBA" if has_alpha else "RGB").save(self.store.path(name, rel), "PNG")
        except (OSError, ValueError, Image.DecompressionBombError) as e:
            raise PipelineError(f"not a usable image: {e}") from e

        def apply(p: Project):
            item_for(p, target).candidates.append(Candidate(id=cid, seed=0, status="done", path=rel))
        self.store.update(name, apply)
        return cid

    # ---------- imported datasets (design 2026-12-09) ----------
    def tag_imports(self, name: str) -> None:
        """Worker job after an import: the tagger reads every imported image without a reading; the axes are read
        back from the tags; with no references chosen yet, the clearest images become them. Best effort: an image
        the tagger cannot read keeps UNKNOWN axes (the Dataset page offers to read again)."""
        p = self.store.load(name)
        todo = [(s.id, s.approved_path()) for s in p.shots
                if s.imported and s.approved_path() and not s.candidate(s.approved).tags]
        found: dict[str, tuple[str, list[str]]] = {}
        stopped = False
        for sid, rel in todo:
            if stopped := self.comfy.stopped():  # stopped from the queue page: keep what was read
                break
            if tags := self._tags_or_empty(name, rel):
                found[sid] = (rel, tags)

        def apply(p: Project):
            for s in p.shots:
                c = s.candidate(s.approved) if s.imported and s.approved else None
                # only the image that was read: not one removed and replaced meanwhile, nor one read since
                if c is not None and s.id in found and c.path == found[s.id][0] and not c.tags:
                    set_reading(p, c, found[s.id][1])
                    for axis, value in read_axes(c.tags).items():
                        setattr(s, axis, value)
            if not p.input_images and not stopped and (ids := pick_references(p)):
                set_references(p, ids)
        self.store.update(name, apply)

    # ---------- translated LoRAs (design 2026-12-13) ----------
    def _names(self, node: str, key: str) -> list[str]:
        """A loader node's file list, as ComfyUI has it now."""
        spec = self.comfy.node_info(node).get(node, {}).get("input", {}).get("required", {})
        names = (spec.get(key) or [[]])[0]
        return [n for n in names if isinstance(n, str)] if isinstance(names, list) else []

    def source_checkpoints(self) -> list[str]:
        return self._names("CheckpointLoaderSimple", "ckpt_name")

    def lora_infos(self) -> dict[str, LoraInfo]:
        """What every LoRA file ComfyUI has says about itself. Each file's metadata is read once (360 files took 1.3 s);
        a file replaced under its old name is read again after a restart."""
        names = self._names("LoraLoader", "lora_name")
        known: dict[str, LoraInfo] = self.__dict__.setdefault("_loras", {})
        if todo := [n for n in names if n not in known]:
            def read(n: str) -> LoraInfo | None:
                try:
                    return read_lora(n, self.comfy.lora_metadata(n))
                except ComfyError as e:  # not listed, and asked for again next time
                    log.warning("no metadata for LoRA %s: %s", n, e)
                    return None
            with ThreadPoolExecutor(max_workers=8) as pool:
                known.update((n, info) for n, info in zip(todo, pool.map(read, todo)) if info is not None)
        return {n: known[n] for n in names if n in known}

    def lora_library(self) -> list[LoraInfo]:
        """The LoRAs that can be translated, those of an unknown architecture last."""
        return sorted((x for x in self.lora_infos().values() if x.arch != "other"), key=lambda x: x.arch == "")

    def create_translation(self, name: str, kind: str, file: str, rating: str = "safe") -> Project:
        info = next((x for x in self.lora_library() if x.file == file), None)
        if info is None:
            raise PipelineError(f"{file or 'no LoRA'}: choose an SDXL / Illustrious LoRA that ComfyUI has")
        return self.store.create_translation(name, kind, info, rating)

    def source_problem(self, p: Project) -> str | None:
        """Why a translated project cannot render now: ComfyUI no longer has its LoRA or a chosen checkpoint. None
        when it can, for other projects, and while ComfyUI does not answer (jobs wait for it)."""
        if (lora := p.source_lora) is None:
            return None
        try:
            loras, checkpoints = self._names("LoraLoader", "lora_name"), self.source_checkpoints()
        except ComfyError:
            return None
        gone = [x for x in [lora.file] if x not in loras] + [x for x in lora.checkpoints if x not in checkpoints]
        return f"ComfyUI does not have {', '.join(gone)}" if gone else None

    def _source_image(self, p: Project, checkpoint: str, strength: float, prompt: str, negative: str,
                      size: tuple[int, int], seed: int, on_queued: Callable[[str], None]) -> bytes:
        """One image from the project's old LoRA."""
        wf = source_workflow(self.wf.sdxl_lora, p.source_lora.file, checkpoint, strength, prompt, negative, size, seed)
        files = self._run_gpu(wf, on_queued=on_queued).images.get("OUT_IMAGE")
        if not files:
            raise ComfyError("workflow produced no OUT_IMAGE")
        return self.comfy.download(files[0])

    def _source_shot(self, p: Project, shot: Shot, seed: int, on_queued: Callable[[str], None]) -> bytes:
        lora, k = p.source_lora, kind_of(p)
        if not lora.checkpoints:
            raise PipelineError("choose the checkpoints on the probe page first")
        checkpoint = shot.checkpoint
        if checkpoint not in lora.checkpoints:  # chosen again since the shot was planned
            checkpoint = next_checkpoint(p, shot, self.rng)
            sid = shot.id

            def record(p: Project):
                if (s := _item_or_none(p, ("shot", sid))) is not None:
                    s.checkpoint = checkpoint
            self.store.update(p.name, record)
        prompt = k.shot_prompt(p, shot, [])
        _check_adults_only(p, self.cast_loader(p), [prompt])  # as it is sent: phrases the tag checks do not see
        return self._source_image(p, checkpoint, lora.strength, prompt, source_negative(p.rating),
                                  k.shot_size(p, shot), seed, on_queued)

    def queue_probe(self, name: str, checkpoints: list[str], strengths: list[float], prompt: str, seed: int) -> list[str]:
        """Plan the probe: each checkpoint without the LoRA and at each strength, same prompt and seed. Images that
        already show these settings stay, if the tagger has read them; all others are dropped. Returns the new cells' ids, by checkpoint."""
        prompt = " ".join(prompt.split())
        have = self.source_checkpoints()
        if not checkpoints or not strengths or not prompt:
            raise PipelineError("the probe needs a prompt, a checkpoint and a strength")
        if missing := [c for c in checkpoints if c not in have]:
            raise PipelineError("ComfyUI does not have " + ", ".join(missing))
        if any(not 0 < s <= 2 for s in strengths):
            raise PipelineError("strengths are numbers above 0, up to 2")
        p = self.store.load(name)
        load = self.cast_loader(p)
        if p.source_lora is not None and p.source_lora.file not in self._names("LoraLoader", "lora_name"):
            raise PipelineError(f"ComfyUI does not have {p.source_lora.file}")

        def apply(p: Project):
            if p.source_lora is None:
                raise PipelineError("this project was not made from a LoRA")
            _check_adults_only(p, load, [prompt])
            negative, old = source_negative(p.rating), p.source_lora.probe
            cells, new = [], []
            for c in dict.fromkeys(checkpoints):
                for s in [0, *sorted(set(strengths))]:
                    want = (c, s, prompt, negative, seed)
                    cell = next((x for x in old if (x.status == "queued" or (x.status == "done" and x.tags))
                                 and (x.checkpoint, x.strength, x.text, x.negative, x.seed) == want), None)
                    if cell is None:
                        cell = ProbeCell(id=f"b{uuid.uuid4().hex[:8]}", seed=seed, checkpoint=c, strength=s, text=prompt,
                                         negative=negative)
                        new.append(cell.id)
                    cells.append(cell)
            p.source_lora.probe, p.source_lora.probe_default = cells, probe_prompt(p)
            kept = {x.id for x in cells}
            return new, [x.path for x in old if x.path and x.id not in kept]
        ids, dropped = self.store.update(name, apply)
        self._delete_images(name, dropped)
        return ids

    def _set_probe(self, name: str, cid: str, **fields) -> bool:
        """Update a probe image; False when it is gone (probed again with other settings meanwhile)."""
        def apply(p: Project):
            c = p.source_lora.cell(cid) if p.source_lora else None
            if c is None:
                return False
            _record(p, c, fields)
            return True
        return self.store.update(name, apply)

    def render_probe_cell(self, name: str, cid: str) -> None:
        rel = f"probe/{cid}.png"
        try:
            p = self.store.load(name)
            c = p.source_lora.cell(cid) if p.source_lora else None
            if c is None or c.status != "queued":
                return
            _check_adults_only(p, self.cast_loader(p), [c.text])  # queued before a change: still refused
            people = p.bible.people if p.kind == "concept" else 1
            data = self._source_image(p, c.checkpoint, c.strength, c.text, c.negative,
                                      (832, 1216) if people == 1 else (1216, 832), c.seed,
                                      lambda pid: self._set_probe(name, cid, job_id=pid))
            out = self.store.path(name, rel)
            out.parent.mkdir(exist_ok=True)
            out.write_bytes(data)
            if not self._set_probe(name, cid, status="done", path=rel, error=None, tags=self._tags_or_empty(name, rel)):
                self._delete_images(name, [rel])
        except Exception as e:  # whatever happens, the image must not stay "queued"
            if not isinstance(e, ERRORS):
                log.exception("unexpected error rendering probe image %s/%s", name, cid)
            try:
                self._set_probe(name, cid, status="failed", error=str(e) or type(e).__name__)
            except Exception:
                log.exception("could not record the failure of probe image %s/%s", name, cid)

    def finish_probe(self, name: str, strength: float, checkpoints: list[str], tags: list[str]) -> None:
        """The probe page's choice: what the shots are rendered with. tags: those the LoRA added that join the core
        tags. Opens the Dataset page the first time; later it only changes the images rendered from then on."""
        def apply(p: Project):
            if p.source_lora is None:
                raise PipelineError("this project was not made from a LoRA")
            if p.stage in (Stage.NEW, Stage.BIBLE):
                raise PipelineError("finish the bible first")
            lora, b = p.source_lora, p.bible
            shown = {c.checkpoint for c in lora.probe if c.status == "done" and c.strength == strength}
            if strength <= 0 or not checkpoints:
                raise PipelineError("choose a strength and at least one checkpoint")
            if unseen := [c for c in checkpoints if c not in shown]:
                raise PipelineError(f"the probe has no image at strength {strength:g} for {', '.join(unseen)}: leave "
                                    "it out, choose another strength, or render the probe again")
            lora.strength, lora.checkpoints = strength, list(dict.fromkeys(checkpoints))
            new = split_tags(", ".join(tags))
            if p.kind == "concept":
                b.tags = list(dict.fromkeys([*b.tags, *new]))
            else:
                have = {t.name for t in b.tags}
                b.tags = [*b.tags, *(Tag(name=t, category=classify(t)) for t in new if t not in have)]
            lora.readable = readable_tags(p, strength, lora.checkpoints)
            if p.stage == Stage.SHEET:
                p.stage = Stage.REVIEW
        self.store.update(name, apply)

    def originals_todo(self, p: Project) -> tuple[list[GridCell], list[GridCell]]:
        """(current, missing) images of the Test grid's "original" column: the old LoRA on its first checkpoint with
        each prompt in its own words. Nothing for other projects."""
        lora, g = p.source_lora, p.grid
        if lora is None or not lora.checkpoints:
            return [], []
        keep, new = [], []
        for i, text in enumerate(g.prompts):
            want = dict(prompt=i, seed=g.row_seed(i), text=original_prompt(p, text), negative=source_negative(p.rating),
                        model=lora.checkpoints[0], strength=lora.strength)
            c = next((c for c in g.originals if c.status != "failed"
                      and all(getattr(c, k) == v for k, v in want.items())), None)
            if c is not None:
                keep.append(c)
            else:
                new.append(GridCell(id=f"o{uuid.uuid4().hex[:8]}", epoch=ORIGINAL, run_id="", **want))
        return keep, new

    # ---------- stages ----------
    def analyze(self, name: str) -> None:
        p = self.store.load(name)
        if p.source == "import" and not p.input_images:  # the tag job was cancelled, or stopped: pick them now
            def pick(p: Project):
                if not p.input_images and (ids := pick_references(p)):
                    set_references(p, ids)
            self.store.update(name, pick)
            p = self.store.load(name)
        k = kind_of(p)
        results = []
        try:
            if not all(p.inputs()):
                raise PipelineError("no reference image: import at least one readable image")
            system, schema = ((ANALYZE, CHARACTER_SCHEMA) if p.kind == "character" else
                              (ANALYZE_CONCEPT[p.bible.concept_type], concept_schema(p.bible.concept_type)))
            for rel in k.analyze_inputs(p):
                results.append(self._describe(p, rel, k.analyze_prompt(p), system, schema))
            bible = k.build_bible(p, results)
        except Exception as e:  # shown on the bible page with a retry button
            if not isinstance(e, ERRORS):
                log.exception("unexpected error analyzing %s", name)
            message = str(e) or type(e).__name__
            if p.kind == "concept" and all(p.inputs()) and len(results) < len(p.inputs()):  # the one that failed
                message = f"reference {len(results) + 1} ({p.inputs()[len(results)]}): {message}"
            self.store.update(name, lambda p: setattr(p, "analyze_error", message))
            return

        def apply(p: Project):
            if p.stage is not Stage.NEW:  # a duplicate job queued earlier: the user is already editing the bible
                return
            bible.trigger = p.bible.trigger or k.default_trigger(p)
            p.analyze_error = None
            p.bible = bible
            k.after_analyze(p)
            p.stage = Stage.BIBLE
        self.store.update(name, apply)

    def render_panel(self, name: str, key: str, cid: str) -> None:
        p = self.store.load(name)
        panel = p.panel(key)
        cand = panel.candidate(cid)
        if cand is None:
            return
        seed = cand.seed
        k = kind_of(p)
        refs = k.panel_refs(p, key)

        def produce(on_queued):
            uploads = [self._ref_upload(name, p, r) for r in refs]
            prompt = k.panel_prompt(p, panel, refs)
            size = k.panel_size(p, key)
            template = self.wf.sheet
            if uses_depth(p, key):  # the reference's camera is the panel's: its depth map fits
                control = self._upload(name, self.depth_map(name, view_index(key), size))
                template = with_control(template, control, p.bible.depth_strength)
            return self._render(template, prompt, uploads, size, seed, on_queued)

        self._run_candidate(name, ("panel", key), cid, produce)

    def finish_sheet(self, name: str) -> None:
        p = self.store.load(name)
        if p.source == "lora":
            raise PipelineError("a translated LoRA has no sheet: choose a strength and checkpoints on the probe page")
        keys = kind_of(p).panel_keys(p)
        missing = [k for k in keys if not p.panel(k).approved_path()]
        if missing:
            raise PipelineError("approve all panels first: " + ", ".join(missing))
        sheet = compose_sheet([self.store.path(name, p.panel(k).approved_path()) for k in keys])
        sheet.save(self.store.path(name, "sheet/composite.png"))
        if p.plans_by_topup:  # an imported dataset plans by top-ups (design 2026-12-09): no shot list
            self.refresh_sheet_shots(name)

            def to_review(p: Project):
                if p.stage in (Stage.SHEET, Stage.SHOTLIST):
                    p.stage = Stage.REVIEW
            self.store.update(name, to_review)
        elif any(s.panel is None for s in p.shots):
            self.refresh_sheet_shots(name)  # finishing the sheet again must not throw away review work
        else:
            self.build_shot_list(name)

    def build_shot_list(self, name: str) -> None:
        """A fresh plan: replaces every shot (the UI's re-roll)."""
        def apply(p: Project):
            k = kind_of(p)
            imported = [s for s in p.shots if s.imported]  # an imported dataset's images are never re-planned
            p.shots = imported + k.generate_shots(p) + k.sheet_shots(p)
            p.stage = Stage.SHOTLIST
        self.store.update(name, apply)

    def reroll_shot_list(self, name: str) -> None:
        """A new random plan with the next seed, in one locked update. Refused once images were generated,
        since it would discard all review work (and a Generate from another tab cannot slip in between)."""
        def apply(p: Project):
            if p.plans_by_topup:
                what = "a translated LoRA" if p.source == "lora" else "an imported dataset"
                raise PipelineError(f"{what} has no shot list: the Dataset page tops it up")
            if any(s.candidates for s in p.shots if s.panel is None and not s.imported):
                raise PipelineError("images were already generated: re-rolling would discard all review work")
            p.options.seed += 1
            k = kind_of(p)
            imported = [s for s in p.shots if s.imported]  # an imported dataset's images are never re-planned
            p.shots = imported + k.generate_shots(p) + k.sheet_shots(p)
            p.stage = Stage.SHOTLIST
        self.store.update(name, apply)

    def apply_plan_fit(self, name: str, values: dict[str, dict[str, str]]) -> list[str]:
        """Save which values of the plan suit this LoRA and plan the shots without images again (plan_fit.py), in one
        locked update. Returns the ids of the changed shots; PipelineError when the settings leave no plan."""
        def apply(p: Project) -> list[str]:
            if p.plan_fit.queued:
                raise PipelineError("the AI is still answering: wait for it, or cancel it on the Queue page")
            try:
                set_fit(p, values)
            except ValueError as e:
                raise PipelineError(str(e)) from e
            for a in p.plan_fit.answers:
                a.decided = a.done
            return replan(p, self.rng)
        return self.store.update(name, apply)

    def start_plan_check(self, name: str, text: str) -> None:
        """Record a check of the plan's values, marked queued (the caller submits ask_plan_check). text: what the LoRA
        teaches, in the user's words."""
        text = " ".join(text.split()).strip(" .")
        _check_question(self.store.load(name), text)

        def apply(p: Project):
            fit = p.plan_fit
            if fit.queued:
                raise PipelineError("the AI is still answering")
            if not text:
                raise PipelineError("say what the LoRA teaches")
            fit.answers = [FitAnswer(axis=a, value=v) for a, v in questions(p)]
            fit.teaches, fit.about = text, fingerprint(p)
            fit.queued, fit.error = True, None
        self.store.update(name, apply)

    def requeue_plan_check(self, name: str) -> None:
        """Ask again what has no usable answer."""
        def apply(p: Project):
            fit = p.plan_fit
            if fit.queued:
                raise PipelineError("the AI is still answering")
            if fit.about != fingerprint(p):
                raise PipelineError("the bible changed since: check again")
            for a in fit.answers:
                a.done = a.done and a.sure is not None
            fit.queued, fit.error = True, None
        self.store.update(name, apply)

    def ask_plan_check(self, name: str) -> None:
        """Worker job: the questions about the plan; every answer is saved at once."""
        error = None
        try:
            for axis, value in [(a.axis, a.value) for a in self.store.load(name).plan_fit.answers if not a.done]:
                p = self.store.load(name)
                if not p.plan_fit.queued:
                    return
                if p.plan_fit.about != fingerprint(p):
                    raise PipelineError("the bible changed during the check: check again")
                what = p.plan_fit.teaches
                known = self.knowledge.for_tags([*core_names(p), *split_tags(what)])
                lead = "What the words mean: " + " ".join(e.text() for e in known) + " " if known else ""
                sure = self._suits(p, lead + drawing(p, axis, value, what))

                def record(p: Project, axis=axis, value=value, sure=sure):
                    for a in p.plan_fit.answers:
                        if (a.axis, a.value) == (axis, value):
                            a.done, a.sure, a.decided = True, sure, False
                self.store.update(name, record)
        except Exception as e:  # shown on the card with "ask again"; the answers stay
            if not isinstance(e, ERRORS):
                log.exception("unexpected error checking the plan of %s", name)
            error = str(e) or type(e).__name__
        self._end_plan_check(name, error)

    def _end_plan_check(self, name: str, error: str | None) -> None:
        def apply(p: Project):
            p.plan_fit.queued, p.plan_fit.error = False, error
        self.store.update(name, apply)

    def refresh_sheet_shots(self, name: str) -> None:
        """Re-sync the sheet_* dataset items with the currently approved panels; keeps all other shots,
        and keeps sheet items (captions, rejection) whose panel image did not change."""
        def apply(p: Project):
            old = {s.id: s for s in p.shots if s.panel is not None}
            fresh = [o if (o := old.get(s.id)) is not None and o.approved_path() == s.approved_path() else s
                     for s in kind_of(p).sheet_shots(p)]
            p.shots = [s for s in p.shots if s.panel is None] + fresh
        self.store.update(name, apply)

    def render_shot(self, name: str, shot_id: str, cid: str) -> None:
        p = self.store.load(name)
        shot = _item_or_none(p, ("shot", shot_id))
        cand = shot.candidate(cid) if shot is not None else None
        if cand is None:  # deleted or rebuilt before this job started
            return
        seed = cand.seed
        k = kind_of(p)
        if p.source == "lora":  # text to image on the old LoRA's own model, no edits
            self._run_candidate(name, ("shot", shot_id), cid,
                                lambda on_queued: self._source_shot(p, shot, seed, on_queued))
            return
        refs = k.shot_refs(p, shot)

        stem = _out_rel(("shot", shot_id), cid).removesuffix(".png")

        def draw(on_queued):
            uploads = [self._ref_upload(name, p, r, shot) for r in refs]
            from .portraits import portrait_rel
            if drawn := [portrait_rel(p, shot, r.portrait) for r in refs if r.portrait is not None]:
                self._set(name, ("shot", shot_id), cid, portraits=drawn)  # "new person N" may draw them again
            zoom = k.reframe(p, shot)
            if zoom is None:
                prompt = k.shot_prompt(p, shot, refs)
                return self._render(self.wf.shot, prompt, uploads, k.shot_size(p, shot), seed, on_queued)
            # two steps: the full-body version first, then a zoom edit of that finished image
            full = shot.model_copy(update={"framing": "full_body"})
            data = self._render(self.wf.shot, k.shot_prompt(p, full, refs), uploads, k.shot_size(p, full), seed,
                                on_queued)
            base = stem + "_base.png"
            self.store.path(name, base).write_bytes(data)
            return self._render(self.wf.shot, zoom, [self._upload(name, base)], k.shot_size(p, shot), seed, on_queued)

        def produce(on_queued):
            data = draw(on_queued)
            if k.background_fix(p, shot, ["simple background"]) is None:  # a plain background is planned, or a
                return data  # character: no tagger pass needed
            plain = stem + "_plain.png"
            self.store.path(name, plain).write_bytes(data)
            fix = k.background_fix(p, shot, self._tags_or_empty(name, plain))
            if fix is None:
                self.store.path(name, plain).unlink(missing_ok=True)
                return data
            return self._render(self.wf.shot, fix, [self._upload(name, plain)], k.shot_size(p, shot), seed, on_queued)

        self._run_candidate(name, ("shot", shot_id), cid, produce)

    def caption_shot(self, name: str, shot_id: str) -> None:
        try:
            self._caption_shot(name, shot_id)
        except Exception:  # never leave the shot flagged as queued: that would block edits and re-captioning
            try:
                self._unqueue_caption(name, shot_id)
            except Exception:
                log.exception("could not clear the caption flag of %s/%s", name, shot_id)
            raise

    def _caption_shot(self, name: str, shot_id: str) -> None:
        p = self.store.load(name)
        shot = _item_or_none(p, ("shot", shot_id))
        rel = shot.approved_path() if shot is not None else None
        if not rel:
            self._unqueue_caption(name, shot_id)
            return
        try:
            tags, text = self._describe(p, rel, self._caption_knowledge(p, shot) + kind_of(p).nl_instruction(p, shot),
                                        CAPTION)
        except Exception as e:  # any failure is shown on the caption page, never a silent worker error
            if not isinstance(e, ERRORS):
                log.exception("unexpected error captioning %s", shot_id)
            message = str(e) or type(e).__name__

            def record(p: Project):
                if (s := _item_or_none(p, ("shot", shot_id))) is not None:
                    s.caption_error = message
                    s.caption_queued = False
            self.store.update(name, record)
            return

        def apply(p: Project):
            s = _item_or_none(p, ("shot", shot_id))
            if s is None:
                return
            s.caption_queued = False
            if s.approved_path() != rel:  # a different image was picked while this one was being captioned
                s.caption_error = "image changed while captioning - caption again"
                return
            set_reading(p, s, split_tags(tags))
            s.tags_caption = kind_of(p).tag_caption(p, s)
            s.nl_caption = clean_nl(text, p.bible.trigger)
            s.caption_error = None
        self.store.update(name, apply)

    def _caption_knowledge(self, p: Project, shot: Shot) -> str:
        """The knowledge entries of what the caption will name, in front of its instruction: never of what the
        trigger stands for, which the caption must not describe. Read from the image's tags as they are known now."""
        c = shot.candidate(shot.approved)
        if c is None or not c.tags:
            return ""
        named = split_tags(kind_of(p).tag_caption(p, shot.model_copy(update={"tagger_tags": c.tags})))
        try:
            entries = self.knowledge.for_tags(named)
        except KnowledgeError as e:  # shown on the Knowledge page: no reason to stop every caption
            log.warning("captioning without knowledge: %s", e)
            return ""
        if not entries:
            return ""
        return "What some words mean, in case the image shows it: " + " ".join(e.text() for e in entries) + " "

    def _unqueue_caption(self, name: str, shot_id: str) -> None:
        def apply(p: Project):
            if (s := _item_or_none(p, ("shot", shot_id))) is not None:
                s.caption_queued = False
        self.store.update(name, apply)

    def _recover(self, name: str, target: Target, c: Candidate) -> str | None:
        """Fetch and save the output of a job that finished while chargen was down; returns its path."""
        entry = self.comfy.history(c.job_id)
        if not (entry and (entry.get("status") or {}).get("completed")):
            return None
        files = parse_outputs(entry["prompt"][2], entry).images.get("OUT_IMAGE")
        if not files:
            return None
        rel = _out_rel(target, c.id)
        self.store.path(name, rel).write_bytes(self.comfy.download(files[0]))
        return rel

    def reconcile(self, name: str, online: bool = True) -> None:
        """After a restart: recover finished ComfyUI jobs, fail the rest so they can be regenerated.
        With online=False ComfyUI is not asked at all (a hung server would stall every lookup)."""
        def clear_memory_state(p: Project):  # the worker queue and the training process were in memory: gone
            for s in p.shots:
                s.caption_queued = False
            for c in p.corrections:
                if c.queued:
                    c.queued, c.error = False, "interrupted - ask again"
            if p.plan_fit.queued:
                p.plan_fit.queued, p.plan_fit.error = False, "interrupted - ask again"
            p.dataset_queued = False
            if p.training.status == "queued":
                p.training.status, p.training.error = "failed", "chargen was restarted before the training started"
            elif p.training.status == "running":
                p.training.status, p.training.error = "failed", (
                    "chargen stopped during training (if it was killed, check that no python/accelerate process "
                    "is still using the GPU)")
            for c in [*p.grid.cells, *p.grid.originals, *(p.source_lora.probe if p.source_lora else [])]:
                if c.status == "queued":
                    c.status, c.error = "failed", "interrupted - render again"
        self.store.update(name, clear_memory_state)
        self._end_upload(name, "failed", "chargen was restarted during the upload")
        p = self.store.load(name)
        targets = [(("panel", pl.key), pl) for pl in p.panels] + [(("shot", s.id), s) for s in p.shots if s.panel is None]
        for target, item in targets:
            for c in item.candidates:
                if c.status != "queued":
                    continue
                rel = None
                if online and c.job_id:
                    try:
                        rel = self._recover(name, target, c)
                    except Exception:  # odd history shape, write failure, ...: fall back to "regenerate"
                        log.info("could not recover %s/%s (job %s)", target, c.id, c.job_id, exc_info=True)
                if rel:
                    self._set(name, target, c.id, status="done", path=rel, error=None)
                else:
                    self._set(name, target, c.id, status="failed", error="interrupted - regenerate")

    # ---------- cancelling worker jobs ----------
    def cancelled(self, job) -> None:
        """Worker cleanup hook: record in the project that a job was cancelled before it ran, so nothing stays
        "queued" (a candidate or test cell: failed "cancelled"; a caption: unflagged; analyze: a retry). Dispatched
        on the job function's name; a project deleted meanwhile is ignored."""
        kind, args = getattr(job.fn, "__name__", ""), job.args
        if getattr(job.fn, "__self__", None) is self.designer:
            return self.designer.cancelled(job)
        try:
            if kind in ("render_panel", "render_shot") and len(args) == 3:
                name, key, cid = args
                self._fail_queued(name, ("panel" if kind == "render_panel" else "shot", key), cid)
            elif kind == "render_test_cell" and len(args) == 2:
                self._fail_queued_cell(*args)
            elif kind == "render_probe_cell" and len(args) == 2:
                self._set_probe(*args, status="failed", error="cancelled")
            elif kind == "render_scene_image" and len(args) == 2:
                self._fail_queued_scene_image(*args, "cancelled")
            elif kind == "ask_correction" and len(args) == 2:
                self._end_correction(*args, "cancelled")
            elif kind == "ask_plan_check" and len(args) == 1:
                self._end_plan_check(*args, "cancelled")
            elif kind == "caption_shot" and len(args) == 2:
                self._unqueue_caption(*args)
            elif kind == "analyze" and len(args) == 1:
                def retry(p: Project):
                    if p.stage is Stage.NEW:
                        p.analyze_error = "cancelled - analyze again"
                self.store.update(args[0], retry)
            elif kind == "finish_dataset" and len(args) == 1:
                self.store.update(args[0], lambda p: setattr(p, "dataset_queued", False))
            elif kind == "upload_civitai" and len(args) == 1:
                self._end_upload(*args, "cancelled")
            elif kind == "train" and len(args) == 2:
                name, run_id = args

                def cancel_run(p: Project):
                    if p.training.id == run_id and p.training.status == "queued":
                        p.training.status, p.training.error = "cancelled", None
                self.store.update(name, cancel_run)
        except (FileNotFoundError, ValueError):  # the project was deleted (or never existed)
            log.info("cancelled %s for a missing project", job.label)

    def _fail_queued(self, name: str, target: Target, cid: str) -> None:
        def apply(p: Project):
            item = _item_or_none(p, target)
            c = item.candidate(cid) if item is not None else None
            if c is not None and c.status == "queued":
                c.status, c.error = "failed", "cancelled"
        self.store.update(name, apply)

    def _fail_queued_cell(self, name: str, cid: str) -> None:
        def apply(p: Project):
            c = p.grid.cell(cid)
            if c is not None and c.status == "queued":
                c.status, c.error = "failed", "cancelled"
        self.store.update(name, apply)

    def stop_job(self, job) -> None:
        """Worker stop hook for the running job: every ComfyUI and Basalt call fails with "cancelled" until resume_jobs(); a
        running training is killed (Pipeline.train records "cancelled")."""
        self.comfy.stop()
        self.llm.stop()
        if getattr(job.fn, "__name__", "") in ("train", "finish_dataset") and job.project:
            training_proc.cancel(job.project)

    def resume_jobs(self) -> None:
        """Worker hook, before each job: undo stop_job."""
        self.comfy.resume()
        self.llm.resume()

    # ---------- LoRA test grid ----------
    def render_reg_images(self, name: str, progress: Callable[[int, int], None] | None = None,
                          should_stop: Callable[[], bool] | None = None) -> list[tuple[str, str]]:
        """Render the missing regularization images (regularize.py) into reg/<shot>.png; returns (shot id, caption)
        for every image of the exported dataset (what is trained, even if the project changed since), each caption
        leading with the export's rating as the exported ones do (none for an export from before ratings). An image whose sidecar matches what it would be rendered from
        is kept. Raises InterruptedError when should_stop() turns true between two images, PipelineError when the
        project no longer matches the export."""
        import json
        from .export import exported_rating
        from .regularize import REG_DIR, reg_caption, reg_job, reg_workflow
        p = self.store.load(name)
        # the export's rating, not the project's: reg images must match the captions they are trained beside
        rating = exported_rating(self.store.dir(name) / "dataset")
        images = self.store.dir(name) / "dataset" / "images"
        ids = sorted(f.stem for f in images.glob("*.png"))
        by_id = {s.id: s for s in p.shots}
        stale = [sid for sid in ids if sid not in by_id or not reg_caption(p, by_id[sid])]
        if stale:
            raise PipelineError("the captions changed since the export (" + ", ".join(stale[:5])
                                + "): export the dataset again")
        items = [by_id[sid] for sid in ids]
        out = []
        for i, shot in enumerate(items):
            if progress:
                progress(i, len(items))
            if should_stop and should_stop():
                raise InterruptedError("stopped while rendering regularization images")
            with Image.open(images / f"{shot.id}.png") as img:
                job = reg_job(p, shot, img.size, rating or "safe")
            png, meta = self.store.path(name, f"{REG_DIR}/{shot.id}.png"), self.store.path(name, f"{REG_DIR}/{shot.id}.json")
            try:
                cached = png.exists() and meta.exists() and json.loads(meta.read_text(encoding="utf-8")) == job
            except ValueError:  # a sidecar cut short: render again
                cached = False
            if not cached:
                files = self._run_gpu(reg_workflow(self._template(job["model"]), job)).images.get("OUT_IMAGE")
                if not files:
                    raise ComfyError("workflow produced no OUT_IMAGE")
                png.parent.mkdir(exist_ok=True)
                png.write_bytes(self.comfy.download(files[0]))
                meta.write_text(json.dumps(job, indent=2), encoding="utf-8")
            out.append((shot.id, f"{rating}, {job['caption']}" if rating else job["caption"]))
        if progress:
            progress(len(items), len(items))
        return out

    def lora_run(self, name: str, p: Project | None = None) -> tuple[dict | None, list[Epoch]]:
        """(run.json, saved epochs) of the project's current LoRA; (None, []) when nothing was trained. p: the
        project, when the caller has loaded it already."""
        p = p or self.store.load(name)
        lora_dir = self.store.dir(name) / "lora"
        run = read_run(lora_dir, lora_name(p.bible.trigger))
        if run is None:
            return None, []
        trained = backends.BACKENDS.get(run["backend"])
        return run, find_epochs(lora_dir, run["name"], trained.converts if trained else True)

    @staticmethod
    def _run_backend(run: dict) -> "backends.Backend":
        """The backend that trained the run; PipelineError for one this version does not know."""
        if (trained := backends.BACKENDS.get(run["backend"])) is None:
            raise PipelineError(f"this LoRA was trained with an unknown backend {run['backend']!r}: train it again")
        return trained

    def use_model(self, name: str, model: str) -> None:
        """Make model the project's base model for the Test grid, regularization images and portraits. A negative
        that is the old backend's default becomes the new one's; a hand-written one is kept."""
        _backend_of(model)
        self.store.update(name, lambda p: switch_model(p, model))

    def render_models(self) -> dict[str, list[str]]:
        """The UNETs ComfyUI has, by backend key (backends.for_model; others left out). Cached for a minute; a short
        timeout keeps a hung ComfyUI from stalling the page."""
        now = time.monotonic()
        cached = getattr(self, "_unets", None)
        if cached is None or now - cached[0] > 60:
            try:
                spec = self.comfy.node_info("UNETLoader").get("UNETLoader", {}).get("input", {}).get("required", {})
                names = (spec.get("unet_name") or [[]])[0]
            except Exception:
                log.info("could not read ComfyUI's model list", exc_info=True)
                names = []
            by = {key: [] for key in backends.BACKENDS}
            for n in names:
                if isinstance(n, str) and (b := backends.for_model(n)) is not None:
                    by[b.key].append(n)
            cached = self._unets = (now, by)
        return cached[1]

    def _delete_images(self, name: str, rels: list[str]) -> None:
        """Best effort, and never inside a store.update: on Windows a file another program has open (the browser
        loading it, an image viewer) cannot be deleted, and that must not keep project.json from being saved."""
        # a two-step concept shot (full body, then zoomed) keeps its full-body step next to it
        rels = [*rels, *(r.removesuffix(".png") + "_base.png" for r in rels if r.startswith("shots/"))]
        for rel in rels:
            try:
                self.store.path(name, rel).unlink(missing_ok=True)
            except (OSError, ValueError):
                log.info("could not delete %s/%s", name, rel, exc_info=True)

    def queue_test_grid(self, name: str) -> list[str]:
        """Queue every (prompt, epoch) slot that has no current cell, in one locked update; returns the new cell
        ids. A cell is current when it was rendered (or is queued) with today's prompt, negative, model, strength,
        seed and training run; other cells are dropped together with their images."""
        run, epochs = self.lora_run(name)
        if not epochs:
            raise PipelineError("no trained LoRA yet: train it first")
        load = self.cast_loader(self.store.load(name))

        def apply(p: Project):
            if p.training.active():
                raise PipelineError("a training is queued or running: test when it is done")
            g = p.grid
            if not g.prompts:
                raise PipelineError("add at least one prompt")
            _check_adults_only(p, load, g.prompts)
            trained = self._run_backend(run)
            if (chosen := backends.for_model(g.model)) is None or chosen.key != trained.key:
                raise PipelineError(f"this LoRA was trained on {trained.label} ({run['model'] or 'its base model'}): "
                                    f"choose a {trained.label} base model for the grid")
            keys = {e.key for e in epochs}
            keep = [c for c in g.cells if c.status != "failed" and c.epoch in keys and c.matches(g, run["run_id"])]
            dropped = [c.path for c in g.cells if c not in keep and c.path]
            have = {(c.prompt, c.epoch) for c in keep}
            new = [GridCell(id=f"t{uuid.uuid4().hex[:8]}", seed=g.row_seed(i), prompt=i, epoch=e.key,
                            run_id=run["run_id"], text=text, negative=g.negative, model=g.model, strength=g.strength)
                   for i, text in enumerate(g.prompts) for e in epochs if (i, e.key) not in have]
            g.cells = keep + new
            current, missing = self.originals_todo(p)
            ids = {c.id for c in current}
            dropped += [c.path for c in g.originals if c.path and c.id not in ids]
            g.originals = current + missing
            return [c.id for c in [*new, *missing]], dropped
        ids, dropped = self.store.update(name, apply)
        self._delete_images(name, dropped)
        return ids

    def retry_test_cell(self, name: str, cid: str) -> str | None:
        """Queue a failed cell again with the same settings; None when it is not a failed cell."""
        def apply(p: Project):
            c = p.grid.cell(cid)
            if c is None or c.status != "failed" or p.training.active():
                return None
            c.status, c.error = "queued", None
            return cid
        return self.store.update(name, apply)

    # ---------- the chosen epoch ----------
    def choose_lora(self, name: str, epoch: str, strength: float, run_id: str | None = None) -> None:
        """Mark an epoch of the current training as the one to use (scenes, later the library). run_id: the training
        the page showed (refused when the LoRA was trained again since). Nothing is converted here: training
        converts every epoch, and a copy missing from an older run is made by the grid on the worker."""
        p = self.store.load(name)
        if p.training.active():
            raise PipelineError("a training is queued or running: choose an epoch when it is done")
        run, epochs = self.lora_run(name, p)
        if run is None:
            raise PipelineError("no trained LoRA yet: train it first")
        if run_id is not None and run_id != run["run_id"]:
            raise PipelineError("the LoRA was trained again since this page was loaded: look at the new grid first")
        trained = self._run_backend(run)
        ep = next((e for e in epochs if e.key == epoch), None)
        if ep is None:
            raise PipelineError(f"no epoch {epoch} in the current training")
        if not ep.comfy.exists():
            raise PipelineError(f"{ep.label} is not converted for ComfyUI yet: render this epoch in the grid first")
        trigger = run.get("trigger") or normalize_trigger(p.bible.trigger)
        if not run.get("trigger") and lora_name(p.bible.trigger) != run["name"]:
            raise PipelineError(f"the trigger changed since this training (it was trained as {run['name']}): set "
                                "it back or train again")
        chosen = ChosenLora(run_id=run["run_id"], epoch=epoch, backend=trained.key, model=run["model"],
                            strength=strength, trigger=trigger,
                            rating=r if isinstance(r := run.get("rating"), str) else "",
                            epochs=n if isinstance(n := run.get("epochs"), int) else None)
        lora_dir = self.store.dir(name) / "lora"

        def apply(p: Project):
            if p.training.active():
                raise PipelineError("a training is queued or running: choose an epoch when it is done")
            now = read_run(lora_dir, run["name"])
            if now is None or now["run_id"] != run["run_id"]:
                raise PipelineError("the LoRA was trained again meanwhile: look at the new grid first")
            p.lora = chosen
        self.store.update(name, apply)

    def chosen_lora(self, name: str, p: Project | None = None) -> tuple[Path | None, str | None]:
        """(the chosen epoch's ComfyUI file, None) when it can be used, else (None, why not). p: the project, when
        the caller has loaded it (its p.lora is then the choice the file belongs to)."""
        p = p or self.store.load(name)
        if p.lora is None:
            return None, "no epoch chosen on the Test page"
        run, epochs = self.lora_run(name, p)
        if run is None or run["run_id"] != p.lora.run_id:
            return None, "chosen from an older training: choose an epoch again"
        ep = next((e for e in epochs if e.key == p.lora.epoch), None)
        if ep is None or not ep.comfy.exists():
            return None, f"the chosen epoch's file is missing ({epoch_label(p.lora.epoch)})"
        return ep.comfy, None

    # ---------- Civitai ----------
    def civitai_fields(self, name: str, p: Project):
        """The upload form's fields: the saved ones, else suggestions for the chosen epoch (p.lora must be set)."""
        return p.civitai.fields or self.civitai_suggestion(name, p)

    def civitai_suggestion(self, name: str, p: Project):
        first = next(iter(civitai.showcase(p)), None)
        path, _ = self.chosen_lora(name, p)
        return civitai.suggest(p, civitai.sampler_info(self.store.path(name, first.path)) if first else None,
                               civitai.trained_info(path) if path else None)

    def civitai_block(self, name: str, p: Project) -> str | None:
        """Why p's LoRA may not be prepared for Civitai now, else None."""
        from .rating import generation_block, minor_words
        if p.training.active():
            return "a training is queued or running: wait until it is done"
        if problem := self.chosen_lora(name, p)[1]:
            return problem
        if p.lora.backend not in civitai.BASE_MODELS:
            return f"no Civitai base model is known for this LoRA's backend ({p.lora.backend})"
        if adult := civitai.adult_rating(p):
            since = "" if p.rating == adult else f"this LoRA was trained or tested as {adult}; "
            if message := generation_block(p.model_copy(update={"rating": adult}), self.cast_loader(p)):
                return since + message
            f, images = self.civitai_fields(name, p), set(civitai.chosen_images(p))
            texts = [("name", f.name), ("version", f.version), ("tags", ", ".join(f.tags)),
                     ("trigger words", ", ".join(f.trigger_words)), ("description", f.description),
                     ("version notes", f.notes),
                     ("the trained trigger", p.lora.trigger),  # the file's name, and in every image's prompt
                     *((f"image {c.prompt + 1}", c.text) for c in civitai.showcase(p) if c.id in images)]
            if bad := [f"{where}: {', '.join(found)}" for where, text in texts if (found := minor_words(text))]:
                return f"{since}{adult} projects are adults only: " + "; ".join(bad)
        return None

    def prepare_civitai(self, name: str) -> None:
        """Write the files to upload (civitai/ in the project) for the saved or suggested fields."""
        with self._civitai_lock:
            p = self.store.load(name)
            if p.civitai.upload.active():
                raise PipelineError("these files are being uploaded: wait until it is done, or cancel it")
            if reason := self.civitai_block(name, p):
                raise PipelineError(reason)
            fields, chosen = self.civitai_fields(name, p), civitai.chosen_images(p)
            cells = [c for c in civitai.showcase(p) if c.id in chosen]
            try:
                civitai.write_files(self.store.dir(name), self.chosen_lora(name, p)[0], lora_name(p.lora.trigger), cells)
                made = civitai.fingerprint(p, fields)
                self.store.update(name, lambda q: setattr(q.civitai, "prepared", made))
            except (OSError, ValueError) as e:  # also the project deleted meanwhile
                raise PipelineError(f"could not prepare the files: {e}") from e

    def civitai_client(self, key: str, host: str) -> CivitaiClient:
        return CivitaiClient(key, host)

    def _upload_problem(self, name: str, p: Project) -> str | None:
        """Why the prepared files may not be sent now, else None."""
        if reason := self.civitai_block(name, p):
            return reason
        fields, u = self.civitai_fields(name, p), p.civitai.upload
        if not p.civitai.prepared or p.civitai.prepared != civitai.fingerprint(p, fields):
            return "prepare the files first: they are missing or out of date"
        images = civitai.chosen_images(p)
        if not images:
            return "Civitai wants at least one image: choose one and prepare the files again"
        expected = {f"{lora_name(p.lora.trigger)}.safetensors", *(f"{i:02d}.png" for i in range(1, len(images) + 1))}
        if set(civitai.prepared_files(self.store.dir(name))) != expected:
            return "the files in the civitai folder are not the prepared ones: prepare them again"
        if u.model_id is not None and (problem := self._wrong_host(u.host, p, fields)):
            return problem
        if civitai_key(self.store.root) is None:
            return "no API key: put CIVITAI_API_KEY=... into the .env file next to the projects folder"
        return None

    @staticmethod
    def _wrong_host(host: str, p: Project, fields) -> str | None:
        if host != "civitai.red" and civitai.upload_host(p, fields) == "civitai.red":
            return (f"this LoRA now belongs on civitai.red, but its draft is on {host}: upload it as a new model and "
                    "delete the old draft")
        return None

    def queue_civitai(self, name: str, mode: str, looked: bool = False) -> None:
        """Mark the prepared files for upload_civitai. mode: "continue" (the first upload too), "version" (a new
        version of the model uploaded before) or "new" (a new model instead of that one). looked: the user looked on
        Civitai for what an unanswered request may have created."""
        with self._civitai_lock:
            p = self.store.load(name)
            u = p.civitai.upload
            if u.active():
                raise PipelineError("this LoRA is already queued or being uploaded")
            pending, earlier = u.pending, u.model_copy(update={"previous": None, "error": None})
            if mode == "new":
                u = CivitaiUpload(previous=earlier if u.model_id is not None else None)
            elif mode == "version":
                if u.model_id is None:
                    raise PipelineError("there is no uploaded model to add a version to")
                u = CivitaiUpload(host=u.host, model_id=u.model_id, added=True, previous=earlier)
            elif mode != "continue":
                raise PipelineError(f"unknown upload mode {mode!r}")
            elif u.status == "done":
                raise PipelineError("this is already uploaded: add a version or upload a new model")
            elif u.model_id is not None and u.lora != civitai.lora_id(p):
                raise PipelineError("the unfinished draft is for another training or epoch: add a version or upload a "
                                    "new model")
            if pending and not looked:
                raise PipelineError(f"Civitai never confirmed the {pending} of the last try, it may be there already: "
                                    f"look at your drafts on {earlier.host} first")
            p.civitai.upload = u
            if problem := self._upload_problem(name, p):
                raise PipelineError(problem)
            if u.model_id is None:
                u.host = civitai.upload_host(p, self.civitai_fields(name, p))
            u.lora, u.status, u.error, u.pending = civitai.lora_id(p), "queued", None, ""
            self.store.update(name, lambda q: setattr(q.civitai, "upload", u))

    def _set_upload(self, name: str, **fields) -> None:
        def apply(p: Project):
            for k, v in fields.items():
                setattr(p.civitai.upload, k, v)
        self.store.update(name, apply)

    def _end_upload(self, name: str, status: str, error: str | None = None) -> None:
        """Record how the upload ended. One that was to replace an earlier upload and created nothing yet gives way to
        that one again."""
        def apply(p: Project):
            u = p.civitai.upload
            if not u.active():
                return
            if u.previous is not None:  # dropped with the first id of its own
                p.civitai.upload = u.previous
                p.civitai.upload.pending = u.pending or u.previous.pending
                p.civitai.upload.error = f"The new {'version' if u.added else 'model'} was not uploaded: {error or status}"
            else:
                u.status, u.error = status, error
        self.store.update(name, apply)

    def upload_civitai(self, name: str) -> None:
        """Worker job: create what is still missing of the draft. Publishing stays with the user, on the site."""
        if self.store.load(name).civitai.upload.status != "queued":
            return  # cancelled meanwhile
        try:
            self._set_upload(name, status="running")
            self._send_draft(name)
            self._end_upload(name, "done")
        except FileNotFoundError:
            if self.store.dir(name).is_dir():
                self._end_upload(name, "failed", "a prepared file is missing: prepare the files again")
            else:
                log.info("%s was deleted during its upload", name)
        except Cancelled:
            self._end_upload(name, "cancelled")
        except (CivitaiError, PipelineError, OSError, ValueError) as e:
            self._end_upload(name, "failed", str(e))
        except Exception as e:
            self._end_upload(name, "failed", f"unexpected problem ({type(e).__name__}), see chargen's log")
            raise
        finally:
            self.civitai_progress.pop(name, None)

    def _recheck_upload(self, name: str, sent: Project, fields, host: str) -> None:
        """Before every step: the project may have changed since the upload began. Both the project as it is now and
        what is being sent must still be allowed, and on this site."""
        now = self.store.load(name)
        as_sent = now.model_copy(update={"lora": sent.lora, "grid": sent.grid,
                                         "civitai": sent.civitai.model_copy(update={"fields": fields})})
        for p in (now, as_sent):
            if problem := self.civitai_block(name, p) or self._wrong_host(host, p, self.civitai_fields(name, p)):
                raise PipelineError(problem)

    def _create_on_civitai(self, name: str, what: str, create: Callable[[], int], saved: Callable[[int], dict]) -> int:
        """Create something and save its id. In between it is "pending" in the project: asked for, perhaps there."""
        self._set_upload(name, pending=what)
        try:
            new = create()
        except CivitaiError as e:
            if not isinstance(e, Unanswered):  # a plain refusal: nothing was created
                self._set_upload(name, pending="")
            raise
        for _ in range(5):
            try:
                self._set_upload(name, pending="", **saved(new))
                return new
            except FileNotFoundError:  # the project was deleted
                raise
            except OSError as e:
                problem = e
                time.sleep(SAVE_PAUSE)
        raise PipelineError(f"the {what} was created on Civitai (id {new}), but the project could not be saved: {problem}")

    def _send_draft(self, name: str) -> None:
        p = self.store.load(name)
        if problem := self._upload_problem(name, p):  # anything may have changed while it waited
            raise PipelineError(problem)
        fields, u, folder = self.civitai_fields(name, p), p.civitai.upload, self.store.dir(name) / civitai.DIR
        if u.model_id is None:
            u.host = civitai.upload_host(p, fields)
            self._set_upload(name, host=u.host)
        client = self.civitai_client(civitai_key(self.store.root), u.host)
        lora, chosen = lora_name(p.lora.trigger), civitai.chosen_images(p)
        path = folder / f"{lora}.safetensors"
        lora_hash = civitai.autov3(path)
        images = []  # (file, what to send with it), read before anything is created
        for i, c in enumerate(c for c in civitai.showcase(p) if c.id in chosen):
            png = folder / f"{i + 1:02d}.png"
            with Image.open(png) as im:
                width, height = im.size
            info = civitai.sampler_info(self.store.path(name, c.path))
            images.append((png, {"name": png.name, "index": i, "type": "image", "width": width, "height": height,
                                 "mimeType": "image/png", "meta": civitai.image_meta(c, info, lora, lora_hash)}))
        stopped = self._upload_stop.is_set

        def progress(text: str) -> None:
            if stopped():
                raise Cancelled("cancelled")
            self.civitai_progress[name] = text

        def step(text: str) -> None:
            progress(text)
            self._recheck_upload(name, p, fields, u.host)

        if u.model_id is None:
            step("creating the model")
            request = civitai.model_request(fields)
            u.model_id = self._create_on_civitai(name, "model", lambda: client.create("model.upsert", request),
                                                 lambda new: {"model_id": new, "previous": None})
        if u.version_id is None:
            step("creating the version")
            request = civitai.version_request(p, fields, u.model_id)
            u.version_id = self._create_on_civitai(name, "version", lambda: client.create("modelVersion.upsert", request),
                                                   lambda new: {"version_id": new, "previous": None})
        if not u.file_sent:
            if not u.file_url:
                step("uploading the LoRA")
                sent = client.upload_file(path, path.name, stopped, lambda done, total: progress(
                    f"uploading the LoRA: {done * 100 // total}% of {total / 2**20:.0f} MB"))
                u.file_url, u.file_backend = sent["url"], sent["backend"]
                self._set_upload(name, file_url=u.file_url, file_backend=u.file_backend)
            step("adding the LoRA to the version")
            file = {"name": path.name, "url": u.file_url, "sizeKB": path.stat().st_size / 1024, "type": "Model",
                    "modelVersionId": u.version_id, "metadata": {"format": "SafeTensor"},
                    **({"backend": u.file_backend} if u.file_backend else {})}
            self._create_on_civitai(name, "file", lambda: client.create("modelFile.create", file),
                                    lambda new: {"file_sent": True, "file_url": "", "file_backend": None})
        if u.post_id is None:
            ready = []
            for png, data in images:
                step(f"uploading image {data['index'] + 1} of {len(images)}")
                ready.append(data | {"url": client.upload_image(png), "modelVersionId": u.version_id})
            step("adding the images")
            post = {"modelVersionId": u.version_id, "publish": False, "images": ready}
            self._create_on_civitai(name, "images", lambda: client.create("post.createWithImages", post),
                                    lambda new: {"post_id": new})

    def cancel_upload(self, name: str) -> None:
        """End an upload that has no job (nothing happens when it has ended)."""
        self._end_upload(name, "cancelled")

    def stop_upload(self, job) -> None:
        """Uploads' Worker stop hook: the running upload ends at its next step or block."""
        self._upload_stop.set()

    def resume_uploads(self) -> None:
        self._upload_stop.clear()

    # ---------- scenes ----------
    def _scene_people(self, scene: Scene) -> tuple[list[list[SceneUse]], list[Project]]:
        """Each person's LoRAs (the chosen epoch's file and strength) and the projects they come from;
        PipelineError naming the person when one cannot be used. Links nothing (that happens on the worker)."""
        people, projects = [], []
        for i, slot in enumerate(scene.slots, start=1):
            if not slot.loras:
                raise PipelineError(f"person {i} has no LoRA: pick a project for every box")
            uses = []
            for sl in slot.loras:
                where = f"person {i} ({sl.project})"
                try:
                    p = self.store.load(sl.project)
                except (FileNotFoundError, ValueError):
                    raise PipelineError(f"{where}: no such project") from None
                path, problem = self.chosen_lora(sl.project, p)
                if problem:
                    raise PipelineError(f"{where}: {problem}")
                trained = backends.BACKENDS.get(p.lora.backend)
                if trained is None or not trained.regions:
                    label = trained.label if trained else p.lora.backend
                    raise PipelineError(f"{where}: its LoRA is an {label} LoRA; scenes need MOSS-Image (train it "
                                        "on MOSS-Image on its Test page)")
                uses.append(SceneUse(path, sl.project, p.lora,
                                     p.lora.strength if sl.strength is None else sl.strength))
                if all(q.name != p.name for q in projects):
                    projects.append(p)
            people.append(uses)
        return people, projects

    def check_lora_project(self, p: Project, rating: str, where: str) -> None:
        """AdultsOnlyError when the LoRA of p may not be used together with adult content (where: in what)."""
        from .rating import ADULT_ONLY, generation_block, item_minor_tags
        as_adult = p if p.rating in ADULT_ONLY else p.model_copy(update={"rating": rating})
        if message := generation_block(as_adult, self.cast_loader(p)):
            raise AdultsOnlyError(f"{p.name}: {message}")
        if found := sorted({t for s in dataset_items(p) for t in item_minor_tags(p, s)}):
            raise AdultsOnlyError(f"{p.name}: the tagger read its dataset images as {', '.join(found)}; its "
                                  f"LoRA cannot be used in {where}")

    def _scene_guard(self, scene: Scene, projects: list[Project]) -> None:
        """The adults-only rule for scenes. When the scene or any of its projects is nsfw/explicit, the whole scene
        is: every project is checked as an adults-only one (a "safe" project's tags too), a LoRA whose dataset the
        tagger read as a minor is refused, and no scene text may hold minor-coded words."""
        from .rating import ADULT_ONLY, minor_words
        adult = [p.name for p in projects if p.rating in ADULT_ONLY]
        if scene.rating not in ADULT_ONLY and not adult:
            return
        rating = scene.rating if scene.rating in ADULT_ONLY else "nsfw"
        for p in projects:
            self.check_lora_project(p, rating, "an adults-only scene")
        texts = [scene.prompt, *(s.caption for s in scene.slots), *(o.caption for o in scene.objects)]
        bad = [f"{t[:50]!r}: {', '.join(found)}" for t in texts if (found := minor_words(t))]
        if bad:
            who = f"{scene.rating} scene" if scene.rating in ADULT_ONLY else f"adults-only LoRA ({', '.join(adult)})"
            raise AdultsOnlyError(f"{who}: " + "; ".join(bad))

    def scene_plan(self, name: str) -> ScenePlan:
        """Everything a render needs, checked (PipelineError says what to fix). The key fingerprints the settings
        and the LoRAs used: images with another key are stale."""
        from .settings import layout
        scene = self.scenes.load(name)
        if len(scene.slots) < 2:
            raise PipelineError("a scene needs at least two people")
        errors, warnings = box_problems(scene)
        if errors:
            raise PipelineError("; ".join(errors))
        lay = layout(self.store.root)
        if lay is None:
            raise PipelineError("the regional node's layout values are not measured: run "
                                "`uv run chargen discover-layout` first")
        people, projects = self._scene_people(scene)
        for slot, uses in zip(scene.slots, people):
            slot.caption = with_triggers(slot.caption, [u.chosen.trigger for u in uses])
        self._scene_guard(scene, projects)
        model = scene.model or people[0][0].chosen.model or backends.MOSS.default_model
        base = backends.for_model(model)
        if base is None or not base.regions:
            raise PipelineError(f"the scene's model {model} is not a MOSS-Image base model")
        warnings += [f"{u.project}'s LoRA was trained on {u.chosen.model}; the scene renders on {model}"
                     for uses in people for u in uses if u.chosen.model and u.chosen.model != model]
        template = hashlib.blake2b(json.dumps(self.wf.moss_test, sort_keys=True).encode(), digest_size=8).hexdigest()
        data = [template, lay, scene.prompt, scene.negative, scene.width, scene.height, scene.rating, model,
                [[s.box.model_dump(), s.caption, [[u.project, u.chosen.run_id, u.chosen.epoch, u.strength]
                                                  for u in uses]] for s, uses in zip(scene.slots, people)],
                [[o.box.model_dump(), o.caption] for o in scene.objects]]
        key = hashlib.blake2b(json.dumps(data).encode(), digest_size=8).hexdigest()
        return ScenePlan(scene, people, model, key, lay, list(dict.fromkeys(warnings)))

    def queue_scene(self, name: str) -> list[str]:
        """Add the missing seeds of the scene's current settings; images made with other settings or seeds (or that
        failed) are dropped with their files. Returns the new image ids: the caller queues render_scene_image for each."""
        key = self.scene_plan(name).key

        def apply(s: Scene):
            seeds = range(s.seed, s.seed + s.count)
            keep = [i for i in s.images if i.status != "failed" and i.key == key and i.seed in seeds]
            dropped = [i.path for i in s.images if i not in keep and i.path]
            have = {i.seed for i in keep}
            new = [SceneImage(id=f"i{uuid.uuid4().hex[:10]}", seed=seed, key=key) for seed in seeds
                   if seed not in have]
            s.images = keep + new
            return [i.id for i in new], dropped
        ids, dropped = self.scenes.update(name, apply)
        for f in dropped:
            (self.scenes.image_dir(name) / f).unlink(missing_ok=True)
        return ids

    def _set_scene_image(self, name: str, iid: str, **fields) -> bool:
        """False when the image (or the scene) is gone."""
        def apply(s: Scene):
            if (img := s.image(iid)) is None:
                return False
            for k, v in fields.items():
                setattr(img, k, v)
            return True
        try:
            return self.scenes.update(name, apply)
        except FileNotFoundError:
            return False

    def render_scene_image(self, key: str, iid: str) -> None:
        """Worker job. key is "scene:<name>" (the queue page groups and labels jobs by it)."""
        name = key.removeprefix("scene:")
        try:
            try:
                img = self.scenes.load(name).image(iid)
            except FileNotFoundError:  # the scene was deleted while this waited
                return
            if img is None or img.status != "queued":
                return
            plan = self.scene_plan(name)  # checked again: projects and settings change while a job waits
            if plan.key != img.key:
                raise PipelineError("the scene changed while this image waited: render again")
            roots = self.comfy.folder_paths().get("loras", [])
            loras = [[(link_lora(u.path, roots, u.project, u.chosen.run_id), u.strength) for u in uses]
                     for uses in plan.people]
            wf = scene_workflow(self.wf.moss_test, plan.scene, plan.model, regions_json(plan.scene, loras), img.seed,
                                plan.layout)
            files = self._run_gpu(wf, on_queued=lambda pid: self._set_scene_image(name, iid, job_id=pid)).images.get("OUT_IMAGE")
            if not files:
                raise ComfyError("workflow produced no OUT_IMAGE")
            out = self.scenes.image_dir(name) / f"{iid}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(self.comfy.download(files[0]))
            if not self._set_scene_image(name, iid, status="done", path=out.name, error=None):
                out.unlink(missing_ok=True)  # dropped (or the scene deleted) while it rendered
                if not any(out.parent.iterdir()):
                    out.parent.rmdir()
        except Exception as e:  # whatever happens, the image must not stay "queued"
            if not isinstance(e, (*ERRORS, ValueError)):
                log.exception("unexpected error rendering scene image %s/%s", name, iid)
            try:
                self._set_scene_image(name, iid, status="failed", error=str(e) or type(e).__name__)
            except Exception:
                log.exception("could not record the failure of scene image %s/%s", name, iid)

    def _fail_queued_scene_image(self, key: str, iid: str, error: str) -> None:
        def apply(s: Scene):
            img = s.image(iid)
            if img is not None and img.status == "queued":
                img.status, img.error = "failed", error
        try:
            self.scenes.update(key.removeprefix("scene:"), apply)
        except FileNotFoundError:
            pass

    def reconcile_scenes(self) -> None:
        """At startup: no worker job survives a restart, so nothing may stay "queued"."""
        for name in self.scenes.names():
            def apply(s: Scene):
                for i in s.images:
                    if i.status == "queued":
                        i.status, i.error = "failed", "interrupted - render again"
            try:
                self.scenes.update(name, apply)
            except Exception:  # one broken scene must not keep the server from starting
                log.exception("could not reconcile scene %s", name)

    def convert(self, raw: Path) -> None:
        """sd-scripts LoRA -> ComfyUI format, for epochs saved before training converted every epoch."""
        if not raw.exists():
            raise PipelineError(f"{raw.name} is missing")
        if not (self.training_dir / "sd-scripts").exists():
            raise PipelineError("this epoch is not converted yet and the training environment is not set up "
                                "(uv run chargen setup-training)")
        convert_lora(self.training_dir, raw)

    def _set_cell(self, name: str, cid: str, **fields) -> bool:
        """Update a cell; False when it is gone (re-rendered with other settings, or retrained meanwhile)."""
        def apply(p: Project):
            if (c := p.grid.cell(cid)) is None:
                return False
            for k, v in fields.items():
                setattr(c, k, v)
            return True
        return self.store.update(name, apply)

    def _finish_cell(self, name: str, cid: str, rel: str, data: bytes) -> None:
        out = self.store.path(name, rel)
        out.parent.mkdir(exist_ok=True)
        out.write_bytes(data)
        if not self._set_cell(name, cid, status="done", path=rel, error=None):
            self._delete_images(name, [rel])  # the cell was dropped while it rendered: no orphaned file

    def render_test_cell(self, name: str, cid: str) -> None:
        rel = f"test/{cid}.png"
        try:
            p = self.store.load(name)
            cell = p.grid.cell(cid)
            if cell is None or cell.status != "queued":
                return
            _check_adults_only(p, self.cast_loader(p), [cell.text])  # queued before a change: still refused
            if cell.epoch == ORIGINAL:
                self._finish_cell(name, cid, rel, self._source_image(
                    p, cell.model, cell.strength, cell.text, cell.negative, GRID_SIZE, cell.seed,
                    lambda pid: self._set_cell(name, cid, job_id=pid)))
                return
            run, epochs = self.lora_run(name)
            ep = next((e for e in epochs if e.key == cell.epoch), None)
            if run is None or run["run_id"] != cell.run_id or ep is None:
                raise PipelineError("this LoRA was replaced by a newer training: render the grid again")
            self._run_backend(run)  # never convert or load a LoRA of a backend this version does not know
            if not ep.comfy.exists():
                self.convert(ep.raw)
            lora = link_lora(ep.comfy, self.comfy.folder_paths().get("loras", []), name, run["run_id"])
            wf = grid_workflow(self._template(cell.model), cell.model, lora, cell.strength, cell.text, cell.negative,
                               cell.seed)
            files = self._run_gpu(wf, on_queued=lambda pid: self._set_cell(name, cid, job_id=pid)).images.get("OUT_IMAGE")
            if not files:
                raise ComfyError("workflow produced no OUT_IMAGE")
            self._finish_cell(name, cid, rel, self.comfy.download(files[0]))
        except Exception as e:  # whatever happens, the cell must not stay "queued"
            if not isinstance(e, (*ERRORS, ValueError, TrainingError)):
                log.exception("unexpected error rendering test cell %s/%s", name, cid)
            try:
                self._set_cell(name, cid, status="failed", error=str(e) or type(e).__name__)
            except Exception:
                log.exception("could not record the failure of test cell %s/%s", name, cid)

    # ---------- training ----------
    def queue_training(self, name: str, epochs: int, dim: int, lr: float, reg: bool = False, model: str = "") -> str:
        """Record a queued training on base model `model` ("" = the grid's) and return its id (the worker job
        carries it). The model becomes the grid's (so regularization images and the grid render with it). The cheap
        checks happen here, so a training that cannot start is refused at once instead of failing in the queue."""
        if not (self.store.dir(name) / "dataset" / "dataset.toml").exists():
            raise PipelineError("export the dataset on the captions page first")
        if self.store.load(name).civitai.upload.active():  # training replaces the LoRA and clears the test images
            raise PipelineError("the LoRA is being uploaded to Civitai: wait until it is done, or cancel it")
        from .export import rating_mismatch
        if problem := rating_mismatch(self.store.load(name), self.store.dir(name) / "dataset"):
            raise PipelineError(problem)
        self.adults_only(name)  # training renders regularization images
        if not (self.training_dir / "sd-scripts").exists():
            raise PipelineError("the training environment is not set up: run `uv run chargen setup-training` once")
        model = model or self.store.load(name).grid.model
        backend = _backend_of(model)
        try:
            folders = self.comfy.folder_paths()
        except Exception:  # ComfyUI down: training checks the files itself when it starts
            log.info("could not ask ComfyUI for its model folders", exc_info=True)
            folders = {}
        if folders and (missing := [v for v, f in backend.training_models(folders, model).items() if f is None]):
            raise PipelineError(f"{backend.label} training files are not in ComfyUI's model folders: "
                                f"{', '.join(missing)} (base model {model})")
        run_id = uuid.uuid4().hex[:8]

        def apply(p: Project):
            if p.training.active():
                raise PipelineError("a training is already queued or running")
            p.training = TrainRun(id=run_id, status="queued", epochs=epochs, dim=dim, lr=lr, reg=reg, model=model,
                                  save_every=backend.defaults.save_every)
            p.options.reg_images = reg  # the form's default next time
            switch_model(p, model)
        self.store.update(name, apply)
        return run_id

    def train(self, name: str, run_id: str) -> None:
        """Worker job for queued training run_id. Skips itself when that run was cancelled while it waited (a
        later training has its own job: this one must not start it early)."""
        def start(p: Project):
            if p.training.id != run_id or p.training.status != "queued":
                return None
            p.training.status = "running"
            t = p.training
            return TrainSettings(epochs=t.epochs, dim=t.dim, lr=t.lr, save_every=t.save_every, reg=t.reg, model=t.model)
        training_proc.begin(name)  # before "running" is visible: a cancel from then on is never lost
        try:
            try:
                settings = self.store.update(name, start)
            except Exception as e:  # never leave it "queued": that would block training and the grid
                self._finish_training(name, run_id, "failed", str(e) or type(e).__name__)
                raise
            if settings is not None:
                self._train(name, run_id, settings)
        finally:
            training_proc.end(name)

    def _clear_grid(self, name: str) -> None:
        """The LoRA files are about to be replaced: the grid's images belong to the old training."""
        def apply(p: Project):
            paths = [c.path for c in p.grid.cells if c.path]
            p.grid.cells = []
            return paths
        self._delete_images(name, self.store.update(name, apply))

    def _finish_training(self, name: str, run_id: str, status: str, error: str | None) -> None:
        def apply(p: Project):
            if p.training.id == run_id:
                p.training.status, p.training.error = status, error
        self.store.update(name, apply)

    def _train(self, name: str, run_id: str, settings: TrainSettings) -> None:
        last_step = [0.0]

        def on_line(line: str) -> None:
            prog = parse_progress(line)
            if prog is None:
                return
            kind, n, total = prog
            if kind == "step":  # tqdm redraws several times a second: write a step at most every 2 s
                if n != total and time.monotonic() - last_step[0] < 2:
                    return
                last_step[0] = time.monotonic()

            def apply(p: Project):
                if kind == "epoch":
                    p.training.epoch = n
                else:
                    p.training.step, p.training.total = n, total
            self.store.update(name, apply)

        def on_reg(n: int, total: int) -> None:
            def apply(p: Project):
                p.training.reg_done, p.training.reg_total = n, total
            self.store.update(name, apply)

        status, error = "done", None
        try:
            run_training(self.store, self, name, settings, training_dir=self.training_dir, on_line=on_line,
                         on_replace=lambda: self._clear_grid(name), on_reg=on_reg,
                         log=lambda text: log.info("%s: %s", name, text))
        except TrainingCancelled:
            status = "cancelled"
        except Exception as e:  # shown on the Test page, never a silent worker error
            if not isinstance(e, (TrainingError, OSError, subprocess.CalledProcessError)):
                log.exception("unexpected error training %s", name)
            status, error = "failed", str(e) or type(e).__name__
        self._finish_training(name, run_id, status, error)
