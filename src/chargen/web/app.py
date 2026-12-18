"""FastAPI UI. All heavy work goes through the worker; routes only read and modify project state."""
from __future__ import annotations

from functools import lru_cache
import logging
import os
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image

from .. import concept_prompts  # the module: the spike's text arm switches PORTRAITS off
from ..concept_prompts import is_interaction, viewer_phrase
from ..portraits import portrait_rel
from ..backends import BACKENDS
from ..concept_vocab import MAX_REFERENCES
from ..kinds import kind_of
from ..models import Stage
from .. import plan_check
from ..plan_fit import fit_notes
from ..pipeline import AdultsOnlyError
from ..dataset import copy_flags
from ..rating import ADULT_ONLY, RATINGS, adult_warnings, generation_block, minor_flags

HERE = Path(__file__).parent
log = logging.getLogger("chargen.web")
STAGE_PAGE = {
    Stage.NEW: "bible", Stage.BIBLE: "bible", Stage.SHEET: "sheet", Stage.SHOTLIST: "shots",
    Stage.REVIEW: "review", Stage.CAPTIONS: "captions", Stage.DONE: "test",
}
MAX_IMPORT = 300  # images per import upload (each is read and converted on its own: store._stage)
STEPS = [("bible", "Bible"), ("sheet", "Sheet"), ("shots", "Shots"), ("review", "Review"), ("dataset", "Dataset"),
         ("captions", "Captions"), ("test", "Test")]


TRANSLATE_STEPS = [("bible", "Bible"), ("probe", "Probe"), ("review", "Review"), ("dataset", "Dataset"),
                   ("captions", "Captions"), ("test", "Test")]


def stage_pages(p) -> dict[Stage, str]:
    """The page each stage works on: a translated LoRA has a probe in place of the sheet (design 2026-12-13)."""
    return STAGE_PAGE | {Stage.SHEET: "probe"} if p is not None and p.source == "lora" else STAGE_PAGE


def steps_for(p) -> list[tuple[str, str]]:
    """The stepper of p: an import plans by top-ups (no Shots step), and a character import has no sheet either."""
    if p is not None and p.source == "lora":
        return TRANSLATE_STEPS
    if p is None or p.source != "import":
        return STEPS
    hidden = {"shots"} | ({"sheet"} if p.kind == "character" else set())
    return [s for s in STEPS if s[0] not in hidden]


def ref_legend(p, shot) -> list[tuple[str, str]]:
    """What each <imageN> of a shot's prompt is, for writing prompt overrides: [("<image1>", "front view ..."), ...]."""
    try:
        refs = kind_of(p).shot_refs(p, shot)
    except (KeyError, ValueError):  # a panel the plan needs is missing: the page must still render
        return []
    return [(f"<image{i}>", f"{{{r.role}}}: {r.label}") for i, r in enumerate(refs, start=1)]


def create_app(store, pipeline, worker, comfy, problems: list[str], uploads=None) -> FastAPI:
    """uploads: the Worker for uploads to Civitai, which need no ComfyUI and no turn in its queue (None: worker)."""
    app = FastAPI(title="chargen")
    app.state.uploads = uploads or worker
    app.state.card_pages = {}  # the pages with the plan card (routes_fit shows them again after a refusal)

    @app.exception_handler(AdultsOnlyError)
    async def adults_only(request: Request, e: AdultsOnlyError):
        """Any route that queues a generation: refused as a conflict, with the reason (rating.generation_block)."""
        return JSONResponse({"detail": str(e)}, status_code=409)
    templates = Jinja2Templates(directory=HERE / "templates")
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")

    def portrait_files(p) -> set[str]:
        """The project's rendered portraits: one directory read per page instead of a check per person and poll."""
        try:
            return {f"shots/{f}" for f in os.listdir(store.dir(p.name) / "shots") if f.startswith("portrait_")}
        except OSError:
            return set()

    def cast_people(p, shot, files: set[str]) -> list[dict]:
        """The people of an interaction shot for the review page: number, Person, the current portrait file once it is
        rendered, and whether "new person N" applies (pool people, with portraits on: not POV)."""
        out = []
        for i, person in enumerate(shot.cast):
            pool = not person.is_character() and concept_prompts.uses_portraits(p)
            rel = portrait_rel(p, shot, i) if pool else None
            out.append({"n": i + 1, "person": person, "portrait": rel if rel in files else None, "redraw": pool})
        return out

    def earlier_people(p, shot, c) -> list[str]:
        """Warnings for a candidate made with portraits since drawn again ("new person N")."""
        if not c.portraits:
            return []
        now = [(i + 1, portrait_rel(p, shot, i)) for i, x in enumerate(shot.cast) if not x.is_character()]
        return [f"made with an earlier portrait of person {n}" for (n, rel), old in zip(now, c.portraits) if rel != old]

    def check_waits(p) -> bool:
        """The check of the plan is queued behind another job (a render, a training)."""
        job = worker.running_job() if callable(getattr(worker, "running_job", None)) else None
        return job is None or job.project != p.name or job.fn != pipeline.ask_plan_check

    def render(request: Request, name: str, **ctx):
        # one page asks for the same files again and again (each candidate against each approved image)
        on_disk = lru_cache(maxsize=None)(store.path)
        base = {"p": None, "img_size": img_size, "asset": asset,
                # what differs between character and concept projects comes from the project's kind
                "panel_label": lambda p, key: kind_of(p).panel_label(p, key),
                "mismatches": lambda p, item, c: kind_of(p).mismatches(p, item, c) + minor_flags(p, c)
                              + copy_flags(p, item, c, lambda rel: on_disk(p.name, rel)),
                # the adults-only guard, with the cast characters' own projects (pipeline.cast_loader)
                "generation_block": lambda p: generation_block(p, pipeline.cast_loader(p)),
                "adult_warnings": lambda p: adult_warnings(p, pipeline.cast_loader(p)),
                "shot_axes": lambda p: {a: v for a, v in kind_of(p).axes(p).items() if len(v) > 1},
                "fit_card": plan_check.card, "fit_notes": fit_notes, "check_waits": check_waits,
                "ref_legend": ref_legend, "cast_people": cast_people, "portrait_files": portrait_files,
                "earlier_people": earlier_people, "viewer_phrase": viewer_phrase,
                "is_interaction": lambda p: p.kind == "concept" and is_interaction(p),
                "subject_word": lambda p: p.bible.concept_type if p.kind == "concept" else "character",
                "design_there": lambda name: pipeline.designer.store.file(name).is_file(),
                "steps": steps_for(ctx.get("p")), "stage_page": stage_pages(ctx.get("p"))}
        return templates.TemplateResponse(request, name, base | ctx)

    def asset(filename: str) -> str:
        """Static URL versioned by the file's mtime: a changed app.css/app.js is fetched again instead of a
        stale cached copy being used (a stale app.css once stretched every thumbnail vertically)."""
        try:
            version = int((HERE / "static" / filename).stat().st_mtime)
        except OSError:
            version = 0
        return f"/static/{filename}?v={version}"

    def img_size(name: str, rel: str | None):
        """(width, height) of a project image, for <img width height>: the browser reserves the space before a
        lazy image loads, so pages do not shift and a restored scroll position stays accurate."""
        try:
            path = store.path(name, rel)
            return _image_size(str(path), path.stat().st_mtime)
        except (OSError, ValueError, TypeError):
            return None

    def go(url: str) -> RedirectResponse:
        return RedirectResponse(url, status_code=303)

    def load(name: str):
        try:
            return store.load(name)
        except (FileNotFoundError, ValueError):
            raise HTTPException(404, "no such project")

    @app.get("/")
    def index(request: Request):
        labels = dict(STEPS + TRANSLATE_STEPS)
        cards = []
        for n in store.names():
            try:
                p = store.load(n)
            except (OSError, ValueError):  # a broken or locked project must not take the index page down
                cards.append({"name": n, "stage": "unreadable", "image": None, "kind": None, "rating": "safe"})
                continue
            stage = "Done" if p.stage == Stage.DONE else labels[stage_pages(p)[p.stage]]
            kind = p.bible.concept_type if p.kind == "concept" else "character"
            try:
                ready = (p.lora is not None and p.lora.backend in BACKENDS and BACKENDS[p.lora.backend].regions
                         and pipeline.chosen_lora(n, p)[1] is None)  # the badge means: usable in a scene
            except (OSError, ValueError):
                ready = False
            image = p.inputs()[0] or next((s.approved_path() for s in p.shots if s.imported), "")
            if p.source_lora is not None:  # no input image: an approved one, before that a probe image
                image = (next((r for s in p.shots if not s.rejected and (r := s.approved_path())), "")
                         or next((c.path for c in p.source_lora.probe if c.strength and c.path), ""))
            cards.append({"name": n, "stage": stage, "image": image, "kind": kind, "rating": p.rating,
                          "adult": p.rating in ADULT_ONLY, "lora": ready, "translated": p.source_lora is not None})
        return render(request, "index.html", projects=cards)

    @app.post("/projects")
    async def create_project(name: str = Form(...), kind: str = Form("character"), rating: str = Form("safe"),
                             source: str = Form("illustration"), image: list[UploadFile] = File(...)):
        if rating not in RATINGS:
            raise HTTPException(400, f"unknown rating {rating!r}")
        if source not in ("illustration", "import"):
            raise HTTPException(400, f"unknown source {source!r}")
        image = [f for f in image if f.filename]  # an empty file field still sends a part
        if source == "import":
            return await create_import(name, kind, rating, image)
        limit = 1 if kind == "character" else MAX_REFERENCES
        if not image or len(image) > limit:  # before reading: nothing is held in memory for a refused upload
            raise HTTPException(400, f"a {kind} project takes {'one image' if limit == 1 else f'1-{limit} images'}")
        files = [(f.filename, await f.read()) for f in image]
        try:
            if kind == "character":
                if len(files) != 1:
                    raise ValueError("a character project takes exactly one illustration")
                store.create(name, *files[0])
            elif kind in ("outfit", "action"):
                store.create_concept(name, kind, files)
            else:
                raise ValueError(f"unknown project kind {kind!r}")
        except FileExistsError:
            raise HTTPException(409, "a project with that name already exists")
        except ValueError as e:
            raise HTTPException(400, str(e))
        if rating != "safe":  # before the analysis is queued: nothing reads the project in between
            store.update(name, lambda p: setattr(p, "rating", rating))
        worker.submit(f"{name}: analyze", pipeline.analyze, name)
        return go(f"/p/{name}/bible")

    async def create_import(name: str, kind: str, rating: str, image: list[UploadFile]):
        """A project from existing images (design 2026-12-09): read by the tagger, references picked, analyzed."""
        if not image or len(image) > MAX_IMPORT:
            raise HTTPException(400, f"an imported dataset takes 1-{MAX_IMPORT} images per upload")
        files = [(f.filename, f.file) for f in image]  # read one at a time in the store, never all at once
        try:
            _, skipped = await run_in_threadpool(store.create_import, name, kind, files, rating)
        except FileExistsError:
            raise HTTPException(409, "a project with that name already exists")
        except ValueError as e:
            raise HTTPException(400, str(e))
        if skipped:  # the bible page lists them (Project.import_skipped)
            log.info("import %s skipped %s", name, "; ".join(skipped))
        worker.submit(f"{name}: read imported images", pipeline.tag_imports, name)
        worker.submit(f"{name}: analyze", pipeline.analyze, name)
        return go(f"/p/{name}/bible")

    @app.get("/p/{name}")
    def project_home(name: str):
        p = load(name)
        if p.plans_by_topup and p.stage == Stage.REVIEW:  # its hub: the meter, top up, train
            return go(f"/p/{name}/dataset")
        return go(f"/p/{name}/{stage_pages(p)[p.stage]}")

    @app.get("/files/{name}/{rel:path}")
    def files(name: str, rel: str):
        try:
            path = store.path(name, rel)
        except ValueError:
            raise HTTPException(404)
        if not path.is_file():
            raise HTTPException(404)
        return FileResponse(path)

    @app.get("/status")
    def status(request: Request):
        return render(request, "_status.html", online=comfy.ping(), current=worker.current,
                      pending=worker.pending(), last_error=worker.last_error, problems=problems)

    # Stage routes are registered by the functions below (Tasks 17-21).
    ctx = dict(app=app, store=store, pipeline=pipeline, worker=worker, render=render, go=go, load=load)
    for register in _REGISTRARS:
        register(**ctx)
    return app


@lru_cache(maxsize=8192)
def _image_size(path: str, mtime: float) -> tuple[int, int]:
    with Image.open(path) as im:  # reads the header only
        return im.size


_REGISTRARS: list = []


def registrar(fn):
    _REGISTRARS.append(fn)
    return fn

from . import routes_bible  # noqa: E402,F401  (registers routes)
from . import routes_sheet  # noqa: E402,F401
from . import routes_shots  # noqa: E402,F401
from . import routes_review  # noqa: E402,F401
from . import routes_captions  # noqa: E402,F401
from . import routes_lora  # noqa: E402,F401
from . import routes_queue  # noqa: E402,F401
from . import routes_delete  # noqa: E402,F401
from . import routes_scenes  # noqa: E402,F401
from . import routes_dataset  # noqa: E402,F401
from . import routes_fit  # noqa: E402,F401
from . import routes_translate  # noqa: E402,F401
from . import routes_corrections  # noqa: E402,F401
from . import routes_knowledge  # noqa: E402,F401
from . import routes_civitai  # noqa: E402,F401
from . import routes_catalog  # noqa: E402,F401
from . import routes_designer  # noqa: E402,F401
