"""Scenes: 2-3 projects' chosen MOSS-Image LoRAs in one image, each inside its person's box (scenes.py)."""
import re
import time

from fastapi import Form, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import ValidationError

from .. import backends
from ..pipeline import AdultsOnlyError, PipelineError
from ..rating import RATINGS
from ..scenes import PRESETS, Box, Scene, SceneLora, SceneObject, SceneSlot, apply_preset, box_problems
from .app import registrar

SIZES = ("1344x896", "896x1344", "1024x1024")
ACTIONS = {"save", "render", "preset", "add_object"}  # and "remove_object:<i>"
FILE_RE = re.compile(r"[a-z0-9]+\.png")
STOP_WAIT = 15.0


class FormError(Exception):
    """A field of the editor form that cannot be used: the page is shown again with the message (400)."""


def _clean(text) -> str:
    return " ".join(str(text or "").split())


def _size(text, field: str) -> tuple[int, int]:
    if str(text) not in SIZES:
        raise FormError(f"{field} must be one of {', '.join(SIZES)}")
    w, h = (int(v) for v in str(text).split("x"))
    return w, h


def _box(text, field: str) -> Box:
    try:
        x0, y0, x1, y1 = (int(round(float(v))) for v in str(text).split(","))
        return Box(x0=x0, y0=y0, x1=x1, y1=y1)
    except (TypeError, ValueError, OverflowError):
        raise FormError(f"{field}: a box is x0,y0,x1,y1 in pixels with x1 > x0 and y1 > y0")


def _field(loc: tuple) -> str:
    """A pydantic error location as the editor names the field."""
    if loc and loc[0] == "slots" and len(loc) > 1:
        return f"person {loc[1] + 1}'s strength" if "loras" in loc else f"person {loc[1] + 1}"
    if loc and loc[0] == "objects" and len(loc) > 1:
        return f"object {loc[1] + 1}"
    return {"count": "images"}.get(str(loc[0]), str(loc[0])) if loc else "form"


def _scale(b: Box, sx: float, sy: float) -> Box:
    return Box(x0=round(b.x0 * sx), y0=round(b.y0 * sy), x1=max(round(b.x1 * sx), round(b.x0 * sx) + 1),
               y1=max(round(b.y1 * sy), round(b.y0 * sy) + 1))


def parse_scene(old: Scene, form) -> Scene:
    """The posted editor form as a new Scene (images kept); FormError naming the field when invalid. The number of
    people only changes with a preset, objects with add/remove. Boxes are scaled from the size they were drawn at
    (box_size: a refused form is shown at its new size, and a stale page may show an older one)."""
    w, h = _size(form.get("size") or f"{old.width}x{old.height}", "size")
    dw, dh = _size(form.get("box_size") or f"{old.width}x{old.height}", "box_size")
    sx, sy = w / dw, h / dh

    def strength(field: str):
        raw = str(form.get(field) or "").strip()
        if not raw:
            return None
        try:
            return float(raw)
        except ValueError:
            raise FormError(f"{field}: a number from 0 to 2, or empty for the chosen epoch's strength")

    slots = []
    for i, old_slot in enumerate(old.slots):
        loras = []
        for k in (0, 1):
            project = str(form.get(f"slot{i}_project{k}") or "").strip()
            if project:
                loras.append({"project": project, "strength": strength(f"slot{i}_strength{k}")})
        box = _box(form.get(f"slot{i}_box", f"{old_slot.box.x0},{old_slot.box.y0},{old_slot.box.x1},{old_slot.box.y1}"),
                   f"person {i + 1}'s box")
        slots.append({"loras": loras, "caption": _clean(form.get(f"slot{i}_caption", old_slot.caption)),
                      "box": _scale(box, sx, sy).model_dump()})
    objects = []
    for i, old_obj in enumerate(old.objects):
        box = _box(form.get(f"obj{i}_box", f"{old_obj.box.x0},{old_obj.box.y0},{old_obj.box.x1},{old_obj.box.y1}"),
                   f"object {i + 1}'s box")
        objects.append({"caption": _clean(form.get(f"obj{i}_caption", old_obj.caption)) or "an object",
                        "box": _scale(box, sx, sy).model_dump()})
    data = old.model_dump() | {
        "prompt": _clean(form.get("prompt", old.prompt)), "negative": _clean(form.get("negative", old.negative)),
        "width": w, "height": h, "model": str(form.get("model", old.model) or "").strip(),
        "seed": form.get("seed", old.seed), "count": form.get("count", old.count),
        "rating": form.get("rating", old.rating), "slots": slots, "objects": objects}
    try:
        return Scene.model_validate(data)
    except ValidationError as e:
        err = e.errors()[0]
        raise FormError(f"{_field(tuple(err['loc']))}: {err['msg']}")


def cancel_and_wait(worker, key: str, what: str) -> None:
    """Before something is deleted: its waiting jobs are cancelled and the running one has stopped, or 409."""
    worker.cancel_project(key)
    deadline = time.monotonic() + STOP_WAIT
    while (job := worker.running_job()) is not None and (job.project or "").casefold() == key.casefold():
        if time.monotonic() > deadline:
            raise HTTPException(409, f"an image of this {what} is still stopping: try again in a moment")
        time.sleep(0.1)


@registrar
def register(app, store, pipeline, worker, render, go, load):
    scenes = pipeline.scenes

    def load_scene(name: str) -> Scene:
        try:
            return scenes.load(name)
        except (FileNotFoundError, ValueError):
            raise HTTPException(404, "no such scene")

    def ready_projects() -> list[dict]:
        """Projects whose chosen epoch a scene can use: a MOSS-Image LoRA with its file."""
        out = []
        for n in store.names():
            try:
                p = store.load(n)
                if p.lora is None or not (b := backends.BACKENDS.get(p.lora.backend)) or not b.regions:
                    continue
                if pipeline.chosen_lora(n, p)[1] is None:
                    out.append({"name": n, "kind": p.bible.concept_type if p.kind == "concept" else "character",
                                "trigger": p.lora.trigger, "strength": p.lora.strength})
            except (OSError, ValueError):
                continue
        return out

    def editor(request: Request, s: Scene, error: str | None = None, status: int = 200, unsaved: bool = False):
        """unsaved: s is a refused form, not the stored scene (whose render problems would not match it). The 3 s
        poll of #live (HX-Request) skips the project list: it only shows the images."""
        errors, warnings = box_problems(s)
        current_key = problem = None
        if not unsaved:
            try:
                plan = pipeline.scene_plan(s.name)
                current_key, warnings = plan.key, list(dict.fromkeys(warnings + plan.warnings))
            except (PipelineError, OSError, ValueError) as e:  # AdultsOnlyError included: shown, not raised
                problem = str(e)
        poll = request.headers.get("HX-Request") == "true"
        response = render(request, "scene.html", s=s, ready=[] if poll else ready_projects(), errors=errors,
                          warnings=warnings,
                          problem=problem, current_key=current_key, presets=PRESETS, sizes=SIZES, ratings=RATINGS,
                          models=pipeline.render_models().get("moss", []), busy=s.busy(), error=error,
                          images=sorted(s.images, key=lambda i: i.seed), crumb=(s.name, f"/scenes/{s.name}"))
        response.status_code = status
        return response

    def submit(name: str, ids: list[str]) -> None:
        for iid in ids:
            worker.submit(f"scene:{name}: image {iid}", pipeline.render_scene_image, f"scene:{name}", iid)

    @app.get("/scenes")
    def scenes_page(request: Request):
        cards = []
        for n in scenes.names():
            try:
                s = scenes.load(n)
            except (OSError, ValueError):
                cards.append({"name": n, "label": "unreadable", "people": 0, "image": None})
                continue
            done = next((i for i in sorted(s.images, key=lambda i: i.seed) if i.status == "done" and i.path), None)
            cards.append({"name": n, "label": PRESETS[s.preset].label if s.preset in PRESETS else s.preset,
                          "people": len(s.slots), "image": done.path if done else None})
        return render(request, "scenes.html", scenes=cards, presets=PRESETS, ready=ready_projects())

    @app.post("/scenes")
    def scene_create(name: str = Form(...), preset: str = Form("table")):
        name = name.strip()
        try:
            path = scenes.file(name)
        except ValueError as e:
            raise HTTPException(400, str(e))
        if preset not in PRESETS:
            raise HTTPException(400, f"no preset {preset}")
        with scenes.lock(name):
            if path.exists() or any(n.casefold() == name.casefold() for n in scenes.names()):
                raise HTTPException(409, f"a scene named {name} exists")
            scenes.save(apply_preset(Scene(name=name), preset))
        return go(f"/scenes/{name}")

    @app.get("/scenes/{name}")
    def scene_page(request: Request, name: str):
        return editor(request, load_scene(name))

    @app.post("/scenes/{name}")
    async def scene_post(request: Request, name: str):
        form = await request.form()
        return await run_in_threadpool(post_scene, request, name, form)  # loads projects, reads files

    def post_scene(request: Request, name: str, form):
        old = load_scene(name)
        name = old.name  # the stored spelling: job keys, redirects (the URL may differ in case on Windows)
        action = str(form.get("action", "save"))
        if action not in ACTIONS and not re.fullmatch(r"remove_object:\d+", action):
            raise HTTPException(400, "unknown action")
        try:
            new = parse_scene(old, form)
            if action == "preset":
                preset = str(form.get("preset", ""))
                if preset not in PRESETS:
                    raise FormError(f"no preset {preset}")
                new = apply_preset(new, preset)
            elif action == "add_object":
                if len(new.objects) >= 4:
                    raise FormError("at most 4 objects")
                w, h = new.width, new.height
                new.objects.append(SceneObject(caption="an object", box=Box(x0=w * 3 // 8, y0=h * 5 // 8,
                                                                            x1=w * 5 // 8, y1=h * 7 // 8)))
            elif action.startswith("remove_object:"):
                i = int(action.split(":")[1])
                if i < len(new.objects):
                    del new.objects[i]
        except FormError as e:
            return editor(request, old, error=f"Not saved: {e}", status=400)
        errors, _ = box_problems(new)
        if errors and action != "preset":  # shown with the unsaved values, so they can be fixed
            return editor(request, new, error="Not saved: fix the boxes first (the values below are not stored yet)",
                          status=400, unsaved=True)

        def store_it(s: Scene):  # images may have changed meanwhile (a render finished): keep the stored ones
            for field in Scene.model_fields:
                if field not in ("name", "images"):
                    setattr(s, field, getattr(new, field))
        try:
            scenes.update(name, store_it)
            if action == "render":
                try:
                    ids = pipeline.queue_scene(name)
                except AdultsOnlyError:
                    raise
                except PipelineError as e:
                    return editor(request, load_scene(name), error=str(e))
                submit(name, ids)
        except FileNotFoundError:  # deleted meanwhile
            raise HTTPException(404, "no such scene")
        return go(f"/scenes/{name}")

    @app.post("/scenes/{name}/images/{iid}/retry")
    def scene_retry(name: str, iid: str):
        name = load_scene(name).name
        try:
            key = pipeline.scene_plan(name).key
        except AdultsOnlyError:
            raise
        except FileNotFoundError:
            raise HTTPException(404, "no such scene")
        except PipelineError as e:
            raise HTTPException(409, str(e))

        def apply(s: Scene):
            img = s.image(iid)
            if img is None or img.status != "failed":
                return False
            img.status, img.error, img.job_id, img.key = "queued", None, None, key
            return True
        try:
            retried = scenes.update(name, apply)
        except FileNotFoundError:
            raise HTTPException(404, "no such scene")
        if retried:
            submit(name, [iid])
        return go(f"/scenes/{name}")

    @app.post("/scenes/{name}/delete")
    def scene_delete(name: str, confirm: str = Form("")):
        """Also for a scene file that cannot be read (it cannot be opened, so this is the only way to remove it)."""
        try:
            if not scenes.file(name).exists():
                raise HTTPException(404, "no such scene")
        except ValueError:
            raise HTTPException(404, "no such scene")
        try:
            name = scenes.load(name).name
        except (OSError, ValueError):
            pass
        if confirm.strip() != name:
            raise HTTPException(400, "type the scene's name to delete it")
        cancel_and_wait(worker, f"scene:{name}", "scene")
        scenes.delete(name)
        return go("/scenes")

    @app.get("/scene-files/{name}/{file}")
    def scene_file(name: str, file: str):
        if not FILE_RE.fullmatch(file):
            raise HTTPException(404)
        try:
            path = scenes.image_dir(name) / file
        except ValueError:
            raise HTTPException(404)
        if not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, headers={"Cache-Control": "no-cache"})
