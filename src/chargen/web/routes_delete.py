"""Deleting a project: stop its jobs, then remove its folder and its LoRA links in ComfyUI. Works for a project whose
project.json cannot be read (those cannot be opened, and are the likeliest to need deleting)."""
import logging
import time

from fastapi import Form, HTTPException, Request

from ..designer import KEY
from ..lora_catalog import entry_id
from ..lora_grid import unlink_project_loras
from .app import registrar

log = logging.getLogger("chargen.web")
STOP_WAIT = 15.0  # seconds to wait for the project's running job to stop


def _same(a: str | None, b: str) -> bool:
    return a is not None and a.casefold() == b.casefold()  # project names are case-insensitive on Windows


@registrar
def register(app, store, pipeline, worker, render, go, load):
    def folder(name: str):
        try:
            d = store.dir(name)
        except ValueError:
            raise HTTPException(404, "no such project")
        if not d.is_dir():
            raise HTTPException(404, "no such project")
        return d

    def scenes_using(name: str) -> list[str]:
        """Scenes with a person using this project's LoRA (they cannot render until it is replaced)."""
        users = []
        for scene in pipeline.scenes.names():
            try:
                s = pipeline.scenes.load(scene)
            except (OSError, ValueError):
                continue
            if any(_same(sl.project, name) for slot in s.slots for sl in slot.loras):
                users.append(scene)
        return users

    def designs_using(name: str) -> list[str]:
        """Character designs with this project's LoRA (they are drawn without it from then on)."""
        designs, file, users = pipeline.designer.store, f"project:{name}", []
        for design in designs.names():
            try:
                d = designs.load(design)
            except (OSError, ValueError):
                continue
            if any(_same(x.file, file) for x in [*d.loras, *(x for i in d.images if i.status == "queued" for x in i.loras)]):
                users.append(design)
        return users

    def users_of(name: str) -> tuple[list[str], list[str], list[str]]:
        """(scenes, designs, the keys of their jobs)."""
        scenes, designs = scenes_using(name), designs_using(name)
        return scenes, designs, [*(f"scene:{s}" for s in scenes), *(f"{KEY}{d}" for d in designs)]

    def its_test(job, name: str) -> bool:
        """A test of the project's LoRA (catalog jobs are keyed by the catalog)."""
        return job.fn == pipeline.designer.test_lora and any(job.args[1] == entry_id(f"project:{n}") for n in store.names() if _same(n, name))

    def running_here(name: str, keys: list[str]) -> bool:
        # a job still waiting for ComfyUI never runs once cancelled
        return any(job is not None and (_same(job.project, name) or any(_same(job.project, k) for k in keys) or its_test(job, name))
                   for job in (worker.running_job(), app.state.uploads.running_job()))

    def cast_in(name: str) -> list[str]:
        """Concept projects that cast this character (their shots fall back to the cast snapshot or fail)."""
        users = []
        for other in store.names():
            if _same(other, name):
                continue
            try:
                p = store.load(other)
            except (OSError, ValueError):
                continue
            if p.kind == "concept" and any(_same(s.character, name) for s in p.bible.cast_slots()):
                users.append(other)
        return users

    @app.get("/p/{name}/delete")
    def delete_page(request: Request, name: str):
        d = folder(name)
        scenes, designs, keys = users_of(name)
        try:
            p = store.load(name)
        except (OSError, ValueError):
            p = None
        shots = d / "shots"
        workers = list(dict.fromkeys([worker, app.state.uploads]))  # uploads may be the same one
        pending = [j for w in workers for j in w.jobs()]
        info = {
            "images": sum(1 for f in shots.iterdir() if f.suffix == ".png") if shots.is_dir() else 0,
            "dataset": (d / "dataset" / "dataset.toml").is_file(),
            "loras": len(list((d / "lora").glob("*.safetensors"))) if (d / "lora").is_dir() else 0,
            "queued": sum(1 for j in pending if _same(j.project, name)
                          or any(_same(j.project, k) for k in keys)),
            "running": next((w.current for w in workers if (cur := w.current_job) is not None
                             and _same(cur.project, name)), None),
        }
        return render(request, "delete.html", pname=name, project=p, info=info, cast_users=cast_in(name),
                      scene_users=scenes, design_users=designs)

    @app.post("/p/{name}/delete")
    def delete_project(name: str, confirm: str = Form("")):
        folder(name)
        if confirm.strip() != name:
            raise HTTPException(400, "type the project's name to delete it")
        worker.cancel_project(name)  # queued jobs dropped, the running one stopped
        if app.state.uploads is not worker:
            app.state.uploads.cancel_project(name)
        keys = users_of(name)[2]
        for key in keys:  # their images would fail, or lack the LoRA, once it is gone
            worker.cancel_project(key)
        for job in [j for j in (worker.current_job, *worker.jobs()) if j is not None and its_test(j, name)]:
            worker.cancel(job.id)
        deadline = time.monotonic() + STOP_WAIT
        while running_here(name, keys):
            if time.monotonic() > deadline:
                raise HTTPException(409, "a job of this project is still stopping: try again in a moment")
            time.sleep(0.1)
        try:
            store.delete(name)
        except FileNotFoundError:
            raise HTTPException(404, "no such project")
        except PermissionError as e:
            raise HTTPException(409, f"a file of the project is in use, nothing was deleted: {e}")
        tests = pipeline.catalog.tests  # a new project of that name must not show them
        tests.forget([f for f in tests.saved().tests if f.startswith("project:") and _same(f.removeprefix("project:"), name)])
        try:
            unlink_project_loras(pipeline.comfy.folder_paths().get("loras", []), name)
        except Exception:  # ComfyUI offline: the links (or copies, on another drive) stay behind
            log.warning("could not remove the LoRA links of deleted project %s: delete loras/chargen/%s in ComfyUI's "
                        "loras folder by hand", name, name, exc_info=True)
        return go("/")
