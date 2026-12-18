"""The queue page: the running job and the pending ones, each of which can be cancelled (Worker.cancel*)."""
from fastapi import Request

from ..designer import KEY
from ..lora_catalog import SORT_KEY
from .app import registrar


def queue_groups(worker) -> list[tuple[str | None, list]]:
    """Pending jobs grouped by project, groups in the order their first job runs."""
    groups: dict[str | None, list] = {}
    for job in worker.jobs():
        groups.setdefault(job.project, []).append(job)
    return list(groups.items())


def without_project(label: str, project: str | None) -> str:
    """'hero: shot s1' -> 'shot s1' under the hero heading; 'waiting for ComfyUI (hero: x)' -> '... (x)'."""
    if not project:
        return label
    return label.replace(f"{project}: ", "", 1)


def job_href(project: str) -> str:
    """Where a queue group links: a scene's page for "scene:<name>" jobs, the catalog or a design for theirs, else the project's."""
    if project == SORT_KEY:
        return "/designer/loras"
    if project.startswith(KEY):
        return f"/designer/{project.removeprefix(KEY)}"
    return f"/scenes/{project.removeprefix('scene:')}" if project.startswith("scene:") else f"/p/{project}"


@registrar
def register(app, store, pipeline, worker, render, go, load):
    def ctx() -> dict:
        jobs = worker.jobs()
        return {"running": worker.current_job, "running_text": worker.current, "groups": queue_groups(worker),
                "total": len(jobs), "without_project": without_project, "job_href": job_href}

    @app.get("/queue")
    def queue_page(request: Request):
        return render(request, "queue.html", **ctx())

    @app.get("/queue/list")
    def queue_list(request: Request):
        return render(request, "_queue_list.html", **ctx())

    @app.post("/queue/cancel/{job_id}")
    def cancel_job(job_id: int):
        worker.cancel(job_id)  # already finished or cancelled: nothing to do
        return go("/queue")

    @app.post("/queue/cancel-project/{name}")
    def cancel_project(name: str):
        worker.cancel_project(name)
        return go("/queue")

    @app.post("/queue/cancel-all")
    def cancel_all():
        worker.cancel_all()
        return go("/queue")
