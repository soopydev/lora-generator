import re

from fastapi import HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from ..captions import normalize_trigger
from ..export import ExportError, dataset_items, export_dataset
from ..models import Stage
from ..tags import normalize, split_tags
from .app import registrar

BULK_OPS = {"add", "remove", "replace"}


class CaptionsBusy(Exception):
    pass


def _word(text: str) -> re.Pattern:
    return re.compile(rf"(?<!\w){re.escape(text)}(?!\w)")


@registrar
def register(app, store, pipeline, worker, render, go, load):
    def need_shot(name: str, sid: str):
        shot = next((s for s in load(name).shots if s.id == sid), None)  # load(): 404 for unknown projects
        if shot is None:
            raise HTTPException(404, "no such shot")
        return shot

    def write(name: str, apply) -> None:
        try:
            store.update(name, apply)
        except KeyError:
            raise HTTPException(404, "no such shot")
        except CaptionsBusy:
            raise HTTPException(409, "captions are still being generated; edit them when they are done")

    def page(request: Request, name: str, message: str | None = None, error: str | None = None):
        p = load(name)
        items = dataset_items(p)
        fmt = p.options.caption_format
        trigger = normalize_trigger(p.bible.trigger)
        has = lambda text: bool(re.search(rf"(?<!\w){re.escape(trigger)}(?!\w)", text, re.IGNORECASE))
        need_tags, need_nl = fmt in ("multi", "tags", "single"), fmt in ("multi", "nl", "single")
        # with no trigger at all the page shows one warning instead of flagging every item
        missing = set() if not trigger else {
            s.id for s in items if (need_tags and not has(s.tags_caption)) or (need_nl and not has(s.nl_caption))}
        busy = any(s.caption_queued for s in items)  # this project's caption jobs, not the worker in general
        return render(request, "captions.html", p=p, items=items, missing=missing, busy=busy, message=message, error=error)

    @app.get("/p/{name}/captions")
    def captions_page(request: Request, name: str):
        return page(request, name)

    @app.post("/p/{name}/captions/bulk")
    async def captions_bulk(request: Request, name: str):
        load(name)
        form = await request.form()
        op, value, repl = str(form.get("op")), str(form.get("value", "")).strip(), str(form.get("replacement", ""))
        if op not in BULK_OPS:
            raise HTTPException(400, f"unknown operation {op!r}")
        tag = normalize(value)  # "Long_Hair" is the tag "long hair"
        if not tag:
            raise HTTPException(400, "enter a tag or text")

        def apply(p):
            items = dataset_items(p)
            if any(s.caption_queued for s in items):  # a pending caption job would overwrite the edit
                raise CaptionsBusy
            for s in items:
                tags = split_tags(s.tags_caption)
                if op == "add" and tag not in tags:
                    tags.append(tag)
                elif op == "remove":
                    tags = [t for t in tags if t != tag]
                elif op == "replace":
                    # whole tags and whole words only: "bow" must not touch "bowtie", nor "her" the trigger "herochr"
                    tags = split_tags(", ".join(repl if t == tag else t for t in tags))
                    s.nl_caption = _word(value).sub(lambda _: repl, s.nl_caption)
                s.tags_caption = ", ".join(tags)
        await run_in_threadpool(write, name, apply)
        return go(f"/p/{name}/captions")

    @app.post("/p/{name}/captions/{sid}/redo")
    def captions_redo(name: str, sid: str):
        need_shot(name, sid)
        for shot_id in pipeline.queue_captions(name, sid, only_missing=False):
            worker.submit(f"{name}: caption {shot_id}", pipeline.caption_shot, name, shot_id)
        return go(f"/p/{name}/captions")

    @app.post("/p/{name}/captions/{sid}")
    async def captions_save(request: Request, name: str, sid: str):
        need_shot(name, sid)
        form = await request.form()

        def apply(p):
            s = p.shot(sid)
            if s.caption_queued:
                raise CaptionsBusy
            s.tags_caption = ", ".join(split_tags(str(form.get("tags_caption", ""))))
            s.nl_caption = " ".join(str(form.get("nl_caption", "")).split())
        await run_in_threadpool(write, name, apply)
        return go(f"/p/{name}/captions")

    @app.post("/p/{name}/export")
    def export(request: Request, name: str):
        if load(name).training.active():  # export replaces dataset/, which the training reads
            return page(request, name, error="export refused: a training is queued or running on the current dataset")
        try:
            out = export_dataset(store, name)
        except (ExportError, OSError) as e:  # OSError: a missing/corrupt image, a locked file, a full disk
            return page(request, name, error=f"export failed: {e}")
        store.update(name, lambda p: setattr(p, "stage", Stage.DONE))
        return page(request, name, message=f"Exported to {out} (images/, dataset.toml, train_example.bat)")
