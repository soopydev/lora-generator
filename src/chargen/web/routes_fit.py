"""The "Does this plan suit the LoRA?" card (design 2026-12-14-plan-check): check with the AI, set the values."""
from fastapi import HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from ..pipeline import PipelineError
from .app import registrar
from .routes_dataset import train_if_full

CHOICES = ("normal", "rarely", "never")


@registrar
def register(app, store, pipeline, worker, render, go, load):
    def where(p) -> str:
        """The page with the card: top-ups plan on the Dataset page, everything else has a shot list."""
        return "dataset" if p.plans_by_topup else "shots"

    async def back(request: Request, name: str, fn):
        """Run fn and go to the card; a refusal shows the page again with its reason and what was set."""
        p = load(name)
        try:
            await run_in_threadpool(fn)
        except PipelineError as e:
            chosen = switches(await request.form())
            ctx = {"fit_error": str(e), "fit_chosen": chosen}
            response = await run_in_threadpool(app.state.card_pages[where(p)], request, name, **ctx)
            response.status_code = 400
            return response
        return go(f"/p/{name}/{where(p)}#plan-fit")

    # before waiting renders: about a minute, on the model they load anyway (tests' workers have only submit)
    submit = getattr(worker, "submit_next", worker.submit)

    def switches(form) -> dict[str, dict[str, str]]:
        out: dict[str, dict[str, str]] = {}
        for key, choice in form.items():
            kind, _, rest = key.partition(":")
            axis, sep, value = rest.partition(":")
            if kind == "fit" and sep:
                if choice not in CHOICES:
                    raise HTTPException(400, f"choose one of: {', '.join(CHOICES)}")
                out.setdefault(axis, {})[value] = str(choice)
        return out

    @app.post("/p/{name}/fit/check")
    async def fit_check(request: Request, name: str):
        text = str((await request.form()).get("teaches", ""))

        def start():
            pipeline.start_plan_check(name, text)
            submit(f"{name}: check the plan", pipeline.ask_plan_check, name)
        return await back(request, name, start)

    @app.post("/p/{name}/fit/again")
    async def fit_again(request: Request, name: str):
        def start():
            pipeline.requeue_plan_check(name)
            submit(f"{name}: check the plan", pipeline.ask_plan_check, name)
        return await back(request, name, start)

    @app.post("/p/{name}/fit/apply")
    async def fit_apply(request: Request, name: str):
        load(name)
        values = switches(await request.form())
        changed: list[str] = []

        def apply():
            changed.extend(pipeline.apply_plan_fit(name, values))
            train_if_full(pipeline, worker, name)  # a coverage rule nothing can fill any more no longer counts
        response = await back(request, name, apply)
        if response.status_code == 303:
            return go(f"/p/{name}/{where(load(name))}?replanned={len(changed)}#plan-fit")
        return response
