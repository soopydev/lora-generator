"""Cancelling worker jobs: Pipeline.cancelled records the cancel in the project, stop_job / resume_jobs."""
from chargen.models import GridCell, Stage, TrainRun
from chargen.worker import Job


def job(fn, *args) -> Job:
    return Job(id=1, label="x", fn=fn, args=args, project=args[0] if args else None)


def test_cancelled_panel_and_shot_candidates_fail_with_cancelled(pipeline, store, project):
    (cid,) = pipeline.queue_candidates(project, ("panel", "front"), 1)
    pipeline.cancelled(job(pipeline.render_panel, project, "front", cid))
    c = store.load(project).panel("front").candidate(cid)
    assert (c.status, c.error) == ("failed", "cancelled")


def test_cancel_leaves_a_finished_candidate_alone(pipeline, store, project):
    (cid,) = pipeline.queue_candidates(project, ("panel", "front"), 1)
    pipeline.render_panel(project, "front", cid)
    pipeline.cancelled(job(pipeline.render_panel, project, "front", cid))
    assert store.load(project).panel("front").candidate(cid).status == "done"


def test_cancelled_shot(pipeline, store, project):
    from chargen.models import Shot
    store.update(project, lambda p: p.shots.append(Shot(id="s1", framing="a", angle="b", pose="c", expression="d",
                                                        background="e")))
    (cid,) = pipeline.queue_candidates(project, ("shot", "s1"), 1)
    pipeline.cancelled(job(pipeline.render_shot, project, "s1", cid))
    assert store.load(project).shot("s1").candidate(cid).error == "cancelled"


def test_cancelled_caption_clears_the_flag(pipeline, store, project):
    from chargen.models import Shot

    def add(p):
        p.shots.append(Shot(id="s1", framing="a", angle="b", pose="c", expression="d", background="e",
                            caption_queued=True))
    store.update(project, add)
    pipeline.cancelled(job(pipeline.caption_shot, project, "s1"))
    s = store.load(project).shot("s1")
    assert s.caption_queued is False and s.caption_error is None


def test_cancelled_analyze_offers_a_retry(pipeline, store, project):
    pipeline.cancelled(job(pipeline.analyze, project))
    assert store.load(project).analyze_error == "cancelled - analyze again"
    pipeline.analyze(project)  # a later analysis clears it
    p = store.load(project)
    assert p.stage is Stage.BIBLE and p.analyze_error is None
    pipeline.cancelled(job(pipeline.analyze, project))  # a duplicate analyze of a project past NEW: nothing to say
    assert store.load(project).analyze_error is None


def test_cancelled_test_cell_and_training(pipeline, store, project):
    def add(p):
        p.grid.cells.append(GridCell(id="c1", seed=1, prompt=0, epoch="final", run_id="r", text="t", model="m",
                                     strength=1.0))
        p.training = TrainRun(id="run1", status="queued")
    store.update(project, add)
    pipeline.cancelled(job(pipeline.render_test_cell, project, "c1"))
    pipeline.cancelled(job(pipeline.train, project, "other-run"))  # an older run's job: not the current one
    p = store.load(project)
    assert (p.grid.cell("c1").status, p.grid.cell("c1").error) == ("failed", "cancelled")
    assert p.training.status == "queued"
    pipeline.cancelled(job(pipeline.train, project, "run1"))
    assert store.load(project).training.status == "cancelled"


def test_cancelled_job_of_a_deleted_project_is_ignored(pipeline, store):
    pipeline.cancelled(job(pipeline.render_panel, "gone", "front", "c1"))
    pipeline.cancelled(job(pipeline.render_portraits, "gone", ["s1"]))
    pipeline.cancelled(job(lambda: None))


def test_stop_and_resume(pipeline, fake_comfy, monkeypatch, project):
    from chargen import training
    killed = []
    monkeypatch.setattr(training, "cancel", killed.append)
    pipeline.stop_job(job(pipeline.render_panel, project, "front", "c1"))
    assert fake_comfy.stopped() and killed == []
    pipeline.resume_jobs()
    assert not fake_comfy.stopped()
    pipeline.stop_job(job(pipeline.train, project, "run1"))
    assert killed == [project]
