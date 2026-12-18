from chargen.spike import run_spike
from tests.conftest import png_bytes


def test_spike_produces_dataset(tmp_path, store, pipeline):
    src = tmp_path / "char.png"
    src.write_bytes(png_bytes((800, 1200)))
    out = run_spike(store, pipeline, src, "spike", shots=3, log=lambda *_: None)
    pngs = sorted(p.name for p in (out / "images").glob("*.png"))
    assert len(pngs) == 3 + 4  # 3 shots + 4 sheet panels (default sheet_cap)
    assert len(list((out / "images").glob("*.txt"))) == 7
    assert (out / "dataset.toml").exists() and (out / "character_sheet.png").exists()


def test_spike_normalizes_trigger(tmp_path, store, pipeline):
    src = tmp_path / "char.png"
    src.write_bytes(png_bytes((800, 1200)))
    run_spike(store, pipeline, src, "spike2", shots=1, trigger=" AtariChr ", log=lambda *_: None)
    assert store.load("spike2").bible.trigger == "atarichr"


def test_cli_reports_missing_workflows(tmp_path, capsys):
    from chargen.cli import main
    assert main(["--workflows", str(tmp_path / "nope"), "--projects", str(tmp_path / "p"), "validate"]) == 1
    assert "missing workflow templates" in capsys.readouterr().out


FIXTURE_WORKFLOWS = str(__import__("pathlib").Path(__file__).parent / "fixtures" / "workflows")


def test_cli_spike_rejects_existing_project_and_bad_shot_count(tmp_path, capsys):
    import pytest
    from chargen.cli import main
    from chargen.store import ProjectStore

    ProjectStore(tmp_path / "p").create("taken", "a.png", png_bytes((8, 8)))
    src = tmp_path / "c.png"
    src.write_bytes(png_bytes((8, 8)))
    args = ["--workflows", FIXTURE_WORKFLOWS, "--projects", str(tmp_path / "p"), "spike", "--input", str(src)]
    assert main(args + ["--name", "taken"]) == 1
    assert "already exists" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(args + ["--name", "new", "--shots", "0"])


def test_prepare_serve_reconciles_offline_and_isolates_broken_projects(store, pipeline, workflows, fake_comfy):
    from chargen.cli import prepare_serve

    store.create("good", "a.png", png_bytes((8, 8)))
    (cid,) = pipeline.queue_candidates("good", ("panel", "front"), 1)
    store.create("broken", "a.png", png_bytes((8, 8)))
    (store.dir("broken") / "project.json").write_text("{ not json", encoding="utf-8")
    fake_comfy.ping = lambda: False  # ComfyUI not started yet
    problems = prepare_serve(store, fake_comfy, workflows, pipeline)
    assert store.load("good").panel("front").candidate(cid).status == "failed"  # stale queued cleared anyway
    assert any("offline" in p for p in problems)


def test_serve_host_option(monkeypatch, tmp_path):
    import sys
    import types

    import chargen.cli as cli

    seen = {}
    monkeypatch.setitem(sys.modules, "uvicorn", types.SimpleNamespace(run=lambda app, host, port: seen.update(host=host, port=port)))
    monkeypatch.setattr(cli, "prepare_serve", lambda *a: [])
    monkeypatch.setattr("chargen.worker.Worker.start", lambda self: None)
    args = ["--workflows", FIXTURE_WORKFLOWS, "--projects", str(tmp_path / "p"), "serve"]
    cli.main(args)
    assert seen == {"host": "127.0.0.1", "port": 7860}  # local only unless asked
    cli.main(args + ["--host", "0.0.0.0", "--port", "8000"])
    assert seen == {"host": "0.0.0.0", "port": 8000}


def test_cli_train_explains_a_missing_export(tmp_path, capsys):
    from chargen.cli import main
    from chargen.store import ProjectStore
    ProjectStore(tmp_path / "p").create("rika", "a.png", png_bytes((8, 8)))
    args = ["--workflows", FIXTURE_WORKFLOWS, "--projects", str(tmp_path / "p"), "--comfy", "http://127.0.0.1:9",
            "train", "rika", "--dry-run"]
    assert main(args) == 1
    assert "export it" in capsys.readouterr().out


def test_cli_train_regularization_follows_the_project(tmp_path, monkeypatch):
    from chargen import cli
    from chargen.store import ProjectStore
    store = ProjectStore(tmp_path / "p")
    store.create("rika", "a.png", png_bytes((8, 8)))
    store.create_concept("suit", "outfit", [("a.png", png_bytes((8, 8)))])
    seen = []
    monkeypatch.setattr(cli, "run_training", lambda store, pipe, name, settings, **k: seen.append(settings.reg))
    base = ["--workflows", FIXTURE_WORKFLOWS, "--projects", str(tmp_path / "p"), "--comfy", "http://127.0.0.1:9", "train"]
    for args in (["rika"], ["suit"], ["suit", "--no-reg"], ["rika", "--reg"]):
        assert cli.main(base + args) == 0
    assert seen == [False, True, False, True]


def test_cli_train_defaults_come_from_the_models_backend(tmp_path, monkeypatch):
    from chargen import backends, cli
    from chargen.store import ProjectStore
    store = ProjectStore(tmp_path / "p")
    store.create("rika", "a.png", png_bytes((8, 8)))
    store.update("rika", lambda p: setattr(p.grid, "model", "anima-base-v1.0.safetensors"))
    seen = []
    monkeypatch.setattr(cli, "run_training", lambda store, pipe, name, settings, **k: seen.append(settings))
    base = ["--workflows", FIXTURE_WORKFLOWS, "--projects", str(tmp_path / "p"), "--comfy", "http://127.0.0.1:9", "train"]
    assert cli.main(base + ["rika"]) == 0
    assert cli.main(base + ["rika", "--model", "hassakuAnima_v13.safetensors", "--epochs", "3"]) == 0
    d = backends.ANIMA.defaults
    assert (seen[0].epochs, seen[0].dim, seen[0].lr, seen[0].save_every, seen[0].model) == (
        d.epochs, d.dim, d.lr, d.save_every, "")
    assert (seen[1].epochs, seen[1].model) == (3, "hassakuAnima_v13.safetensors")


def test_cli_train_model_becomes_the_grid_model(tmp_path, monkeypatch):
    """Regularization images and the Test grid render with the grid model: it must be the trained one."""
    from chargen import cli
    from chargen.store import ProjectStore
    store = ProjectStore(tmp_path / "p")
    store.create("rika", "a.png", png_bytes((8, 8)))
    store.update("rika", lambda p: setattr(p.grid, "model", "anima-base-v1.0.safetensors"))
    seen = []
    monkeypatch.setattr(cli, "run_training", lambda store, pipe, name, settings, **k: seen.append(
        (store.load(name).grid.model, k.get("dry_run"))))
    base = ["--workflows", FIXTURE_WORKFLOWS, "--projects", str(tmp_path / "p"), "--comfy", "http://127.0.0.1:9", "train"]
    assert cli.main(base + ["rika", "--model", "hassakuAnima_v13.safetensors", "--dry-run"]) == 0
    assert seen[-1] == ("anima-base-v1.0.safetensors", True)  # a dry run changes nothing
    assert cli.main(base + ["rika", "--model", "hassakuAnima_v13.safetensors"]) == 0
    assert seen[-1][0] == "hassakuAnima_v13.safetensors"
    assert cli.main(base + ["rika", "--model", "flux1-dev.safetensors"]) == 1


def test_cli_train_refuses_while_the_server_trains_the_project(tmp_path, monkeypatch, capsys):
    from chargen import cli
    from chargen.store import ProjectStore
    store = ProjectStore(tmp_path / "p")
    store.create("rika", "a.png", png_bytes((8, 8)))

    def queued(p):
        p.grid.model = "anima-base-v1.0.safetensors"
        p.training.status = "queued"
    store.update("rika", queued)
    monkeypatch.setattr(cli, "run_training", lambda *a, **k: None)
    base = ["--workflows", FIXTURE_WORKFLOWS, "--projects", str(tmp_path / "p"), "--comfy", "http://127.0.0.1:9", "train"]
    assert cli.main(base + ["rika", "--model", "hassakuMoss2.safetensors"]) == 1
    assert "already queued or running" in capsys.readouterr().out
    assert store.load("rika").grid.model == "anima-base-v1.0.safetensors"
