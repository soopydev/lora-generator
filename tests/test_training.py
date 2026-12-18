import os
from pathlib import Path

import pytest

from chargen import training
from chargen.training import TrainSettings, convert_command, lora_name, nvidia_free_gib, setup, train_command

MODELS = {"DIT": Path("D:/m/anima-base-v1.0.safetensors"), "QWEN3": Path("D:/m/qwen_3_06b_base.safetensors"),
          "VAE": Path("D:/m/qwen_image_vae.safetensors")}


def test_train_command_runs_sd_scripts_in_the_training_env(tmp_path):
    ds = tmp_path / "Rika" / "dataset"
    cmd = train_command(tmp_path / "training", ds, " Rika Chr ", "multi", MODELS, TrainSettings())
    assert cmd[:6] == ["uv", "run", "--project", str(tmp_path / "training"), "accelerate", "launch"]
    assert "anima_train_network.py" in cmd
    assert f"--dataset_config={ds / 'dataset.toml'}" in cmd
    assert f"--output_dir={tmp_path / 'Rika' / 'lora'}" in cmd and "--output_name=rika_chr" in cmd
    assert f"--pretrained_model_name_or_path={MODELS['DIT']}" in cmd and f"--qwen3={MODELS['QWEN3']}" in cmd
    assert "--network_module=networks.lora_anima" in cmd and "--learning_rate=2e-05" in cmd
    assert "--cache_text_encoder_outputs" not in cmd  # multi-candidate captions are re-chosen each step


def test_settings_and_single_line_captions(tmp_path):
    cmd = train_command(tmp_path, tmp_path / "ds", "abc", "tags", MODELS, TrainSettings(epochs=6, dim=16, lr=1e-4))
    assert "--max_train_epochs=6" in cmd and "--network_dim=16" in cmd and "--network_alpha=16" in cmd
    assert "--learning_rate=0.0001" in cmd and "--cache_text_encoder_outputs" in cmd


def test_train_command_needs_every_model(tmp_path):
    with pytest.raises(training.TrainingError, match="VAE"):
        train_command(tmp_path, tmp_path / "ds", "abc", "multi", MODELS | {"VAE": None}, TrainSettings())


def test_convert_command(tmp_path):
    src = tmp_path / "lora" / "abc.safetensors"
    assert convert_command(tmp_path / "training", src) == [
        "uv", "run", "--project", str(tmp_path / "training"), "python", "networks/convert_anima_lora_to_comfy.py",
        str(src), str(tmp_path / "lora" / "abc_comfy.safetensors")]


def test_lora_name():
    assert lora_name(' Atari Chr/"x ') == "atari_chr_x" and lora_name("") == "character"


def test_setup_clones_once_at_the_pinned_commit_then_syncs(tmp_path):
    calls = []
    run = lambda cmd, **kw: calls.append((cmd, kw.get("cwd")))
    setup(tmp_path, run=run)
    assert calls[0][0][:3] == ["git", "clone", training.SD_SCRIPTS_REPO]
    assert ["git", "checkout", "-q", training.SD_SCRIPTS_COMMIT] in [c for c, _ in calls]
    assert calls[-1][0] == ["uv", "sync", "--project", str(tmp_path)]
    (tmp_path / "sd-scripts").mkdir()  # already cloned: no second clone
    calls.clear()
    setup(tmp_path, run=run)
    assert not any(c[:2] == ["git", "clone"] for c, _ in calls)


class _Pipe:
    def __init__(self, models):
        self.models = models

    def training_models(self, model=""):
        self.model = model
        return self.models

    def free_gpu(self):
        self.freed = True


def _exported(tmp_path):
    from chargen.store import ProjectStore
    from tests.conftest import png_bytes
    store = ProjectStore(tmp_path / "projects")
    store.create("rika", "a.png", png_bytes((8, 8)))
    store.update("rika", lambda p: (setattr(p.bible, "trigger", "rikachr"),
                                    setattr(p.grid, "model", "anima-base-v1.0.safetensors")))  # the Anima path
    (store.dir("rika") / "dataset").mkdir(exist_ok=True)
    (store.dir("rika") / "dataset" / "dataset.toml").write_text("", encoding="utf-8")
    return store


def test_run_training_streams_then_converts_every_epoch(tmp_path):
    import io, json
    from chargen.training import run_training
    store = _exported(tmp_path)
    tdir = tmp_path / "training"
    (tdir / "sd-scripts").mkdir(parents=True)
    lora = store.dir("rika") / "lora"
    lora.mkdir()
    (lora / "old-000002.safetensors").write_bytes(b"old")  # a previous run: removed first
    converted, lines = [], []

    class Proc:
        pid = 1

        def __init__(self, cmd, cwd=None, env=None, **kw):
            # sd-scripts prints non-ASCII text; a cp1252 console made it crash (smoke test on Windows)
            assert env["PYTHONUTF8"] == "1" and env["PYTHONIOENCODING"] == "utf-8"
            assert env["PYTHONPATH"].split(os.pathsep)[0] == str(tdir / "sd-scripts")
            assert cwd == tdir / "sd-scripts" and "anima_train_network.py" in cmd
            assert json.loads((lora / "run.json").read_text())["name"] == "rikachr"
            assert not (lora / "old-000002.safetensors").exists()
            for f in ("rikachr-000002.safetensors", "rikachr.safetensors"):
                (lora / f).write_bytes(b"")
            self.stdout = io.BytesIO(b"epoch 1/2\rsteps: 50%|##| 1/2\n")

        def wait(self):
            return 0

    def run(cmd, cwd=None, check=False, env=None, **kw):
        # the converter lives in networks/ and imports sd-scripts' `library` package (smoke test: ModuleNotFoundError)
        assert env["PYTHONPATH"].split(os.pathsep)[0] == str(tdir / "sd-scripts") and check
        assert "networks/convert_anima_lora_to_comfy.py" in cmd
        assert cmd[-1].endswith(".partial")  # renamed only when complete
        converted.append(Path(cmd[-2]).name)
        Path(cmd[-1]).write_bytes(b"")

    pipe = _Pipe(MODELS)
    out = run_training(store, pipe, "rika", TrainSettings(epochs=2), run=run, popen=Proc, training_dir=tdir,
                       log=lambda *a: None, on_line=lines.append)
    assert pipe.freed  # ComfyUI's models are unloaded first: training needs the VRAM
    assert lines == ["epoch 1/2", "steps: 50%|##| 1/2"]
    assert "steps: 50%" in (lora / "train.log").read_text(encoding="utf-8")
    assert sorted(converted) == ["rikachr-000002.safetensors", "rikachr.safetensors"]
    assert out == lora / "rikachr_comfy.safetensors" and out.exists()
    assert (lora / "rikachr-000002_comfy.safetensors").exists() and not list(lora.glob("*.partial"))


def _failing_proc(code, output=b"CUDA out of memory\n", on_start=None):
    import io

    class Proc:
        pid = 1

        def __init__(self, *a, **k):
            self.stdout = io.BytesIO(output)
            if on_start:
                on_start()

        def wait(self):
            return code
    return Proc


def test_run_training_failure_raises(tmp_path):
    from chargen.training import run_training
    store = _exported(tmp_path)
    tdir = tmp_path / "training"
    (tdir / "sd-scripts").mkdir(parents=True)
    with pytest.raises(training.TrainingError, match="training failed"):
        run_training(store, _Pipe(MODELS), "rika", TrainSettings(), run=None, popen=_failing_proc(1),
                     training_dir=tdir, log=lambda *a: None)
    assert "CUDA out of memory" in (store.dir("rika") / "lora" / "train.log").read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def _clean_cancel_state():
    yield
    for state in (training._active, training._running, training._cancelled):
        state.clear()


def _env(tmp_path):
    store = _exported(tmp_path)
    tdir = tmp_path / "training"
    (tdir / "sd-scripts").mkdir(parents=True)
    return store, tdir


@pytest.mark.parametrize("code", [1, 0])  # killed (taskkill exit 1), or it happened to finish anyway
def test_run_training_cancelled_while_running(tmp_path, monkeypatch, code):
    from chargen.training import TrainingCancelled, run_training
    store, tdir = _env(tmp_path)
    killed = []
    monkeypatch.setattr(training, "_kill_tree", killed.append)
    training.begin("rika")
    with pytest.raises(TrainingCancelled):
        run_training(store, _Pipe(MODELS), "rika", TrainSettings(), run=None, popen=_failing_proc(code),
                     training_dir=tdir, log=lambda *a: None,
                     on_line=lambda line: training.cancel("rika"))  # cancel arrives while it runs
    assert len(killed) == 1 and killed[0].pid == 1  # the registered process
    training.end("rika")
    assert training.cancel("rika") is False  # nothing active any more


def test_cancel_before_the_process_starts(tmp_path, monkeypatch):
    from chargen.training import TrainingCancelled, run_training
    store, tdir = _env(tmp_path)
    training.begin("rika")
    assert training.cancel("rika") is True  # e.g. while ComfyUI is still freeing its VRAM
    with pytest.raises(TrainingCancelled):
        run_training(store, _Pipe(MODELS), "rika", TrainSettings(), run=None,
                     popen=lambda *a, **k: pytest.fail("must not start"), training_dir=tdir, log=lambda *a: None)


def test_cancel_between_check_and_start_kills_on_register(monkeypatch):
    killed = []
    monkeypatch.setattr(training, "_kill_tree", killed.append)
    training.begin("rika")
    training.cancel("rika")
    training.register("rika", "proc")
    assert killed == ["proc"]


def test_an_error_while_streaming_kills_the_process(monkeypatch):
    import io
    killed = []
    monkeypatch.setattr(training, "_kill_tree", killed.append)

    class Proc:
        stdout = io.BytesIO(b"a\nb\n")

        def wait(self):
            return 0

    def boom(line):
        raise RuntimeError("no")
    proc = Proc()
    with pytest.raises(RuntimeError):
        training.stream_process(["x"], None, {}, boom, popen=lambda *a, **k: proc)
    assert killed == [proc]


def test_a_failing_progress_callback_does_not_stop_training(tmp_path):
    from chargen.training import run_training
    store, tdir = _env(tmp_path)

    def broken(line):
        raise PermissionError("project.json locked")
    with pytest.raises(training.TrainingError, match="training failed"):  # the real exit code still decides
        run_training(store, _Pipe(MODELS), "rika", TrainSettings(), run=None, popen=_failing_proc(1),
                     training_dir=tdir, log=lambda *a: None, on_line=broken)


def test_old_loras_in_use_give_a_clear_error(tmp_path, monkeypatch):
    from chargen.training import run_training
    store, tdir = _env(tmp_path)
    lora = store.dir("rika") / "lora"
    lora.mkdir()
    (lora / "rikachr.safetensors").write_bytes(b"old")
    real_unlink = Path.unlink

    def locked(self, missing_ok=False):
        if self.suffix == ".safetensors":
            raise PermissionError("WinError 32")
        real_unlink(self, missing_ok=missing_ok)
    monkeypatch.setattr(Path, "unlink", locked)
    monkeypatch.setattr(training.time, "sleep", lambda s: None)
    pipe = _Pipe(MODELS)
    with pytest.raises(training.TrainingError, match="in use"):
        run_training(store, pipe, "rika", TrainSettings(), run=None, popen=lambda *a, **k: pytest.fail("no"),
                     training_dir=tdir, log=lambda *a: None)
    assert pipe.freed  # ComfyUI was asked to let go of its models first


def test_a_failed_conversion_is_a_warning(tmp_path):
    import subprocess
    from chargen.training import convert_missing
    lora = tmp_path / "lora"
    lora.mkdir()
    (lora / "x.safetensors").write_bytes(b"")
    logged = []

    def run(cmd, **kw):
        Path(cmd[-1]).write_bytes(b"half")
        raise subprocess.CalledProcessError(1, cmd, output="", stderr="KeyError: lora_unet")
    convert_missing(tmp_path, lora, "x", run=run, log=logged.append)
    assert any("warning" in m and "lora_unet" in m for m in logged)
    assert sorted(p.name for p in lora.iterdir()) == ["x.safetensors"]  # no half-written file left


def test_stream_handles_bytes_split_across_reads():
    data = "a\r\nü\rb\n".encode()

    class Chunked:
        def __init__(self):
            self.pos = 0

        def read(self, n):
            chunk = data[self.pos:self.pos + 1]  # one byte per read: splits \r\n and the 2-byte ü
            self.pos += 1
            return chunk

    class Proc:
        stdout = Chunked()

        def wait(self):
            return 0
    lines = []
    training.stream_process(["x"], None, {}, lines.append, popen=lambda *a, **k: Proc())
    assert lines == ["a", "ü", "b"]


def test_script_env_is_unbuffered():
    # sd-scripts prints "epoch N/M" to stdout; piped and buffered, those lines only arrived when training ended
    assert training._script_env(Path("x"))["PYTHONUNBUFFERED"] == "1"


@pytest.mark.parametrize("problem", ["no dataset", "no setup", "no models"])
def test_run_training_explains_what_is_missing(tmp_path, problem):
    from chargen.training import run_training
    store = _exported(tmp_path)
    tdir = tmp_path / "training"
    if problem != "no setup":
        (tdir / "sd-scripts").mkdir(parents=True)
    if problem == "no dataset":
        (store.dir("rika") / "dataset" / "dataset.toml").unlink()
    models = MODELS | {"DIT": None} if problem == "no models" else MODELS
    expected = {"no dataset": "export", "no setup": "setup-training", "no models": "DIT"}[problem]
    with pytest.raises(training.TrainingError, match=expected):
        run_training(store, _Pipe(models), "rika", TrainSettings(), run=None, training_dir=tdir, log=lambda *a: None)


def test_dry_run_only_prints(tmp_path):
    from chargen.training import run_training
    store = _exported(tmp_path)
    printed = []
    run_training(store, _Pipe(MODELS), "rika", TrainSettings(), dry_run=True, run=None,
                 training_dir=tmp_path / "training", log=printed.append)
    assert any("anima_train_network.py" in line for line in printed)
    assert not (store.dir("rika") / "lora").exists()  # a dry run changes nothing


def test_parse_progress():
    from chargen.training import parse_progress
    assert parse_progress("steps:  55%|#####     | 240/440 [02:10<01:48, 1.84it/s, avr_loss=0.1]") == ("step", 240, 440)
    assert parse_progress("epoch 6/10") == ("epoch", 6, 10)
    assert parse_progress("caching latents") is None


def test_stream_splits_carriage_returns_and_newlines():
    import io
    from chargen.training import stream_process

    class Proc:
        stdout = io.BytesIO("a\rb\r\nc\n\u00fc\nlast".encode())

        def wait(self):
            return 3

    lines, started = [], []
    code = stream_process(["x"], cwd=None, env={}, on_line=lines.append, popen=lambda *a, **k: Proc(),
                          on_start=started.append)
    assert code == 3 and lines == ["a", "b", "c", "ü", "last"] and started


def test_cancel_kills_the_registered_process_tree(monkeypatch):
    killed = []
    monkeypatch.setattr(training, "_kill_tree", killed.append)
    proc = object()
    training.begin("rika")
    training.register("rika", proc)
    assert training.cancel("rika") is True and killed == [proc] and training.cancel_requested("rika")
    training.end("rika")
    assert not training.cancel_requested("rika")  # the next run starts clean
    assert training.cancel("rika") is False  # nothing active


def test_kill_all_on_exit(monkeypatch):
    killed = []
    monkeypatch.setattr(training, "_kill_tree", killed.append)
    training.register("a", "p1")
    training.kill_all()
    assert killed == ["p1"]
    training.unregister("a")


def test_cli_redraws_the_progress_bar_in_place():
    import io
    from chargen.cli import _Console
    out = io.StringIO()
    console = _Console(out)
    for line in ["caching", "steps:  10%|#| 1/10", "steps:  20%|#| 2/10", "epoch 2/2"]:
        console(line)
    assert out.getvalue().split("\n") == ["caching", "\rsteps:  10%|#| 1/10\rsteps:  20%|#| 2/10", "epoch 2/2", ""]


def test_convert_lora_passes_absolute_paths(tmp_path, monkeypatch):
    # real run: the server's default --projects is relative, and the converter runs with cwd=sd-scripts
    monkeypatch.chdir(tmp_path)
    (tmp_path / "lora").mkdir()
    (tmp_path / "lora" / "x.safetensors").write_bytes(b"")
    seen = []

    def run(cmd, **kw):
        seen.append(cmd)
        Path(cmd[-1]).write_bytes(b"")
    out = training.convert_lora(tmp_path / "training", Path("lora/x.safetensors"), run=run)
    assert Path(seen[0][-2]).is_absolute() and Path(seen[0][-1]).is_absolute()
    assert out.is_absolute() and out.exists()


class _RegPipe(_Pipe):
    """Renders two regularization images; records what had happened by then."""
    def __init__(self, models, store, stop_after=None):
        super().__init__(models)
        self.store, self.stop_after, self.order = store, stop_after, []

    def free_gpu(self):
        self.order.append("free_gpu")

    def render_reg_images(self, name, progress=None, should_stop=None):
        from tests.conftest import png_bytes
        self.order.append("reg")
        reg = self.store.dir(name) / "reg"
        reg.mkdir(exist_ok=True)
        for i, sid in enumerate(["s001", "s002"]):
            if progress:
                progress(i, 2)
            if self.stop_after == i:
                raise InterruptedError("stopped")
            (reg / f"{sid}.png").write_bytes(png_bytes((64, 96)))
        if progress:
            progress(2, 2)
        return [("s001", "1girl, solo, park"), ("s002", "1boy, solo, cafe")]


def _convert(cmd, **kw):
    Path(cmd[-1]).write_bytes(b"")


def _ok_proc(lora):
    import io

    class Proc:
        pid = 1

        def __init__(self, *a, **k):
            (lora / "rikachr.safetensors").write_bytes(b"")
            self.stdout = io.BytesIO(b"")

        def wait(self):
            return 0
    return Proc


def test_run_training_adds_regularization_images(tmp_path):
    from chargen.training import run_training
    store = _exported(tmp_path)
    tdir = tmp_path / "training"
    (tdir / "sd-scripts").mkdir(parents=True)
    dataset = store.dir("rika") / "dataset"
    (dataset / "dataset.toml").write_text("[general]\n\n  [[datasets.subsets]]\n  num_repeats = 10\n", encoding="utf-8")
    lora = store.dir("rika") / "lora"
    lora.mkdir()
    pipe, seen = _RegPipe(MODELS, store), []
    run_training(store, pipe, "rika", TrainSettings(epochs=2, reg=True), run=_convert,
                 popen=_ok_proc(lora), training_dir=tdir, log=lambda *a: None, on_reg=lambda n, t: seen.append(n))
    assert pipe.order == ["reg", "free_gpu"] and seen == [0, 1, 2]  # rendered while ComfyUI still has the GPU
    assert sorted(f.name for f in (dataset / "reg").iterdir()) == ["s001.png", "s001.txt", "s002.png", "s002.txt"]
    assert (dataset / "reg" / "s002.txt").read_text(encoding="utf-8") == "1boy, solo, cafe"
    toml = (dataset / "dataset.toml").read_text(encoding="utf-8")
    assert "is_reg = true" in toml and (dataset / "reg").resolve().as_posix() in toml
    run_training(store, pipe, "rika", TrainSettings(epochs=2), run=_convert,
                 popen=_ok_proc(lora), training_dir=tdir, log=lambda *a: None)
    assert "is_reg" not in (dataset / "dataset.toml").read_text(encoding="utf-8")  # switched off again


def test_cancel_while_rendering_reg_images_keeps_the_old_lora(tmp_path, monkeypatch):
    from chargen import training
    from chargen.training import TrainingCancelled, run_training
    store = _exported(tmp_path)
    tdir = tmp_path / "training"
    (tdir / "sd-scripts").mkdir(parents=True)
    lora = store.dir("rika") / "lora"
    lora.mkdir()
    (lora / "rikachr.safetensors").write_bytes(b"old")
    with pytest.raises(TrainingCancelled):
        run_training(store, _RegPipe(MODELS, store, stop_after=1), "rika", TrainSettings(reg=True),
                     run=_convert, popen=_ok_proc(lora), training_dir=tdir, log=lambda *a: None)
    assert (lora / "rikachr.safetensors").read_bytes() == b"old"


def test_a_comfyui_failure_while_rendering_reg_images_is_a_training_error(tmp_path):
    from chargen.comfy import ComfyError
    from chargen.training import TrainingError, run_training
    store = _exported(tmp_path)
    tdir = tmp_path / "training"
    (tdir / "sd-scripts").mkdir(parents=True)
    lora = store.dir("rika") / "lora"
    lora.mkdir()

    class Failing(_RegPipe):
        def render_reg_images(self, name, progress=None, should_stop=None):
            raise ComfyError("ComfyUI is not running")
    with pytest.raises(TrainingError, match="regularization images: ComfyUI is not running"):
        run_training(store, Failing(MODELS, store), "rika", TrainSettings(reg=True), run=_convert,
                     popen=_ok_proc(lora), training_dir=tdir, log=lambda *a: None)


def test_run_training_refuses_an_export_with_another_rating(tmp_path):
    # the CLI and train_example.bat call run_training directly, and a queued run starts it later: check here too
    from chargen.training import run_training
    store = _exported(tmp_path)
    store.update("rika", lambda p: setattr(p, "rating", "explicit"))  # exported before: no export.json = safe
    with pytest.raises(training.TrainingError, match="export the dataset again"):
        run_training(store, _Pipe(MODELS), "rika", TrainSettings(), dry_run=True, run=None,
                     training_dir=tmp_path / "training", log=lambda *a: None)


def test_a_stop_from_the_queue_while_rendering_reg_images_is_a_cancel(tmp_path):
    """The queue page's Stop cancels ComfyUI's render (JobFailed "cancelled") and requests the training's cancel."""
    from chargen import training
    from chargen.comfy import JobFailed
    from chargen.training import TrainingCancelled, run_training
    store = _exported(tmp_path)
    tdir = tmp_path / "training"
    (tdir / "sd-scripts").mkdir(parents=True)
    lora = store.dir("rika") / "lora"
    lora.mkdir()

    class Stopped(_RegPipe):
        def render_reg_images(self, name, progress=None, should_stop=None):
            raise JobFailed("cancelled")
    training.begin("rika")
    try:
        training.cancel("rika")
        with pytest.raises(TrainingCancelled):
            run_training(store, Stopped(MODELS, store), "rika", TrainSettings(reg=True), run=_convert,
                         popen=_ok_proc(lora), training_dir=tdir, log=lambda *a: None)
    finally:
        training.end("rika")


def test_run_training_uses_the_backend_of_the_model(tmp_path, monkeypatch):
    import dataclasses
    import json
    from chargen import backends
    from chargen.training import run_training
    seen = {}

    def command(*args):
        seen["args"] = args
        return ["train"]
    monkeypatch.setitem(backends.BACKENDS, "anima", dataclasses.replace(backends.ANIMA, train_command=command))
    store = _exported(tmp_path)
    tdir = tmp_path / "training"
    (tdir / "sd-scripts").mkdir(parents=True)
    pipe = _Pipe(MODELS)
    run_training(store, pipe, "rika", TrainSettings(model="hassakuAnima_v13.safetensors"), run=_convert,
                 popen=_ok_proc(store.dir("rika") / "lora"), training_dir=tdir, log=lambda *a: None)
    assert seen["args"][2:4] == ("rikachr", store.load("rika").options.caption_format)
    assert pipe.model == "hassakuAnima_v13.safetensors"  # the training files are looked up for that model
    run = json.loads((store.dir("rika") / "lora" / "run.json").read_text())
    assert (run["backend"], run["model"], run["trigger"]) == ("anima", "hassakuAnima_v13.safetensors", "rikachr")


def test_run_training_defaults_to_the_grid_model(tmp_path):
    from chargen.training import run_training
    store = _exported(tmp_path)
    store.update("rika", lambda p: setattr(p.grid, "model", "anima-base-v1.0.safetensors"))
    pipe = _Pipe(MODELS)
    run_training(store, pipe, "rika", TrainSettings(), dry_run=True, run=None, training_dir=tmp_path / "t",
                 log=lambda *a: None)
    assert pipe.model == "anima-base-v1.0.safetensors"


def test_run_training_refuses_an_unknown_model(tmp_path):
    from chargen.training import run_training
    store = _exported(tmp_path)
    with pytest.raises(training.TrainingError, match="no training backend for flux1-dev"):
        run_training(store, _Pipe(MODELS), "rika", TrainSettings(model="flux1-dev.safetensors"), dry_run=True,
                     run=None, training_dir=tmp_path / "t", log=lambda *a: None)


def test_a_backend_without_conversion_returns_the_trained_file(tmp_path, monkeypatch):
    import dataclasses
    from chargen import backends
    from chargen.training import run_training
    fake = dataclasses.replace(backends.ANIMA, key="moss", converts=False, words=("moss",),
                               train_command=lambda *a: ["train"])
    monkeypatch.setitem(backends.BACKENDS, "moss", fake)
    store = _exported(tmp_path)
    tdir = tmp_path / "training"
    (tdir / "sd-scripts").mkdir(parents=True)
    lora = store.dir("rika") / "lora"

    def no_convert(*a, **k):
        raise AssertionError("a MOSS LoRA must not be converted")
    out = run_training(store, _Pipe(MODELS), "rika", TrainSettings(model="hassakuMoss2.safetensors"), run=no_convert,
                       popen=_ok_proc(lora), training_dir=tdir, log=lambda *a: None)
    assert out == lora / "rikachr.safetensors"


MOSS_MODELS = {"DIT": Path("D:/m/hassakuMoss2.safetensors"), "TE": Path("D:/m/qwen3.5_9b_int8_convrot.safetensors"),
               "VAE": Path("D:/m/flux2-vae.safetensors")}


def test_moss_train_command(tmp_path):
    """The 2026-12-06 spike's working command (sd-scripts docs/moss_image_train_network.md)."""
    from chargen.training import moss_train_command
    ds = tmp_path / "hero" / "dataset"
    cmd = moss_train_command(tmp_path / "training", ds, "herochr", "multi", MOSS_MODELS,
                             TrainSettings(epochs=4, dim=16, lr=1e-4, save_every=1))
    assert cmd[:4] == ["uv", "run", "--project", str(tmp_path / "training")]
    assert cmd[cmd.index("launch") + 3] == "moss_image_train_network.py"
    for arg in (f"--pretrained_model_name_or_path={MOSS_MODELS['DIT']}", f"--text_encoder={MOSS_MODELS['TE']}",
                f"--vae={MOSS_MODELS['VAE']}", f"--dataset_config={ds / 'dataset.toml'}",
                f"--output_dir={ds.parent / 'lora'}", "--output_name=herochr",
                "--network_module=networks.lora_generic", "--network_dim=16", "--network_alpha=1",
                "--network_train_unet_only", "--learning_rate=0.0001", "--timestep_sampling=truncated_logit_normal",
                "--logit_mean=-1.09", "--logit_std=0.95", "--discrete_flow_shift=1.0", "--max_train_epochs=4",
                "--save_every_n_epochs=1", "--gradient_checkpointing_skip_blocks=16", "--cache_latents_to_disk",
                "--cache_text_encoder_outputs", "--cache_text_encoder_outputs_to_disk"):
        assert arg in cmd, arg


def test_moss_train_command_names_missing_models(tmp_path):
    from chargen.training import moss_train_command
    with pytest.raises(training.TrainingError, match="DIT, TE"):
        moss_train_command(tmp_path, tmp_path, "x", "multi", MOSS_MODELS | {"DIT": None, "TE": None}, TrainSettings())


def test_run_training_on_moss_skips_the_conversion(tmp_path):
    import json
    from chargen.training import run_training
    store = _exported(tmp_path)
    tdir = tmp_path / "training"
    (tdir / "sd-scripts").mkdir(parents=True)
    lora = store.dir("rika") / "lora"
    seen = {}

    def proc(cmd, **kw):
        seen["cmd"] = cmd
        return _ok_proc(lora)(cmd, **kw)

    def no_convert(*a, **k):
        raise AssertionError("MOSS LoRAs load in ComfyUI as they are")
    pipe = _Pipe(MOSS_MODELS)
    out = run_training(store, pipe, "rika", TrainSettings(model="hassakuMoss2.safetensors"), run=no_convert,
                       popen=proc, training_dir=tdir, log=lambda *a: None)
    assert "moss_image_train_network.py" in seen["cmd"] and out == lora / "rikachr.safetensors"
    assert json.loads((lora / "run.json").read_text())["backend"] == "moss"


@pytest.mark.parametrize("free, skip, swap", [
    (40.0, 16, 0),   # never more than the spike's 16
    (29.0, 16, 0),   # the 5090 with only the desktop on it
    (28.3, 15, 0),   # 2026-12-18 (13 kept: 24.9 GB peak, 3.4 GB left)
    (22.5, 9, 0),    # ComfyUI still holding ~6.4 GB after /free (2026-12-11)
    (13.1, 0, 0),
    (12.0, 0, 5),    # less than every block checkpointed needs: blocks go to RAM
    (9.5, 0, 17),
])
def test_moss_vram_plan_fits_the_training_into_the_free_vram(free, skip, swap):
    from chargen.training import moss_vram_plan
    plan = moss_vram_plan(free)
    assert (plan.skip_blocks, plan.swap_blocks) == (skip, swap) and f"{free:.1f} GB" in plan.note


def test_moss_vram_plan_refuses_a_card_that_cannot_train():
    """It would spill into shared memory: 70-80 s per step instead of ~1.6 (2026-12-11)."""
    from chargen.training import moss_vram_plan
    with pytest.raises(training.TrainingError, match="9.0 GB.*restart ComfyUI"):
        moss_vram_plan(9.0)


def test_moss_vram_plan_without_a_measurement_keeps_the_default():
    from chargen.training import moss_vram_plan
    plan = moss_vram_plan(None)
    assert (plan.skip_blocks, plan.swap_blocks) == (16, 0) and "could not be measured" in plan.note


def test_moss_train_command_follows_the_vram_plan(tmp_path):
    from chargen.training import VramPlan, moss_train_command
    default = moss_train_command(tmp_path, tmp_path, "x", "multi", MOSS_MODELS, TrainSettings())
    assert not any(a.startswith("--blocks_to_swap") for a in default)
    cmd = moss_train_command(tmp_path, tmp_path, "x", "multi", MOSS_MODELS, TrainSettings(), vram=VramPlan(5, 12))
    assert "--gradient_checkpointing_skip_blocks=5" in cmd and "--blocks_to_swap=12" in cmd


def test_nvidia_free_gib_reads_the_first_card():
    import subprocess

    def run(cmd, **kw):
        assert cmd[0] == "nvidia-smi" and "--query-gpu=memory.free" in cmd
        return subprocess.CompletedProcess(cmd, 0, stdout="24051\n8000\n")
    assert nvidia_free_gib(run=run) == pytest.approx(24051 / 1024)


@pytest.mark.parametrize("result", [FileNotFoundError("nvidia-smi"), "garbage\n", ""])
def test_nvidia_free_gib_is_none_when_it_cannot_tell(result):
    import subprocess

    def run(cmd, **kw):
        if isinstance(result, Exception):
            raise result
        return subprocess.CompletedProcess(cmd, 0, stdout=result)
    assert nvidia_free_gib(run=run) is None


def _moss_run(tmp_path, free):
    from chargen.training import run_training
    store = _exported(tmp_path)
    tdir = tmp_path / "training"
    (tdir / "sd-scripts").mkdir(parents=True)
    lora = store.dir("rika") / "lora"
    lora.mkdir()
    (lora / "old.safetensors").write_bytes(b"old")
    pipe, seen = _Pipe(MOSS_MODELS), {}

    def measure():
        seen["freed_first"] = getattr(pipe, "freed", False)
        return free

    def proc(cmd, **kw):
        seen["cmd"] = cmd
        return _ok_proc(lora)(cmd, **kw)
    run = lambda: run_training(store, pipe, "rika", TrainSettings(model="hassakuMoss2.safetensors"),
                               popen=proc, training_dir=tdir, log=lambda *a: None, measure_vram=measure,
                               on_replace=lambda: seen.setdefault("replaced", True))
    return run, seen, lora


def test_a_moss_training_measures_the_vram_after_freeing_it(tmp_path):
    run, seen, lora = _moss_run(tmp_path, 20.0)
    run()
    assert seen["freed_first"] and "--gradient_checkpointing_skip_blocks=7" in seen["cmd"]
    log = (lora / "train.log").read_text(encoding="utf-8")
    assert "20.0 GB" in log and "--gradient_checkpointing_skip_blocks=7" in log


def test_a_moss_training_that_cannot_fit_keeps_the_old_lora(tmp_path):
    run, seen, lora = _moss_run(tmp_path, 5.0)
    with pytest.raises(training.TrainingError, match="5.0 GB"):
        run()
    assert "cmd" not in seen and "replaced" not in seen and (lora / "old.safetensors").exists()


def test_an_anima_training_does_not_measure_the_vram(tmp_path):
    from chargen.training import run_training
    store = _exported(tmp_path)
    tdir = tmp_path / "training"
    (tdir / "sd-scripts").mkdir(parents=True)
    lora = store.dir("rika") / "lora"

    def measure():
        raise AssertionError("only MOSS plans its VRAM")
    run_training(store, _Pipe(MODELS), "rika", TrainSettings(epochs=2), run=_convert, popen=_ok_proc(lora),
                 training_dir=tdir, log=lambda *a: None, measure_vram=measure)
