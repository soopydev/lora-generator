"""LoRA training with kohya sd-scripts, run in chargen's own uv training environment (training/).

`uv run chargen setup-training` clones sd-scripts (pinned) and syncs the environment once; `uv run chargen train
<project>` trains on the exported dataset and converts the result for ComfyUI. Building the commands is kept free
of side effects so it can be tested and printed (--dry-run).
"""
from __future__ import annotations

import atexit
import logging
import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PIL import Image

from .captions import normalize_trigger

_log = logging.getLogger("chargen.training")

SD_SCRIPTS_REPO = "https://github.com/kohya-ss/sd-scripts.git"
SD_SCRIPTS_COMMIT = "88ff6b5391e89822d0463df8769591273d0d28b1"  # 2026-11-23, Anima support; matches training/pyproject.toml
TRAINING_DIR = Path(__file__).resolve().parents[2] / "training"
REPO_ROOT = TRAINING_DIR.parent


class TrainingError(RuntimeError):
    pass


class TrainingCancelled(TrainingError):
    pass


@dataclass(frozen=True)
class TrainSettings:
    """The Anima model card's starting point (LR 2e-5 at rank 32); each backend's own are backends.*.defaults.
    Compare the saved epochs afterwards."""
    epochs: int = 10
    dim: int = 32
    lr: float = 2e-5
    save_every: int = 2
    reg: bool = False  # regularization images (regularize.py): about twice the steps
    model: str = ""  # the base model, which decides the backend; "" = the project's Test-grid model


def lora_name(trigger: str) -> str:
    return re.sub(r"[^\w-]+", "_", normalize_trigger(trigger)).strip("_") or "character"


def _script_env(scripts: Path) -> dict[str, str]:
    """Environment for sd-scripts' tools (both found by the Windows smoke test):
    - UTF-8 output: sd-scripts prints non-ASCII text, which crashed on a cp1252 console;
    - sd-scripts on PYTHONPATH: networks/convert_anima_lora_to_comfy.py imports its `library` package.
    Unbuffered: a piped stdout is block-buffered, so the "epoch N/M" lines would only arrive at the end."""
    path = os.pathsep.join(p for p in (str(scripts), os.environ.get("PYTHONPATH", "")) if p)
    return os.environ | {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONPATH": path,
                         "PYTHONUNBUFFERED": "1"}  # live output: sd-scripts prints its epoch lines to stdout


def _uv(training_dir: Path) -> list[str]:
    return ["uv", "run", "--project", str(training_dir)]


def train_command(training_dir: Path, dataset_dir: Path, trigger: str, caption_format: str,
                  models: dict[str, Path | None], settings: TrainSettings) -> list[str]:
    """accelerate launch ... anima_train_network.py, to run with cwd=<training_dir>/sd-scripts."""
    missing = [var for var in ("DIT", "QWEN3", "VAE") if not models.get(var)]
    if missing:
        raise TrainingError(f"training models not found in ComfyUI's model folders: {', '.join(missing)} "
                            "(anima-base-v1.0, qwen_3_06b_base, qwen_image_vae)")
    args = [
        f"--pretrained_model_name_or_path={models['DIT']}", f"--qwen3={models['QWEN3']}", f"--vae={models['VAE']}",
        f"--dataset_config={dataset_dir / 'dataset.toml'}", f"--output_dir={dataset_dir.parent / 'lora'}",
        f"--output_name={lora_name(trigger)}",
        "--network_module=networks.lora_anima", f"--network_dim={settings.dim}", f"--network_alpha={settings.dim}",
        "--network_train_unet_only", f"--learning_rate={settings.lr}", "--optimizer_type=AdamW8bit",
        "--lr_scheduler=constant", "--timestep_sampling=sigmoid", "--discrete_flow_shift=1.0", "--mixed_precision=bf16",
        f"--max_train_epochs={settings.epochs}", f"--save_every_n_epochs={settings.save_every}",
        "--save_model_as=safetensors", "--cache_latents", "--gradient_checkpointing",
        "--max_data_loader_n_workers=2", "--persistent_data_loader_workers",
    ]
    if caption_format != "multi":  # multi-candidate captions are re-chosen every step: nothing to cache
        args.append("--cache_text_encoder_outputs")
    return _uv(training_dir) + ["accelerate", "launch", "--num_cpu_threads_per_process", "1",
                                "anima_train_network.py", *args]


# ---------- fitting a MOSS training into the free VRAM ----------
# Spilling into shared memory made a training take 70-80 s per step instead of ~1.6 (2026-12-11: ComfyUI kept
# ~6.4 GB after /free). sd-scripts docs/moss_image_train_network.md 7.1 (bf16 DiT, latents and text encoder outputs
# cached, CUDA context included): ~13.5 GB with every block checkpointed, ~1 GB more per block skipped
# (--gradient_checkpointing_skip_blocks, ~0.7 % faster each), ~0.21 GB less per block swapped to RAM
# (--blocks_to_swap: 20 blocks 13.2 -> 9.0 GB, clearly slower), ~9 GB at the start while the text encoder caches.
# The 2026-12-06 spike: 16 skipped -> ~31.7 GB used on the 5090, the desktop included. Measured 2026-12-18 (IRika,
# 40 images): 13 skipped -> 24.9 GB peak for the training itself at 1.66 s per step, so ~12 GB with none skipped.
MOSS_SKIP_BLOCKS = 16  # the most: what the spike and the real runs used
MOSS_MAX_SWAP = 40     # 42 blocks - 2 (sd-scripts)
_GB_CHECKPOINTED = 12.0
_GB_PER_SKIPPED = 1.0
_GB_PER_SWAPPED = 0.21
_GB_HEADROOM = 1.0     # larger buckets, fragmentation
_GB_LEAST = 9.5        # the text encoder's caching peak with headroom: below it nothing fits


@dataclass(frozen=True)
class VramPlan:
    skip_blocks: int = MOSS_SKIP_BLOCKS
    swap_blocks: int = 0
    note: str = ""


def moss_vram_plan(free_gb: float | None) -> VramPlan:
    """How a MOSS training fits into free_gb (GiB) of VRAM: skipped blocks first (cheap), swapped blocks only when
    even every block checkpointed does not fit; TrainingError when nothing does."""
    if free_gb is None:
        return VramPlan(note=f"the free VRAM could not be measured (nvidia-smi): training with {MOSS_SKIP_BLOCKS} "
                             f"blocks kept, which needs ~{_GB_CHECKPOINTED + MOSS_SKIP_BLOCKS * _GB_PER_SKIPPED:.0f} GB")
    free = f"{free_gb:.1f} GB of VRAM free"
    if free_gb < _GB_LEAST:
        raise TrainingError(f"only {free} (MOSS-Image training needs at least {_GB_LEAST:.1f} GB): close the "
                            "programs using the graphics card or restart ComfyUI, then train again")
    room = free_gb - _GB_HEADROOM - _GB_CHECKPOINTED
    if room >= 0:
        skip = min(MOSS_SKIP_BLOCKS, int(room // _GB_PER_SKIPPED))
        if skip == MOSS_SKIP_BLOCKS:
            return VramPlan(skip, note=f"{free}: {skip} blocks kept (full speed)")
        return VramPlan(skip, note=f"{free}: {skip} of {MOSS_SKIP_BLOCKS} blocks kept, up to a few % slower")
    swap = min(MOSS_MAX_SWAP, -int(room // _GB_PER_SWAPPED))  # rounded up
    return VramPlan(0, swap, note=f"only {free}: {swap} blocks are swapped to RAM, which is clearly slower; close "
                                  "the programs using the graphics card or restart ComfyUI for full speed")


def nvidia_free_gib(run: Callable = subprocess.run) -> float | None:
    """The free VRAM of the first card in GiB, as the driver counts it (every program's share included, unlike
    ComfyUI's numbers); None when nvidia-smi cannot tell."""
    try:
        out = run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True,
                  text=True, timeout=15, check=True, stdin=subprocess.DEVNULL).stdout
        return int(out.split()[0]) / 1024
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def moss_train_command(training_dir: Path, dataset_dir: Path, trigger: str, caption_format: str,
                       models: dict[str, Path | None], settings: TrainSettings,
                       vram: VramPlan = VramPlan()) -> list[str]:
    """accelerate launch ... moss_image_train_network.py (sd-scripts docs/moss_image_train_network.md and the
    2026-12-06 spike), to run with cwd=<training_dir>/sd-scripts. sd-scripts caches every caption candidate, so
    multi-candidate captions are cached too; the caches go next to the exported images (export rebuilds dataset/,
    training rebuilds dataset/reg). Alpha 1 with LR 1e-4 at rank 16; vram (moss_vram_plan) sets how many blocks
    skip the checkpointing (16: ~31.7 GB used on a 32 GB card) and how many are swapped to RAM."""
    missing = [var for var in ("DIT", "TE", "VAE") if not models.get(var)]
    if missing:
        raise TrainingError(f"MOSS-Image training models not found in ComfyUI's model folders: {', '.join(missing)} "
                            "(the base model, qwen3.5_9b_int8_convrot, flux2-vae)")
    args = [
        f"--pretrained_model_name_or_path={models['DIT']}", f"--text_encoder={models['TE']}", f"--vae={models['VAE']}",
        f"--dataset_config={dataset_dir / 'dataset.toml'}", f"--output_dir={dataset_dir.parent / 'lora'}",
        f"--output_name={lora_name(trigger)}", "--save_model_as=safetensors",
        "--network_module=networks.lora_generic", f"--network_dim={settings.dim}", "--network_alpha=1",
        "--network_train_unet_only", f"--learning_rate={settings.lr}", "--optimizer_type=AdamW8bit",
        "--lr_scheduler=constant", "--timestep_sampling=truncated_logit_normal", "--logit_mean=-1.09",
        "--logit_std=0.95", "--discrete_flow_shift=1.0", "--mixed_precision=bf16",
        f"--max_train_epochs={settings.epochs}", f"--save_every_n_epochs={settings.save_every}",
        "--gradient_checkpointing", f"--gradient_checkpointing_skip_blocks={vram.skip_blocks}",
        "--cache_latents", "--cache_latents_to_disk", "--cache_text_encoder_outputs",
        "--cache_text_encoder_outputs_to_disk", "--max_data_loader_n_workers=2", "--persistent_data_loader_workers",
    ]
    if vram.swap_blocks:
        args.append(f"--blocks_to_swap={vram.swap_blocks}")
    return _uv(training_dir) + ["accelerate", "launch", "--num_cpu_threads_per_process", "1",
                                "moss_image_train_network.py", *args]


def convert_command(training_dir: Path, lora_path: Path, out: Path | None = None) -> list[str]:
    """sd-scripts' converter from its LoRA format to ComfyUI's; writes <name>_comfy.safetensors next to it."""
    out = out or lora_path.with_name(f"{lora_path.stem}_comfy{lora_path.suffix}")
    return _uv(training_dir) + ["python", "networks/convert_anima_lora_to_comfy.py", str(lora_path), str(out)]


def convert_lora(training_dir: Path, raw: Path, run: Callable = subprocess.run) -> Path:
    """Convert one LoRA for ComfyUI. Written under a temporary name first: a killed or failed conversion must not
    leave a half-written file that counts as converted."""
    raw = raw.resolve()  # the converter runs in sd-scripts/: a relative path (--projects projects) would miss
    comfy = raw.with_name(f"{raw.stem}_comfy{raw.suffix}")
    tmp = comfy.with_name(comfy.name + ".partial")
    scripts = training_dir / "sd-scripts"
    try:
        run(convert_command(training_dir, raw, tmp), cwd=scripts, check=True, env=_script_env(scripts),
            capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
    except subprocess.CalledProcessError as e:
        tmp.unlink(missing_ok=True)
        tail = " ".join(((e.stderr or "") + (e.stdout or "")).split()[-40:])
        raise TrainingError(f"converting {raw.name} for ComfyUI failed: {tail or e}") from e
    os.replace(tmp, comfy)
    return comfy


def convert_missing(training_dir: Path, lora_dir: Path, name: str, run: Callable = subprocess.run,
                    log: Callable[[str], None] = print) -> None:
    """Convert every saved epoch that has no ComfyUI copy yet, so all of them can be tested. A failed conversion
    is reported but does not fail the training: the Test page converts missing epochs again when it needs them."""
    from .lora_grid import find_epochs
    for ep in find_epochs(lora_dir, name):
        if ep.raw.exists() and not ep.comfy.exists():
            log(f"converting {ep.raw.name} for ComfyUI")
            try:
                convert_lora(training_dir, ep.raw, run=run)
            except TrainingError as e:
                log(f"warning: {e}")


def _remove_old_loras(lora_dir: Path, attempts: int = 5, delay: float = 0.5) -> None:
    """Delete the previous run's LoRA files, retrying briefly: on Windows a file another program still has open
    (an image viewer, antivirus, ComfyUI) cannot be deleted."""
    for old in lora_dir.glob("*.safetensors"):
        for attempt in range(attempts):
            try:
                old.unlink(missing_ok=True)
                break
            except PermissionError:
                if attempt == attempts - 1:
                    raise TrainingError(f"{old.name} is in use by another program (ComfyUI? an open folder?): "
                                        "close it and train again") from None
                time.sleep(delay)


def _cast_loader(store, project):
    """For the adults-only guard: a cast character's project by name (None when it cannot be loaded)."""
    def load(name: str):
        try:
            return store.load(name)
        except (OSError, ValueError):
            return None
    return load


def run_training(store, pipeline, name: str, settings: TrainSettings, dry_run: bool = False,
                 run: Callable | None = subprocess.run, popen: Callable = subprocess.Popen,
                 training_dir: Path = TRAINING_DIR, log: Callable[[str], None] = print,
                 on_line: Callable[[str], None] | None = None,
                 on_replace: Callable[[], None] | None = None,
                 on_reg: Callable[[int, int], None] | None = None,
                 measure_vram: Callable[[], float | None] | None = None) -> Path | None:
    """Train the project's exported dataset with the base model's backend, then (Anima) convert every epoch for
    ComfyUI. Returns the final LoRA file ComfyUI loads.
    Replaces the LoRA files of the previous training. Output goes to lora/train.log and to on_line (else log).
    A caller that wants cancel() to work wraps this in begin(name) / end(name). on_replace runs right before the
    old LoRA files are deleted (nothing is touched when an earlier check fails). A backend that plans its VRAM
    (MOSS) measures the free VRAM (measure_vram, default nvidia_free_gib) once the card is freed, and builds the
    command for it; the dry run shows the default plan."""
    from .lora_grid import write_run
    project = store.load(name)
    dataset = store.dir(name).resolve() / "dataset"
    if not (dataset / "dataset.toml").exists():
        raise TrainingError(f"no exported dataset for {name!r}: export it on the captions page first")
    from .export import rating_mismatch
    from .rating import generation_block
    if problem := rating_mismatch(project, dataset) or generation_block(project, _cast_loader(store, project)):
        raise TrainingError(problem)
    scripts = training_dir / "sd-scripts"
    if not dry_run and not scripts.exists():
        raise TrainingError("the training environment is not set up: run `uv run chargen setup-training` once")
    from . import backends
    model = settings.model or project.grid.model
    backend = backends.for_model(model)
    if backend is None:
        raise TrainingError(f"no training backend for {model} (Anima or MOSS-Image models only)")
    base = lora_name(project.bible.trigger)
    models = pipeline.training_models(model)
    cmd = backend.train_command(training_dir, dataset, project.bible.trigger, project.options.caption_format,
                                models, settings)
    log("$ " + subprocess.list2cmdline(cmd))
    if dry_run:
        return None
    _prepare_reg(store, pipeline, name, dataset, settings.reg, project.options.num_repeats, on_reg, log)
    pipeline.free_gpu()  # first: ComfyUI keeps ~17 GB of models in VRAM (and the LoRAs it tested open)
    if cancel_requested(name):  # e.g. while ComfyUI was freeing its VRAM: the old LoRA stays as it was
        raise TrainingCancelled("training was cancelled")
    notes = []
    if backend.plans_vram:  # measured after free_gpu, which waits until ComfyUI's models have left the card
        plan = moss_vram_plan((measure_vram or nvidia_free_gib)())  # TrainingError: the old LoRA stays
        cmd = backend.train_command(training_dir, dataset, project.bible.trigger, project.options.caption_format,
                                    models, settings, vram=plan)
        notes = [plan.note, "$ " + subprocess.list2cmdline(cmd)]
    lora_dir = dataset.parent / "lora"
    lora_dir.mkdir(exist_ok=True)
    if on_replace:
        on_replace()
    _remove_old_loras(lora_dir)  # epochs of the previous run must not mix with this one
    write_run(lora_dir, {"run_id": time.strftime("%Y%m%d-%H%M%S"), "name": base, "backend": backend.key,
                         "model": model, "trigger": normalize_trigger(project.bible.trigger),
                         "rating": project.rating, "epochs": settings.epochs})
    show = on_line or log
    with open(lora_dir / "train.log", "w", encoding="utf-8") as logfile:
        def line(text: str) -> None:
            logfile.write(text + "\n")
            logfile.flush()
            try:
                show(text)
            except Exception:  # e.g. a progress write that failed: never a reason to abort the training
                _log.warning("could not report training output", exc_info=True)
        for note in notes:
            line(note)
        try:
            code = stream_process(cmd, scripts, _script_env(scripts), line, popen=popen,
                                  on_start=lambda proc: register(name, proc))
        finally:
            unregister(name)
    if cancel_requested(name):
        raise TrainingCancelled("training was cancelled")
    if code != 0:
        raise TrainingError(f"training failed (exit code {code}; see lora/train.log)")
    final = lora_dir / f"{base}.safetensors"
    if not final.exists():
        raise TrainingError(f"training finished but {final} was not written")
    if not backend.converts:
        log(f"done: {final} (ComfyUI loads it as it is)")
        return final
    convert_missing(training_dir, lora_dir, base, run=run, log=log)
    comfy = final.with_name(f"{base}_comfy.safetensors")
    log(f"done: {comfy} (ComfyUI; every epoch is converted next to it)")
    return comfy


def _prepare_reg(store, pipeline, name: str, dataset: Path, reg: bool, repeats: int,
                 on_reg: Callable[[int, int], None] | None, log: Callable[[str], None]) -> None:
    """With reg: render the missing regularization images (ComfyUI still has the GPU), copy them to dataset/reg and
    add the is_reg subset to dataset.toml; without: take the subset out again. Nothing of the old LoRA is touched
    yet, so a cancel or a failure here leaves it as it was."""
    from .export import resize_for_training
    from .regularize import REG_DIR, with_reg_subset
    toml = dataset / "dataset.toml"
    out = dataset / "reg"
    if reg:
        log("rendering regularization images (the base model, without the LoRA)")
        try:
            items = pipeline.render_reg_images(name, progress=on_reg, should_stop=lambda: cancel_requested(name))
        except InterruptedError:
            raise TrainingCancelled("training was cancelled")
        except TrainingError:
            raise
        except RuntimeError as e:  # ComfyUI failed, or the project no longer matches the export
            if cancel_requested(name):  # stopped from the queue page: ComfyUI's render was cancelled
                raise TrainingCancelled("training was cancelled") from e
            raise TrainingError(f"regularization images: {e}") from e
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir()
        for sid, caption in items:
            with Image.open(store.path(name, f"{REG_DIR}/{sid}.png")) as img:
                resize_for_training(img).save(out / f"{sid}.png")
            (out / f"{sid}.txt").write_text(caption, encoding="utf-8")
    else:
        shutil.rmtree(out, ignore_errors=True)
    text = toml.read_text(encoding="utf-8")
    new = with_reg_subset(text, out.resolve() if reg else None, repeats)
    if new != text:
        toml.write_text(new, encoding="utf-8")


# ---------- running process: output, progress, cancel ----------
_STEP = re.compile(r"steps:.*?\|\s*(\d+)/(\d+)")
_EPOCH = re.compile(r"epoch (\d+)/(\d+)$")


def parse_progress(line: str) -> tuple[str, int, int] | None:
    """sd-scripts' tqdm bar ("steps: 55%|...| 240/440") and its "epoch 6/10" lines."""
    if m := _STEP.search(line):
        return "step", int(m.group(1)), int(m.group(2))
    if m := _EPOCH.match(line.strip()):
        return "epoch", int(m.group(1)), int(m.group(2))
    return None


def stream_process(cmd, cwd, env, on_line: Callable[[str], None], popen: Callable = subprocess.Popen,
                   on_start: Callable | None = None) -> int:
    """Run cmd and pass each output line to on_line. tqdm redraws its bar with \\r, so \\r ends a line too.
    If reading fails (or on_line raises), the process tree is killed: it must not run on unseen."""
    proc = popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                 bufsize=0)
    try:
        if on_start:
            on_start(proc)
        buf = b""
        while chunk := proc.stdout.read(4096):  # unbuffered pipe: returns whatever is available
            buf += chunk
            *done, buf = re.split(rb"\r\n|\r|\n", buf)
            for raw in done:
                if text := raw.decode("utf-8", "replace").rstrip():
                    on_line(text)
        if text := buf.decode("utf-8", "replace").rstrip():
            on_line(text)
    except BaseException:
        _kill_tree(proc)
        proc.wait()
        raise
    return proc.wait()


# Cancel bookkeeping. A training is "active" from begin() to end(): a cancel in that window is remembered even
# before the process exists (ComfyUI may take seconds to free its VRAM first) and kills it as soon as it starts.
_active: set[str] = set()
_running: dict[str, object] = {}  # project -> Popen of its training
_cancelled: set[str] = set()
_lock = threading.Lock()


def _kill_tree(proc) -> None:
    """accelerate starts the trainer as a child process: kill the whole tree, not only the launcher."""
    if os.name == "nt":
        r = subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
        if r.returncode != 0 and proc.poll() is None:
            _log.warning("taskkill failed (%s): killing the launcher only", r.returncode)
            proc.kill()
    else:
        proc.kill()


def begin(name: str) -> None:
    with _lock:
        _active.add(name)
        _cancelled.discard(name)


def end(name: str) -> None:
    with _lock:
        _active.discard(name)
        _running.pop(name, None)
        _cancelled.discard(name)


def register(name: str, proc) -> None:
    with _lock:
        _running[name] = proc
        kill = name in _cancelled
    if kill:  # cancelled while it was starting
        _kill_tree(proc)


def unregister(name: str) -> None:
    with _lock:
        _running.pop(name, None)


def cancel(name: str) -> bool:
    """Stop the project's training (now, or as soon as its process starts); False when none is active."""
    with _lock:
        if name not in _active and name not in _running:
            return False
        _cancelled.add(name)
        proc = _running.get(name)
    if proc is not None:
        _kill_tree(proc)
    return True


def cancel_requested(name: str) -> bool:
    with _lock:
        return name in _cancelled


@atexit.register
def kill_all() -> None:
    """A training must not outlive the server that started it: it would hold the GPU unseen."""
    with _lock:
        procs = list(_running.values())
    for proc in procs:
        try:
            _kill_tree(proc)
        except Exception:
            pass


def setup(training_dir: Path = TRAINING_DIR, run: Callable = subprocess.run) -> None:
    """Clone sd-scripts at the pinned commit (once) and create the training environment."""
    scripts = training_dir / "sd-scripts"
    if not scripts.exists():
        run(["git", "clone", SD_SCRIPTS_REPO, str(scripts)], check=True)
    run(["git", "checkout", "-q", SD_SCRIPTS_COMMIT], cwd=scripts, check=True)
    run(["uv", "sync", "--project", str(training_dir)], check=True)
