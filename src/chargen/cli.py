"""chargen command line: serve | validate | spike."""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from . import backends
from .comfy import ComfyClient, ComfyError
from .concept_prompts import uses_depth
from .depth import check_depth
from .kinds import kind_of
from .pipeline import Pipeline, PipelineError, Workflows, check_workflows
from .settings import FILE as SETTINGS_FILE, check_moss, load_settings, parse_layout_report, save_settings
from .store import ProjectStore
from .training import TrainingError, TrainSettings, parse_progress, run_training
from .training import setup as setup_training
from .workflow import WorkflowError, with_control

log = logging.getLogger("chargen.cli")


def _shot_count(value: str) -> int:
    n = int(value)
    if not 1 <= n <= 100:
        raise argparse.ArgumentTypeError("must be between 1 and 100")
    return n


def _uses_depth_panels(store: ProjectStore) -> bool:
    """Whether a project has a panel drawn under the depth ControlNet (its models are checked only then): depth ticked
    without a view panel (e.g. one person) draws none. Unreadable projects are skipped: reconcile logs them."""
    for name in store.names():
        try:
            p = store.load(name)
            if any(uses_depth(p, k) for k in kind_of(p).panel_keys(p)):
                return True
        except Exception:
            continue
    return False


def _check_control(workflows: Workflows, uses: bool) -> list[str]:
    """sheet.json must take the ControlNet when a project uses depth panels: a custom graph that cannot fails here,
    not at every depth panel render."""
    if not uses:
        return []
    try:
        with_control(workflows.sheet, "check.png", 0.5)
    except WorkflowError as e:
        return [f"sheet.json: {e}"]
    return []


class _Console:
    """Training output for a terminal: tqdm's progress bar is redrawn in place, everything else is printed."""

    def __init__(self, out=None):
        self.out = out or sys.stdout
        self.bar = False

    def __call__(self, line: str) -> None:
        progress = parse_progress(line)
        if progress and progress[0] == "step":
            self.out.write("\r" + line[:200])
            self.bar = True
        else:
            self.out.write(("\n" if self.bar else "") + line + "\n")
            self.bar = False
        self.out.flush()


def prepare_serve(store: ProjectStore, comfy, workflows: Workflows, pipeline: Pipeline) -> list[str]:
    """Startup checks. Must run before the worker starts: reconcile fails every candidate still
    "queued", which at this point can only be left over from a previous run."""
    problems: list[str] = []
    info = None
    online = comfy.ping()
    if online:
        try:
            info = comfy.object_info()
        except ComfyError as e:
            problems.append(f"could not read ComfyUI's node list: {e}")
    else:
        problems.append("ComfyUI was offline at startup: models and custom nodes were not checked "
                        "(restart chargen after starting ComfyUI to check them)")
    depth = _uses_depth_panels(store)
    problems = check_workflows(workflows, info) + _check_control(workflows, depth) + problems
    if online:
        try:
            moss, warnings = check_moss(info, comfy.folder_paths(), store.root, comfy.version())
            problems += moss + [f"warning: {w}" for w in warnings]
        except ComfyError as e:
            problems.append(f"could not check the MOSS-Image setup: {e}")
        problems += check_depth(info, depth)
    problems += [f"warning: {x}" for x in _check_llm(pipeline)]
    for name in store.names():
        try:
            pipeline.reconcile(name, online=online)
        except Exception:  # one broken project must not keep the server from starting
            log.exception("could not reconcile project %s", name)
    pipeline.reconcile_scenes()
    pipeline.designer.reconcile()
    return problems


def _check_llm(pipeline: Pipeline) -> list[str]:
    return [f"{x} (without it: no analysis, captions, second opinions, plan check, designer chat or sorting of LoRAs)" for x in pipeline.llm.problems()]


def _discover_layout(comfy, store: ProjectStore, model: str) -> int:
    """Run MossLayoutDiscovery (it changes nothing) and store the values it reports, with ComfyUI's version."""
    if not comfy.ping():
        print("ComfyUI is not reachable: start it first")
        return 1
    wf = {
        "1": {"class_type": "UNETLoader", "_meta": {"title": "Load model"},
              "inputs": {"unet_name": model, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "_meta": {"title": "Load CLIP"},
              "inputs": {"clip_name": backends._MOSS_FILES["TE"][1], "type": "moss_image", "device": "default"}},
        "3": {"class_type": "VAELoader", "_meta": {"title": "Load VAE"}, "inputs": {"vae_name": backends._MOSS_FILES["VAE"][1]}},
        "4": {"class_type": "MossLayoutDiscovery", "_meta": {"title": "OUT_REPORT"},
              "inputs": {"model": ["1", 0], "clip": ["2", 0], "vae": ["3", 0], "width": 1344, "height": 896,
                         "seed": 42, "prompt": "two women sit at a small table in a bright cafe"}},
    }
    print("measuring (loads MOSS-Image; a few minutes) ...")
    try:
        report = "\n".join(comfy.run(wf).texts.get("OUT_REPORT", []))
        values = parse_layout_report(report)
    except (ComfyError, ValueError) as e:
        print(f"error: {e}")
        if "report" in locals() and report:
            print(report)
        return 1
    version = comfy.version() or "unknown"  # an unknown one is warned about later, never taken as current
    save_settings(store.root, {**load_settings(store.root), "layout": values, "layout_comfy": version})
    print(f"stored in {store.root / SETTINGS_FILE}: " + ", ".join(f"{k}={v}" for k, v in values.items())
          + f" (ComfyUI {version})")
    return 0


def _build(args):
    store = ProjectStore(args.projects)
    comfy = ComfyClient(args.comfy)
    workflows = Workflows.load(args.workflows)
    return store, comfy, workflows, Pipeline(store, comfy, workflows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="chargen")
    ap.add_argument("--comfy", default="http://127.0.0.1:8188")
    ap.add_argument("--projects", default="projects")
    ap.add_argument("--workflows", default="workflows")
    sub = ap.add_subparsers(dest="cmd", required=True)
    serve = sub.add_parser("serve", help="run the web UI")
    serve.add_argument("--port", type=int, default=7860)
    serve.add_argument("--host", default="127.0.0.1",
                       help="interface to listen on; 0.0.0.0 = every network (the UI has no login: LAN/VPN only)")
    sub.add_parser("validate", help="check workflow templates against the running ComfyUI")
    spike = sub.add_parser("spike", help="run the full pipeline headless")
    spike.add_argument("--input", required=True, type=Path)
    spike.add_argument("--name", required=True)
    spike.add_argument("--shots", type=_shot_count, default=5)
    spike.add_argument("--trigger")
    sub.add_parser("setup-training", help="one-time: clone kohya sd-scripts and create the training environment")
    discover = sub.add_parser("discover-layout", help="measure the regional LoRA node's layout values on this "
                              "ComfyUI (once, and again after a ComfyUI update)")
    discover.add_argument("--model", default=backends.MOSS.default_model, help="a MOSS-Image model ComfyUI has")
    train = sub.add_parser("train", help="train the LoRA for an exported dataset (Anima LoRAs are converted for ComfyUI after)")
    train.add_argument("name")
    train.add_argument("--model", help="base model, which decides the backend (default: the Test grid's)")
    train.add_argument("--epochs", type=int, help="default: the backend's")
    train.add_argument("--dim", type=int, help="LoRA rank (default: the backend's)")
    train.add_argument("--lr", type=float, help="default: the backend's")
    train.add_argument("--reg", action=argparse.BooleanOptionalAction, default=None,
                       help="regularization images (default: the project's setting; on for concepts)")
    train.add_argument("--dry-run", action="store_true", help="only print the training command")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per poll request is noise

    if args.cmd == "setup-training":
        try:
            setup_training()
        except (OSError, subprocess.CalledProcessError) as e:
            print(f"error: {e}")
            return 1
        print("training environment ready: train with  uv run chargen train <project>")
        return 0

    try:
        store, comfy, workflows, pipeline = _build(args)
    except WorkflowError as e:  # e.g. workflows/ not exported yet (plan Task 0b)
        print(f"error: {e}")
        return 1

    if args.cmd == "validate":
        if not comfy.ping():
            print(f"ComfyUI not reachable at {args.comfy}")
            return 1
        try:
            info = comfy.object_info()
            moss, warnings = check_moss(info, comfy.folder_paths(), store.root, comfy.version())
        except ComfyError as e:
            print(f"error: {e}")
            return 1
        depth = _uses_depth_panels(store)
        problems = (check_workflows(workflows, info) + _check_control(workflows, depth) + moss
                    + check_depth(info, depth))
        for p in problems:
            print("PROBLEM:", p)
        for w in [*warnings, *_check_llm(pipeline)]:
            print("WARNING:", w)
        print("OK" if not problems else f"{len(problems)} problem(s)")
        return 1 if problems else 0

    if args.cmd == "discover-layout":
        return _discover_layout(comfy, store, args.model)

    if args.cmd == "train":
        try:
            p = store.load(args.name)
            if p.training.active() and not args.dry_run:
                print(f"error: a training of {args.name} is already queued or running in chargen's server "
                      "(Test page): wait for it or cancel it there")
                return 1
            if args.model and not args.dry_run:  # reg images and the Test grid render with the trained model
                pipeline.use_model(args.name, args.model)
            reg = p.options.reg_images if args.reg is None else args.reg
            d = (backends.for_model(args.model or p.grid.model) or backends.ANIMA).defaults
            settings = TrainSettings(epochs=args.epochs or d.epochs, dim=args.dim or d.dim, lr=args.lr or d.lr,
                                     save_every=d.save_every, reg=reg, model=args.model or "")
            run_training(store, pipeline, args.name, settings, dry_run=args.dry_run, on_line=_Console())
        except (TrainingError, PipelineError, FileNotFoundError, ValueError, subprocess.CalledProcessError) as e:
            print(f"error: {e}")
            return 1
        return 0

    if args.cmd == "spike":
        from .spike import run_spike
        try:
            exists = store.dir(args.name).exists()
        except ValueError as e:  # invalid project name
            print(f"error: {e}")
            return 1
        if exists:
            print(f"error: project {args.name!r} already exists in {args.projects}; choose another --name")
            return 1
        try:
            run_spike(store, pipeline, args.input, args.name, args.shots, args.trigger)
        finally:
            pipeline.llm.close()
        return 0

    if args.cmd == "serve":
        import uvicorn

        from .web.app import create_app  # import first: a broken UI must fail before projects are touched
        from .worker import Worker

        problems = prepare_serve(store, comfy, workflows, pipeline)
        worker = Worker(ready=comfy.ping, cleanup=pipeline.cancelled, stop=pipeline.stop_job,
                        resume=pipeline.resume_jobs)
        worker.start()
        uploads = Worker(cleanup=pipeline.cancelled, stop=pipeline.stop_upload, resume=pipeline.resume_uploads)
        uploads.start()
        app = create_app(store, pipeline, worker, comfy, problems, uploads)
        if args.host not in ("127.0.0.1", "localhost", "::1"):
            log.warning("serving on %s:%s without any login: keep it inside your LAN/VPN", args.host, args.port)
        try:
            uvicorn.run(app, host=args.host, port=args.port)
        finally:
            pipeline.llm.close()
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
