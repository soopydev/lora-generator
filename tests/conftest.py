import json
import io
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import pytest
from PIL import Image

from chargen import settings, training
from chargen.basalt import BasaltStopped
from chargen.comfy import ComfyError, JobResult, OutputFile
from chargen.pipeline import Pipeline, Workflows
from chargen.store import ProjectStore
from chargen.workflow import find_node, node_titles

FIXTURES = Path(__file__).parent / "fixtures"
CONCEPT_ANALYSIS = '{"description": "A white sailor uniform with a red neckerchief.", "people": 1, "style": "anime"}'
ANALYSIS = '{"subject": "1girl", "appearance": "short silver hair, green eyes", "outfit": "red hoodie", "style": "soft cel shading"}'


def png_bytes(size=(1024, 1536), color=(200, 120, 80)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


class FakeLlm:
    """Basalt: answers, and stops the test when the card is not free for it."""

    def __init__(self, comfy: "FakeComfy"):
        self.comfy = comfy
        self.analysis: str | Callable = ANALYSIS  # the answer to "... JSON", or a function of the question
        self.caption = "A girl sits in a cafe, seen from the side."
        self.answer: str | float | Callable = "yes"  # to "... yes or no": a text, how sure of yes it is, or a function
        self.fail: Exception | None = None
        self.fail_unload: Exception | None = None
        self.asked: list[SimpleNamespace] = []  # prompt, image and the options of every question
        self.loaded = self.stopped = self.closed = False

    def _said(self, prompt, image, **options):
        if self.stopped:
            raise BasaltStopped("cancelled")
        if self.fail:
            raise self.fail
        assert self.comfy.vram == 0, "ComfyUI's models are still on the card"
        self.loaded = True
        self.comfy.events.append("ask")
        self.asked.append(SimpleNamespace(prompt=prompt, image=image, **options))
        if "yes or no" not in prompt:
            analysis = self.analysis(self.asked[-1]) if callable(self.analysis) else self.analysis
            return analysis if "JSON" in prompt else self.caption
        return self.answer(prompt) if callable(self.answer) else self.answer

    def ask(self, prompt, image=None, max_tokens=512, system=None, think=False, schema=None) -> str:
        return self._said(prompt, image, max_tokens=max_tokens, system=system, think=think, schema=schema)

    def certainty(self, prompt, image=None, system=None) -> float | None:
        said = self._said(prompt, image, system=system)
        return said if isinstance(said, float) else {"yes": 0.95, "no": 0.05}.get(said)

    def unload(self, sure=False) -> None:
        if self.fail_unload:
            raise self.fail_unload
        if self.loaded:
            self.comfy.events.append("unload")
        self.loaded = False

    def stop(self) -> None:
        self.stopped = True

    def resume(self) -> None:
        self.stopped = False

    def close(self) -> None:
        self.closed = True

    def problems(self) -> list[str]:
        return []


def manage(root, path, **data):
    """A LoRA file with LoRA Manager's data next to it (root: one of ComfyUI's LoRA folders)."""
    lora = root / path.replace("\\", "/")
    lora.parent.mkdir(parents=True, exist_ok=True)
    lora.write_bytes(b"")
    info = {"model_name": lora.stem, "file_path": lora.as_posix(), "base_model": "Illustrious", "tags": [],
            "usage_tips": "{}", "preview_url": "", "preview_nsfw_level": 1, "favorite": False, "exclude": False,
            "modelDescription": "", "civitai": {}}
    lora.with_suffix(".metadata.json").write_text(json.dumps(info | data), encoding="utf-8")


class FakeComfy:
    def __init__(self):
        self.llm = FakeLlm(self)
        self.vram = 0  # what its models hold
        self.events: list[str] = []  # tag, render, free, ask, unload: who had the card, in order
        self.tags = "1girl, solo, silver_hair, short hair, green eyes, red hoodie, smile, white background"
        self.fail: bool | Exception = False  # True -> ComfyError("boom"); an exception instance is raised as-is
        self.before_queue = None  # optional callable, run before the job is "queued" (simulates UI edits mid-render)
        self.histories: dict[str, dict] = {}
        self.folders: dict[str, list[str]] = {}  # ComfyUI model folders for training-model lookup
        self.uploaded: list[str] = []
        self.runs: list[dict] = []
        self.unets: list[str] = []  # UNETLoader models reported by object_info

        self.loras: list[str] = []  # LoraLoader / CheckpointLoaderSimple names, and the LoRAs' metadata
        self.checkpoints: list[str] = []
        self.metadata: dict[str, dict] = {}
        self._stopped = False

    def ping(self) -> bool:
        return True

    def stop(self) -> None:
        self._stopped = True

    def resume(self) -> None:
        self._stopped = False

    def stopped(self) -> bool:
        return self._stopped

    def node_info(self, node_class: str) -> dict:
        return {k: v for k, v in self.object_info().items() if k == node_class}

    def object_info(self) -> dict:
        lists = {"UNETLoader": ("unet_name", self.unets), "LoraLoader": ("lora_name", self.loras),
                 "CheckpointLoaderSimple": ("ckpt_name", self.checkpoints)}
        return {cls: {"input": {"required": {key: [names]}}} for cls, (key, names) in lists.items() if names}

    def lora_metadata(self, name: str) -> dict:
        return self.metadata.get(name, {})

    def folder_paths(self) -> dict:
        return self.folders

    def version(self) -> str:
        return "0.47.3"

    def upload_image(self, path, name):
        self.uploaded.append(name)
        return name

    def run(self, wf, on_queued=None):
        if isinstance(self.fail, Exception):
            raise self.fail
        if self.fail:
            raise ComfyError("boom")
        if self.before_queue:
            self.before_queue()
        self.runs.append(wf)
        pid = f"job{len(self.runs)}"
        if on_queued:
            on_queued(pid)
        titles = set(node_titles(wf).values())
        self.events.append("tag" if titles == {"IN_IMAGE", "Tagger", "OUT_TAGS"} else "render")
        if self.events[-1] == "render":
            assert not self.llm.loaded, "the AI's model is still on the card"
            self.vram = 20 * 2**30
        res = JobResult()
        if "OUT_IMAGE" in titles:
            res.images["OUT_IMAGE"] = [OutputFile(f"{pid}.png")]
        if "OUT_DEPTH" in titles:
            res.images["OUT_DEPTH"] = [OutputFile(f"{pid}_depth.png")]
        if "OUT_TAGS" in titles:
            res.texts["OUT_TAGS"] = [self.tags]
        return res

    def run_on_cpu(self, wf):
        return self.run(wf)

    def holds_models(self) -> bool:
        return self.vram > 0

    def release(self) -> None:
        self.free_memory()

    def free_memory(self) -> None:
        self.events.append("free")
        self.vram = 0

    def free_for_training(self) -> None:
        self.free_memory()
        self.events.append("settled")

    def download(self, f):
        return png_bytes()

    def history(self, pid):
        entry = self.histories.get(pid)
        if isinstance(entry, Exception):
            raise entry
        return entry


@pytest.fixture(autouse=True)
def no_civitai_key(monkeypatch):
    """A real key in the environment must never reach a test."""
    for name in ("CIVITAI_API_KEY", "CIVITAI_TOKEN"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def no_real_gpu(monkeypatch):
    """No test reads the real card's free VRAM: a MOSS training plans with what it measures."""
    monkeypatch.setattr(training, "nvidia_free_gib", lambda: None)


@pytest.fixture(autouse=True)
def no_real_basalt(monkeypatch, tmp_path):
    """No test starts the installed Basalt or loads its model."""
    monkeypatch.setitem(settings.BASALT_DEFAULTS, "dir", str(tmp_path / "no-basalt"))


@pytest.fixture
def store(tmp_path):
    return ProjectStore(tmp_path / "projects")


@pytest.fixture
def fake_comfy():
    return FakeComfy()


@pytest.fixture
def workflows():
    return Workflows.load(FIXTURES / "workflows")


@pytest.fixture
def pipeline(store, fake_comfy, workflows):
    return Pipeline(store, fake_comfy, workflows, rng=random.Random(1), llm=fake_comfy.llm)


@pytest.fixture
def project(store):
    store.create("demo", "source.png", png_bytes((800, 1200)))
    return "demo"


def render_runs(fake):
    """The Qwen edit runs: sheet panels and shots (tagger, describe and Anima runs filtered out)."""
    return [wf for wf in fake.runs if "IN_PROMPT" in (t := set(node_titles(wf).values())) and "IN_MODEL" not in t]


def anima_runs(fake, lora: bool = False):
    """Anima text-to-image runs: with lora, Test-grid cells; without, portraits and regularization images."""
    return [wf for wf in fake.runs if "IN_MODEL" in (t := set(node_titles(wf).values())) and ("IN_LORA" in t) == lora]


def source_runs(fake):
    """Renders with an old LoRA on its own checkpoint (translated projects)."""
    return [wf for wf in fake.runs if "IN_CHECKPOINT" in set(node_titles(wf).values())]


def questions(fake):
    """The yes/no questions asked, in order."""
    return [a.prompt for a in fake.llm.asked if "yes or no" in a.prompt]


@pytest.fixture
def concept_project(store):
    store.create_concept("uni", "outfit", [("a.png", png_bytes((800, 1200))), ("b.jpg", png_bytes((900, 1200)))])
    return "uni"

