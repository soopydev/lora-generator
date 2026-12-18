"""Test images of LoRAs (design 2026-12-17): the same prompt and seed with and without it, and what the tagger reads only
with it. <projects>/_loras/tests.json, images in _loras/tests/. Designer.test_lora draws them."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
from contextlib import contextmanager
from pathlib import Path

from pydantic import Field

from .models import _Model
from .store import _retry

log = logging.getLogger("chargen.lora_tests")

FILE_RE = re.compile(r"(?:t[0-9a-f]{10}|p[0-9a-f]{12})\.png")


class LoraTest(_Model):
    """The last test of a LoRA. A failed one keeps the images of the one before."""
    checkpoint: str = ""
    prompt: str = ""
    negative: str = ""
    seed: int = 0
    tried: int = 0  # the last seed whose picture was refused: the next try takes another
    # The settings it was made with (Entry.setup): another one makes it outdated
    strength: float = 0.0
    trigger: str = ""
    version: str = ""  # an own LoRA's training run and epoch
    kind: str = ""     # what the picture leaves room for (TEST_SCENES)
    image: str | None = None  # with the LoRA, and plain without: file names
    plain: str | None = None
    adult: bool = False       # blurred
    added: list[str] = Field(default_factory=list)    # read only with it; what its training images show comes first
    missing: list[str] = Field(default_factory=list)  # read only without it
    minor: list[str] = Field(default_factory=list)  # what the tagger read as a minor on either image
    flags: list[str] = Field(default_factory=list)
    error: str | None = None


class Saved(_Model):
    tests: dict[str, LoraTest] = Field(default_factory=dict)  # by the LoRA's file
    plain: dict[str, list[str]] = Field(default_factory=dict)  # file name -> what the tagger reads: several LoRAs share one
    bad: list[str] = Field(default_factory=list)  # images without a LoRA that read as a minor: never drawn again


def plain_name(checkpoint: str, prompt: str, negative: str, seed: int) -> str:
    """The file of the image without a LoRA: the same for the same question."""
    text = json.dumps([checkpoint, prompt, negative, seed])
    return f"p{hashlib.blake2b(text.encode(), digest_size=6).hexdigest()}.png"


class LoraTests:
    def __init__(self, root: Path):
        self.file, self.dir = root / "tests.json", root / "tests"
        self._lock = threading.RLock()
        self._kept: tuple[int, Saved] | None = None  # (the file's time, its content): every page asks for it
        self._busy: set[str] = set()  # images of the running test, not written down yet

    @contextmanager
    def drawing(self, *names: str):
        """While a test draws these images, no change deletes them."""
        with self._lock:
            self._busy |= set(names)
        try:
            yield
        finally:
            with self._lock:
                self._busy -= set(names)

    def saved(self) -> Saved:
        """Do not change it. A damaged file counts as empty: the images can be made again."""
        with self._lock:
            try:
                time = _retry(lambda: self.file.stat().st_mtime_ns)
            except FileNotFoundError:
                return Saved()
            if self._kept is None or self._kept[0] != time:
                try:
                    self._kept = time, Saved.model_validate_json(_retry(lambda: self.file.read_text(encoding="utf-8")))
                except ValueError:
                    log.warning("%s is damaged: the test images have to be made again", self.file)
                    self._kept = time, Saved()
            return self._kept[1]

    def _change(self, change) -> None:
        with self._lock:
            now = self.saved().model_copy(deep=True)
            change(now)
            used = {t.plain for t in now.tests.values()}
            now.plain = {k: v for k, v in now.plain.items() if k in used}
            self.file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.file.with_suffix(".json.tmp")
            tmp.write_text(now.model_dump_json(exclude_defaults=True, indent=1), encoding="utf-8")
            _retry(lambda: os.replace(tmp, self.file))
            self._kept = None
            keep = used | {t.image for t in now.tests.values()} | self._busy
            for path in self.dir.glob("*.png") if self.dir.is_dir() else ():
                if path.name not in keep:
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:  # open in another program: the next change tries again
                        log.info("could not delete %s", path)

    def keep(self, file: str, test: LoraTest, plain_tags: list[str]) -> None:
        def change(now: Saved) -> None:
            now.tests[file] = test
            if test.plain:
                now.plain[test.plain] = plain_tags
        self._change(change)

    def fail(self, file: str, error: str, tried: int = 0, bad: str = "") -> None:
        """A failed test keeps the images of the one before. tried: the seed of a picture that was refused; bad: the image
        without the LoRA that was."""
        def change(now: Saved) -> None:
            t = now.tests.setdefault(file, LoraTest())
            t.error, t.tried = error[:300], tried or t.tried
            if bad and bad not in now.bad:
                now.bad.append(bad)
        self._change(change)

    def forget(self, files: list[str], error: str = "") -> None:
        """Drop their tests and images; with an error, that is noted instead."""
        if not any(f in self.saved().tests for f in files):
            return

        def change(now: Saved) -> None:
            for f in files:
                if (t := now.tests.pop(f, None)) is not None and error:
                    now.tests[f] = LoraTest(error=error[:300], tried=t.seed)
        self._change(change)
