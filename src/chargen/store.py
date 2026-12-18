"""One folder per project; project.json is written atomically under a per-project lock."""
from __future__ import annotations

import hashlib
import io
import os
import re
import shutil
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable, ClassVar, Generic, TypeVar

from PIL import Image, ImageOps

from .bible import default_trigger
from .concept_vocab import GENDERS, MAX_REFERENCES, concept_panel_keys
from .models import (Candidate, CastSlot, CharacterBible, ConceptBible, Panel, Project, RunOptions, Shot, SourceLora,
                     Stage, Tag)
from .source_lora import LoraInfo, snapshot, suggest
from .tags import classify
from .vocab import AXIS_ORDER, UNKNOWN

T = TypeVar("T")
M = TypeVar("M")  # a pydantic model with a name
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
SUBDIRS = ("input", "sheet", "shots", "dataset")
TOMBSTONE = ".deleted-"  # a project being deleted (NAME_RE never matches a leading dot)
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
IMPORT_KINDS = ("character", "outfit", "action")  # what an imported dataset can teach (design 2026-12-09)
_RETRIES = 10


def _retry(fn: Callable[[], T]) -> T:
    """Retry on PermissionError: on Windows another process (antivirus, an editor) can hold the file briefly."""
    for attempt in range(_RETRIES):
        try:
            return fn()
        except PermissionError:
            if attempt == _RETRIES - 1:
                raise
            time.sleep(min(0.02 * (attempt + 1), 0.05))
    raise AssertionError("unreachable")


class JsonStore(Generic[M]):
    """Named things that are not tied to a project (scenes, designs): <projects>/<folder>/<name>.json, their images in
    <projects>/<folder>/<name>/. Like ProjectStore: one lock per name, atomic writes."""
    folder: ClassVar[str]  # never a project name: those start with a letter or digit
    model: ClassVar[type]
    what: ClassVar[str]    # for messages

    def __init__(self, root: Path | str):
        self.root = Path(root) / self.folder
        self._locks: dict[str, threading.RLock] = {}
        self._guard = threading.Lock()

    def lock(self, name: str) -> threading.RLock:
        with self._guard:
            return self._locks.setdefault(name.casefold(), threading.RLock())

    def file(self, name: str) -> Path:
        if not NAME_RE.fullmatch(name):
            raise ValueError(f"invalid {self.what} name: {name!r} (letters, digits, _ and -; starting with a letter or digit)")
        return self.root / f"{name}.json"

    def image_dir(self, name: str) -> Path:
        return self.file(name).with_suffix("")

    def names(self) -> list[str]:
        if not self.root.is_dir():
            return []
        return sorted(f.stem for f in self.root.glob("*.json") if NAME_RE.fullmatch(f.stem))

    def load(self, name: str) -> M:
        path = self.file(name)
        with self.lock(name):
            item = self.model.model_validate_json(_retry(lambda: path.read_text(encoding="utf-8")))
        if item.name.casefold() != name.casefold():  # a copied file: saving would write the other one
            raise ValueError(f"{self.what} file {name}.json holds the {self.what} {item.name!r}")
        return item

    def save(self, item: M) -> None:
        path = self.file(item.name)
        self.root.mkdir(parents=True, exist_ok=True)
        with self.lock(item.name):
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(item.model_dump_json(indent=2), encoding="utf-8")
            _retry(lambda: os.replace(tmp, path))

    def update(self, name: str, fn: Callable[[M], T]) -> T:
        with self.lock(name):
            item = self.load(name)
            result = fn(item)
            self.save(item)
            return result

    def delete(self, name: str) -> None:
        with self.lock(name):
            self.file(name).unlink(missing_ok=True)
            images = self.image_dir(name)
            if images.exists():  # renamed first: a file held open cannot end up in a new one of that name
                gone = images.with_name(f"{TOMBSTONE}{name}-{uuid.uuid4().hex[:8]}")
                try:
                    _retry(lambda: os.replace(images, gone))
                except OSError:
                    gone = images
                shutil.rmtree(gone, ignore_errors=True)


class ProjectStore:
    def __init__(self, root: Path | str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._locks: dict[str, threading.RLock] = {}
        self._guard = threading.Lock()
        for old in self.root.glob(f"{TOMBSTONE}*"):  # a delete that could not finish (a file was held open)
            shutil.rmtree(old, ignore_errors=True)

    def lock(self, name: str) -> threading.RLock:
        # Windows paths are case-insensitive, so "Demo" and "demo" are the same project.
        with self._guard:
            return self._locks.setdefault(name.casefold(), threading.RLock())

    def dir(self, name: str) -> Path:
        if not NAME_RE.fullmatch(name):
            raise ValueError(f"invalid project name: {name!r} (letters, digits, _ and - only)")
        return self.root / name

    def path(self, name: str, rel: str) -> Path:
        base = self.dir(name).resolve()
        target = (base / rel).resolve()
        if not target.is_relative_to(base):
            raise ValueError(f"path escapes project: {rel!r}")
        return target

    def create(self, name: str, filename: str, data: bytes) -> Project:
        """A character project from one illustration (input/source.<ext>)."""
        return self._create(name, [("source", filename, data)], lambda rels: Project(name=name, input_image=rels[0]))

    def create_designed(self, name: str, data: bytes, bible: CharacterBible, rating: str, design: str,
                        problem: str = "") -> Project:
        """A character project from a design's pinned image and traits: nothing to analyze. problem: Project.design_image."""
        return self._create(name, [("source", "look.png", data)], lambda rels: Project(
            name=name, input_image=rels[0], bible=bible, rating=rating, design=design, design_image=problem,
            stage=Stage.BIBLE))

    def create_concept(self, name: str, concept_type: str, files: list[tuple[str, bytes]]) -> Project:
        """A concept project from 1-5 references (input/ref1.<ext>, ...). Concepts default to varied styles (a
        locked style would be absorbed by the trigger too) and never put their mannequin sheet in the dataset."""
        if concept_type not in ("outfit", "action"):
            raise ValueError(f"unknown concept type {concept_type!r}")
        if not 1 <= len(files) <= MAX_REFERENCES:
            raise ValueError(f"a concept needs 1 to {MAX_REFERENCES} reference images, got {len(files)}")
        keys = concept_panel_keys(concept_type, "both")
        sizes = _sizes([data for _, data in files])

        def make(rels: list[str]) -> Project:
            return Project(name=name, input_images=rels, input_sizes=sizes,
                           bible=ConceptBible(concept_type=concept_type),
                           panels=[Panel(key=k) for k in keys],
                           options=RunOptions(style_mode="varied", alt_style_share=0.4, include_sheet=False,
                                              reg_images=True))
        return self._create(name, [(f"ref{i}", fn, data) for i, (fn, data) in enumerate(files, start=1)], make)

    def create_import(self, name: str, kind: str, files: list[tuple[str, ImageData]],
                      rating: str = "safe") -> tuple[Project, list[str]]:
        """A project from existing images (design 2026-12-09): each readable, new image becomes an approved
        imported dataset item, import/iNNN.png. Returns the project and "file: reason" per skipped file (also kept
        in Project.import_skipped). The tagger, the references and the bible follow in worker jobs
        (Pipeline.tag_imports, Pipeline.analyze)."""
        if kind not in IMPORT_KINDS:
            raise ValueError(f"unknown project kind {kind!r}")
        d = self.dir(name)
        if d.exists():
            raise FileExistsError(name)
        if kind == "character":
            project = Project(name=name, source="import", panels=[], rating=rating)
        else:  # as create_concept: varied styles, no mannequin sheet in the dataset, regularization on
            project = Project(name=name, source="import", rating=rating, bible=ConceptBible(concept_type=kind),
                              panels=[Panel(key=k) for k in concept_panel_keys(kind, "both")],
                              options=RunOptions(style_mode="varied", alt_style_share=0.4, include_sheet=False,
                                                 reg_images=True))
        try:
            for sub in (*SUBDIRS, "import"):
                (d / sub).mkdir(parents=True)
            staged, skipped = _stage(d / "import", files)
            _commit(d, project, staged, skipped)
            if not project.shots:
                raise ValueError("none of the files is a usable image: " + "; ".join(skipped))
            self.save(project)
        except BaseException:
            shutil.rmtree(d, ignore_errors=True)
            raise
        return project, skipped

    def create_translation(self, name: str, kind: str, info: LoraInfo, rating: str = "safe") -> Project:
        """A project drawn by an old LoRA (design 2026-12-13). The bible is suggested from the file's training tags
        at once: there is nothing to analyze."""
        if kind not in IMPORT_KINDS:
            raise ValueError(f"unknown project kind {kind!r}")
        s = suggest(kind, info.counts, info.trigger)
        lora = SourceLora(file=info.file, trigger=info.trigger, extra=s.extra, tags=snapshot(info.counts))
        if kind == "character":
            bible = CharacterBible(trigger=default_trigger(name), subject="1boy" if s.genders == "men" else "1girl",
                                   tags=[Tag(name=t, category=classify(t)) for t in s.core])
            options = RunOptions(include_sheet=False)
        else:
            bible = ConceptBible(concept_type=kind, trigger=default_trigger(name, "cpt"), tags=s.core,
                                 seen_tags=s.seen, people=s.people, genders=s.genders,
                                 camera="pov" if s.pov else "scene", viewer=CastSlot(gender=s.viewer))
            options = RunOptions(include_sheet=False, style_mode="varied", alt_style_share=0.4, reg_images=True)
            options.subject_pool = {**options.subject_pool, "gender": list(GENDERS[s.genders])}
        return self._create(name, [], lambda _: Project(name=name, source="lora", source_lora=lora, panels=[],
                                                        rating=rating, stage=Stage.BIBLE, bible=bible,
                                                        options=options))

    def add_imports(self, name: str, files: list[tuple[str, ImageData]]) -> tuple[list[str], list[str]]:
        """More images for an imported dataset: (new item ids, "file: reason" per skipped file). The images are
        decoded and written outside the project lock (minutes for a big upload); the lock is held only to number
        and record them."""
        if self.load(name).source != "import":
            raise ValueError("only imported datasets take more images")
        staged, skipped = _stage(self.dir(name) / "import", files)
        try:
            with self.lock(name):
                p = self.load(name)
                new = _commit(self.dir(name), p, staged, skipped)
                self.save(p)
        finally:
            for x in staged:  # a copy of an image imported meanwhile, or a failed commit: its temp file goes
                x.tmp.unlink(missing_ok=True)
        return new, skipped

    def _create(self, name: str, files: list[tuple[str, str, bytes]], make: Callable[[list[str]], Project]) -> Project:
        """Write input/<stem><ext> for each (stem, filename, data), then the project make(paths) returns; nothing is
        left behind if anything fails."""
        d = self.dir(name)
        if d.exists():
            raise FileExistsError(name)
        try:
            for sub in SUBDIRS:
                (d / sub).mkdir(parents=True)
            rels = []
            for stem, filename, data in files:
                suffix = Path(filename).suffix.lower()
                if suffix not in IMAGE_SUFFIXES:
                    suffix = ".png"
                (d / "input" / f"{stem}{suffix}").write_bytes(data)
                rels.append(f"input/{stem}{suffix}")
            project = make(rels)
            self.save(project)
        except BaseException:
            shutil.rmtree(d, ignore_errors=True)
            raise
        return project

    def load(self, name: str) -> Project:
        path = self.dir(name) / "project.json"
        with self.lock(name):
            text = _retry(lambda: path.read_text(encoding="utf-8"))
        return Project.model_validate_json(text)

    def save(self, project: Project) -> None:
        d = self.dir(project.name)
        tmp = d / "project.json.tmp"
        with self.lock(project.name):
            tmp.write_text(project.model_dump_json(indent=2), encoding="utf-8")
            _retry(lambda: os.replace(tmp, d / "project.json"))

    def update(self, name: str, fn: Callable[[Project], T]) -> T:
        with self.lock(name):
            project = self.load(name)
            result = fn(project)
            self.save(project)
            return result

    def delete(self, name: str) -> None:
        """Delete a project for good. The folder is first renamed to a hidden tombstone (atomic: if a file is held
        open the rename fails and the project stays whole), then removed; what cannot be removed now goes on the next
        start. FileNotFoundError when there is no such folder."""
        d = self.dir(name)
        with self.lock(name):
            if not d.is_dir():
                raise FileNotFoundError(name)
            tomb = self.root / f"{TOMBSTONE}{name}-{uuid.uuid4().hex[:8]}"
            _retry(lambda: os.replace(d, tomb))
        shutil.rmtree(tomb, ignore_errors=True)

    def names(self) -> list[str]:
        return sorted(
            d.name for d in self.root.iterdir() if NAME_RE.fullmatch(d.name) and (d / "project.json").is_file()
        )


def _sizes(images: list[bytes]) -> list[tuple[int, int] | None]:
    """Each reference's (w, h) as shown (EXIF rotation applied, as ComfyUI and the browser do): a POV keeps its
    reference's shape. None for one that cannot be read (the upload never checked the contents; its POV canvas then
    falls back to the people count)."""
    return [_size(data) for data in images]


def _size(data: bytes) -> tuple[int, int] | None:
    try:
        with Image.open(io.BytesIO(data)) as im:
            return ImageOps.exif_transpose(im).size
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


def _pixels(im: Image.Image) -> str:
    return hashlib.sha256(repr((im.mode, im.size)).encode() + im.tobytes()).hexdigest()


ImageData = bytes | BinaryIO  # an upload's bytes, or its file (read one at a time: 300 photos never sit in memory)
MAX_SIDE = 2048  # imported images are shrunk to this: training uses ~1 MP, an edit reference no more than this


@dataclass
class _Staged:
    filename: str
    digest: str
    tmp: Path


def _stage(folder: Path, files: list[tuple[str, ImageData]]) -> tuple[list[_Staged], list[str]]:
    """Outside any lock: decode each file (EXIF rotation applied), shrink it to MAX_SIDE, hash its pixels and write
    it as a temp PNG in folder. Returns the staged images (copies within the upload dropped) and "file: reason" per
    skipped file."""
    staged: list[_Staged] = []
    skipped: list[str] = []
    try:
        for filename, data in files:
            try:
                with Image.open(io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else data) as im:
                    im = ImageOps.exif_transpose(im)  # a phone photo stands as it is shown
                    im = im.convert("RGBA" if "A" in im.getbands() or "transparency" in im.info else "RGB")
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                skipped.append(f"{filename}: not a readable image")
                continue
            if max(im.size) > MAX_SIDE:
                im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
            digest = _pixels(im)
            if any(x.digest == digest for x in staged):
                skipped.append(f"{filename}: already in the dataset")
                continue
            tmp = folder / f".tmp-{uuid.uuid4().hex}.png"
            try:
                im.save(tmp, "PNG")
            except OSError as e:
                raise ValueError(f"could not write {filename}: {e}") from e
            staged.append(_Staged(filename, digest, tmp))
    except BaseException:
        for x in staged:
            x.tmp.unlink(missing_ok=True)
        raise
    return staged, skipped


def _commit(d: Path, project: Project, staged: list[_Staged], skipped: list[str]) -> list[str]:
    """Under the project lock: number the staged images that are not already imported (same pixels), move them to
    import/iNNN.png and append them as approved imported items. Copies go to `skipped`. Returns the new ids."""
    seen = {s.digest for s in project.shots if s.imported and s.digest}
    n = max([project.import_count,
             *(int(m.group(1)) for s in project.shots if (m := re.fullmatch(r"i(\d+)", s.id)))])
    new = []
    for x in staged:
        if x.digest in seen:
            skipped.append(f"{x.filename}: already in the dataset")
            continue
        seen.add(x.digest)
        n += 1
        sid = f"i{n:03d}"
        _retry(lambda: os.replace(x.tmp, d / "import" / f"{sid}.png"))
        project.shots.append(Shot(id=sid, imported=True, digest=x.digest, **{a: UNKNOWN for a in AXIS_ORDER},
                                  approved="import",
                                  candidates=[Candidate(id="import", seed=0, status="done", path=f"import/{sid}.png")]))
        new.append(sid)
    project.import_count = n
    project.import_skipped = list(skipped)
    return new
