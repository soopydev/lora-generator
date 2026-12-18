"""Knowledge base (design 2026-12-13): short entries that explain a concept to the AI, one set for all projects in
<projects>/_knowledge/. Entries are found by tag; their example images are copies, so deleting a project breaks none."""
from __future__ import annotations

import io
import json
import os
import threading
import uuid
from pathlib import Path

from PIL import Image, ImageOps
from pydantic import Field, field_validator

from .export import flatten_on_white
from .models import _Model
from .store import _retry
from .tags import split_tags

KNOWLEDGE_DIR = "_knowledge"
MAX_ENTRIES = 3   # per question: an 8B model loses the question behind more
MAX_IMAGES = 2    # per entry
_SIDE = 768       # longest side of an example image


class KnowledgeError(ValueError):
    pass


class Entry(_Model):
    id: str
    tags: list[str]
    look: str           # what it looks like
    unlike: str = ""    # what it is easily confused with, and the difference
    images: list[str] = Field(default_factory=list)  # file names in the knowledge folder

    @field_validator("tags")
    @classmethod
    def _clean_tags(cls, tags: list[str]) -> list[str]:
        if not (tags := split_tags(", ".join(tags))):
            raise ValueError("enter at least one tag: entries are found by their tags")
        return tags

    @field_validator("look", "unlike")
    @classmethod
    def _one_line(cls, text: str) -> str:
        return " ".join(text.split()).rstrip(".")

    @field_validator("look")
    @classmethod
    def _says_something(cls, look: str) -> str:
        if not look:
            raise ValueError("describe what it looks like")
        return look

    def text(self) -> str:
        return f"{self.tags[0]}: {self.look}." + (f" Do not confuse it with {self.unlike}." if self.unlike else "")


class KnowledgeStore:
    def __init__(self, root: Path | str):
        self.root = Path(root) / KNOWLEDGE_DIR
        self._lock = threading.RLock()

    @property
    def _file(self) -> Path:
        return self.root / "entries.json"

    def entries(self) -> list[Entry]:
        """By first tag. A damaged file raises KnowledgeError: saving over it would lose every entry."""
        with self._lock:
            if not self._file.exists():
                return []
            text = _retry(lambda: self._file.read_text(encoding="utf-8"))
        try:
            return sorted((Entry.model_validate(e) for e in json.loads(text)["entries"]), key=lambda e: e.tags[0])
        except (ValueError, KeyError, TypeError) as e:
            raise KnowledgeError(f"the knowledge file {self._file} is damaged: repair it, or delete it to start "
                                 "again") from e

    def get(self, eid: str) -> Entry | None:
        return next((e for e in self.entries() if e.id == eid), None)

    def for_tags(self, tags: list[str], limit: int = MAX_ENTRIES) -> list[Entry]:
        """The entries linked to the tags, in the order of the tags, each once."""
        entries, out = self.entries(), []
        for t in split_tags(", ".join(tags)):
            out += [e for e in entries if t in e.tags and e not in out]
        return out[:limit]

    def _write(self, entries: list[Entry]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self._file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"entries": [e.model_dump() for e in entries]}, indent=2, ensure_ascii=False),
                       encoding="utf-8")
        _retry(lambda: os.replace(tmp, self._file))

    def save(self, tags: str, look: str, unlike: str = "", eid: str | None = None, add: list[bytes] = (),
             drop: list[str] = ()) -> Entry:
        """Add an entry, or change the one named eid (KeyError when it is gone). add: example images to copy in; drop:
        names of its images to delete. ValueError: nothing is saved."""
        with self._lock:
            entries = self.entries()
            old = next((e for e in entries if e.id == eid), None)
            if eid is not None and old is None:
                raise KeyError(eid)
            keep = [x for x in old.images if x not in drop] if old else []
            entry = Entry(id=eid or f"k{uuid.uuid4().hex[:8]}", tags=split_tags(tags), look=look, unlike=unlike)
            if len(keep) + len(add) > MAX_IMAGES:
                raise ValueError(f"an entry takes at most {MAX_IMAGES} example images")
            pictures = [_example(data) for data in add]  # all readable before anything is written
            self.root.mkdir(parents=True, exist_ok=True)
            for im in pictures:
                name = f"{entry.id}_{uuid.uuid4().hex[:6]}.png"
                im.save(self.root / name, "PNG")
                keep.append(name)
            entry.images = keep
            self._write([*(e for e in entries if e.id != entry.id), entry])
            self._unlink(x for x in (old.images if old else []) if x not in keep)
            return entry

    def delete(self, eid: str) -> None:
        with self._lock:
            entries = self.entries()
            self._write([e for e in entries if e.id != eid])
            self._unlink(x for e in entries if e.id == eid for x in e.images)

    def _unlink(self, names) -> None:
        for n in names:
            try:
                (self.root / n).unlink(missing_ok=True)
            except OSError:  # held open: an orphan file does no harm
                pass

    def image(self, name: str) -> Path | None:
        """An entry's image by file name; None for anything else."""
        return self.root / name if any(name in e.images for e in self.entries()) else None


def _example(data: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(data)) as im:
            out = flatten_on_white(ImageOps.exif_transpose(im))
            out.thumbnail((_SIDE, _SIDE), Image.LANCZOS)
            return out
    except (OSError, ValueError, Image.DecompressionBombError) as e:
        raise ValueError(f"not a usable image: {e}") from e
