"""List default tags the WD14 tagger does not know.

uv run python tools/tag_check.py [--csv PATH]   (or set CHARGEN_TAGGER_CSV to the CSV's path)

Captions keep only the tags the tagger reports (captions.py), so a pose, hair style or outfit tag it does not know
never reaches a caption. Checks the tagger-captioned lists only: pose tags, hair styles, outfits (shared and per
gender) and alt outfits. Age, body and skin words are prompt descriptors and are not checked.
Exit code 1 if any tag is unknown, 2 if the CSV is missing.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

from chargen.concept_vocab import DEFAULT_SUBJECT_POOL
from chargen.tags import normalize, split_tags
from chargen.vocab import AXES, DEFAULT_ALT_OUTFITS

# wd-eva02-large-tagger-v3.csv in ComfyUI-WD14-Tagger's models folder
DEFAULT_CSV = os.environ.get("CHARGEN_TAGGER_CSV")
CHECKED_DIMS = ("hair_style", "outfit")


def known_tags(path: Path) -> set[str]:
    with path.open(encoding="utf-8") as f:  # tag_id,name,category,count; names use underscores
        return {normalize(row["name"]) for row in csv.DictReader(f)}


def checked_tags() -> dict[str, list[str]]:
    """tag -> where it is used."""
    out: dict[str, list[str]] = {}
    for key, value in AXES["pose"].items():
        for t in split_tags(value.tag):
            out.setdefault(t, []).append(f"pose {key}")
    for dim, values in DEFAULT_SUBJECT_POOL.items():
        if dim.partition(":")[0] in CHECKED_DIMS:
            for v in values:
                for t in split_tags(v):
                    out.setdefault(t, []).append(f"pool {dim}")
    for v in DEFAULT_ALT_OUTFITS:
        for t in split_tags(v):
            out.setdefault(t, []).append("alt outfit")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="the WD14 tagger's selected-tags CSV")
    a = ap.parse_args()
    if a.csv is None or not a.csv.is_file():
        print(f"tagger CSV not found: {a.csv} (pass --csv or set CHARGEN_TAGGER_CSV)", file=sys.stderr)
        sys.exit(2)
    known = known_tags(a.csv)
    unknown = {t: where for t, where in checked_tags().items() if t not in known}
    for t, where in sorted(unknown.items()):
        print(f"unknown: {t!r}  ({', '.join(where)})")
    print(f"{len(unknown)} unknown tag(s)")
    sys.exit(1 if unknown else 0)


if __name__ == "__main__":
    main()
