"""Imported character datasets (design 2026-12-09): no sheet; shots are edits of the chosen imported images."""
from __future__ import annotations

from ..bible import build_bible
from ..dataset import reference_views, shared_tags
from ..poses import has_skeleton
from ..prompts import POSE_REF
from ..rating import minor_tags
from ..refs import Ref
from ..tags import split_tags
from ..vocab import AXES
from .character import CharacterKind

_VIEW_WORDS = {"back": ", seen from behind", "side": ", seen from the side", "": ""}
# the shot vocabulary's tags (full body, from behind, smile, white background, ...): per image, never the look
_SHOT_TAGS = {t for values in AXES.values() for v in values.values() for t in split_tags(v.tag)}


class ImportedCharacterKind(CharacterKind):
    def panel_keys(self, p):
        return []

    def sheet_shots(self, p):
        return []

    def analyze_inputs(self, p):
        return p.inputs()[:1]  # build_bible reads the first description only: the tags come from every image

    def build_bible(self, p, results):
        """The look most imported images share (the tagger read them on import; untagged ones do not count), else
        the first reference's tags; the VLM's sentences from the first reference. Shot vocabulary (framing, angle,
        pose, expression, background) varies per image and is never part of the look. A minor the tagger read counts
        whatever the project's rules make of it."""
        read = [[*c.tags, *minor_tags(c.read)] for s in p.shots if s.imported and not s.rejected
                and (c := s.candidate(s.approved) if s.approved else None) is not None and c.tags]
        tags = shared_tags(read) or split_tags(results[0][0])
        return build_bible(", ".join(t for t in tags if t not in _SHOT_TAGS), results[0][1])

    def shot_refs(self, p, shot):
        """The references, the one whose view matches the shot first (spike V2: the angle-matched panel leads);
        a pose guide first when the pose needs one, then only two references."""
        views = reference_views(p)
        if not views:  # an edit with no image of the character would draw anyone
            raise ValueError("no reference images: choose them on the dataset page")
        want = shot.angle if shot.angle in ("back", "side") else ""
        order = sorted(range(len(views)), key=lambda i: views[i] != want)
        refs = [Ref(f"ref{i + 1}", f"an existing image of the character{_VIEW_WORDS[views[i]]}", source=i)
                for i in order]
        return [POSE_REF, *refs[:2]] if has_skeleton(shot.pose, shot.framing) else refs


IMPORTED_CHARACTER = ImportedCharacterKind()
