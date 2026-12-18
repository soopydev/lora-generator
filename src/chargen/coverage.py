"""Compare approved dataset images against the shot plan: per axis value, and per image via its tags."""
from __future__ import annotations

import math

from .concept_vocab import pool_values
from .models import Candidate, Panel, Project
from .tags import split_tags
from .vocab import AXES, AXIS_ORDER, PANEL_AS_SHOT

_MULTIPLE = {"multiple girls", "2girls", "3girls", "multiple boys", "2boys", "multiple others", "multiple views"}
_PLAIN = {"simple background", "white background", "grey background"}
_CROPPED = {"close-up", "portrait", "upper body", "cowboy shot"}


def plain_instead(background: str, tags: list[str]) -> bool:
    """The tagger reads a plain background where the plan has a scene (an unknown key: a concept's fixed setting)."""
    bg = AXES["background"].get(background)
    return (bg is None or "simple background" not in split_tags(bg.tag)) and bool(set(tags) & _PLAIN)


def plan_mismatches(plan: dict, tags: list[str], people: int = 1) -> list[str]:
    """Where the WD tagger's reading of an image contradicts its plan (spike 1/2: renders do not always
    follow it). Only checks the tagger is reliable on; an empty tag list means nothing to compare. plan needs framing,
    angle and background; people is how many persons the plan asks for."""
    if not tags:
        return []
    t = set(tags)
    problems = []
    if people == 1 and t & _MULTIPLE:
        problems.append("more than one person")
    if plan["angle"] == "back" and "from behind" not in t:
        problems.append("not seen from behind")
    if plan["angle"] == "side" and not t & {"from side", "profile"}:
        problems.append("not a side view")
    if plan["framing"] != "full_body" and "full body" in t:
        problems.append(f"full body instead of {plan['framing'].replace('_', ' ')}")
    if plan["framing"] == "full_body" and "full body" not in t and t & _CROPPED:
        problems.append("cropped instead of full body")
    if plain_instead(plan["background"], tags):
        problems.append(f"plain background instead of {plan['background']}")
    return problems


def candidate_mismatches(item, cand: Candidate) -> list[str]:
    """For a Shot or a Panel (panels are judged against the shot they become in the dataset)."""
    plan = PANEL_AS_SHOT[item.key] if isinstance(item, Panel) else {a: getattr(item, a) for a in AXIS_ORDER}
    return plan_mismatches(plan, cand.tags)


def _kind(project: Project):
    from .kinds import kind_of  # local: kinds.character imports this module
    return kind_of(project)


def coverage(project: Project, axes: dict | None = None) -> dict[str, list[dict]]:
    """Approved vs. planned per value of each shot axis (the project kind's axes unless given)."""
    axes = axes if axes is not None else _kind(project).axes(project)
    shots = [s for s in project.shots if s.panel is None]
    result: dict[str, list[dict]] = {}
    for axis, values in axes.items():
        if len(values) < 2:  # a pinned axis (an action's pose) is always covered
            continue
        rows = []
        for key in values:
            planned = sum(1 for s in shots if getattr(s, axis) == key)
            approved = sum(1 for s in shots if getattr(s, axis) == key and not s.rejected and s.approved_path())
            if planned or approved:
                rows.append({"value": key, "planned": planned, "approved": approved,
                             "thin": approved < math.ceil(planned * 0.6)})
        result[axis] = rows
    if project.kind == "concept":
        result |= _cast_coverage(project, shots) | _viewer_coverage(project, shots)
    return result


def _viewer_coverage(project: Project, shots: list) -> dict[str, list[dict]]:
    """POV: the genders of the viewers whose hands show ("viewer.gender"): they decide the hands drawn and the
    caption's count tags (elsewhere the viewer appears nowhere)."""
    from .concept_prompts import is_pov, viewer_shows  # concept_prompts imports this module
    if not is_pov(project):
        return {}
    people = [(s.viewer.gender, bool(not s.rejected and s.approved_path())) for s in shots
              if s.viewer and viewer_shows(project, s)]
    rows = []
    for v in dict.fromkeys(g for g, _ in people):
        planned = sum(1 for g, _ in people if g == v)
        approved = sum(1 for g, ok in people if g == v and ok)
        rows.append({"value": v, "planned": planned, "approved": approved,
                     "thin": approved < math.ceil(planned * 0.6)})
    return {"viewer.gender": rows} if rows else {}


CAST_DIMS = ("gender", "age", "body", "skin", "hair_color", "hair_style")  # outfit: free text, not worth counting


def _cast_coverage(project: Project, shots: list) -> dict[str, list[dict]]:
    """Per pool trait value: how many planned / approved people have it (keys "cast.<trait>")."""
    out = {}
    for dim in CAST_DIMS:
        people = [(getattr(c, dim), bool(not s.rejected and s.approved_path())) for s in shots for c in s.cast
                  if not c.is_character()]  # a cast character's look is its sheet's, not a pool trait
        values = list(dict.fromkeys([*pool_values(project.options.subject_pool, dim), *(v for v, _ in people if v)]))
        rows = []
        for v in values:
            planned = sum(1 for x, _ in people if x == v)
            approved = sum(1 for x, ok in people if x == v and ok)
            if planned or approved:
                rows.append({"value": v, "planned": planned, "approved": approved,
                             "thin": approved < math.ceil(planned * 0.6)})
        if rows:
            out[f"cast.{dim}"] = rows
    return out


def warnings(cov: dict[str, list[dict]], project: Project | None = None) -> list[str]:
    # cast traits keep their coverage rows but raise no warnings: with a dozen traits they would bury the rest
    out = [f"only {r['approved']}/{r['planned']} approved for {axis} = {r['value']}"
           for axis, rows in cov.items() if not axis.startswith(("cast.", "viewer.")) for r in rows if r["thin"]]
    if project is not None:
        # coverage counts the plan; an approved image that contradicts its plan does not really cover it
        bad = [s.id for s in project.shots if s.panel is None and not s.rejected and s.approved_path()
               and _kind(project).mismatches(project, s, s.candidate(s.approved))]
        if bad:
            out.append(f"{len(bad)} approved image{'s' if len(bad) > 1 else ''} contradict their plan: {', '.join(bad)}")
    return out
