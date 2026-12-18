"""The plan settings (design 2026-12-14-plan-check): which values of the shot plan suit this LoRA. Each is planned
normally, rarely (a quarter as often) or never. Only planning looks at them: a project's axes stay complete for
dropdowns, prompts, captions and coverage, and a value the user picks by hand always wins."""
from __future__ import annotations

import random
from collections import Counter
from dataclasses import replace
from itertools import combinations

from .models import Project, Shot
from .shotlist import _NO_OUTFIT_FRAMINGS, _SWAP_AXES, _needed, _repair, apportion, fit_row, is_incompatible
from .vocab import AxisValue


def _completes(axes: dict, row: dict) -> bool:
    """Whether some valid shot has these values."""
    if is_incompatible(row):
        return False
    axis = next((a for a in axes if a not in row), None)
    return axis is None or any(_completes(axes, row | {axis: v}) for v in axes[axis])


def _applies(p: Project, axis: str, values) -> bool:
    """Whether the axis has settings that leave a choice. Views relabelled or a camera changed since can leave an axis
    one value, or only "never" ones: it is planned as if it had none."""
    return (bool(p.plan_fit.values.get(axis)) and len(values) > 1
            and any(p.plan_fit.factor(axis, v) for v in values))


def fitted_axes(p: Project, axes: dict[str, dict[str, AxisValue]], keep: tuple[str | None, str | None] = (None, None),
                ignore: tuple[str, ...] = ()) -> dict[str, dict[str, AxisValue]] | None:
    """The axes as the settings leave them: no "never" value, "rarely" ones lighter, and none that no valid shot has
    any more (full body only: no peace sign). keep: an (axis, value) that stays whatever the settings say; ignore: axes
    whose settings do not count. None when nothing valid is left."""
    fit = p.plan_fit
    out = {}
    for axis, values in axes.items():
        out[axis] = dict(values)
        if axis in ignore or not _applies(p, axis, values):
            continue
        for key, v in values.items():
            if (f := fit.factor(axis, key)) < 1 and (axis, key) != keep:
                out[axis][key] = replace(v, weight=v.weight * f)
                if not f:
                    del out[axis][key]
    out = {a: {v: x for v, x in values.items() if _completes(out, {a: v})} for a, values in out.items()}
    return out if all(out.values()) and (keep[0] is None or keep[1] in out[keep[0]]) else None


def plan_axes(p: Project, axes: dict[str, dict[str, AxisValue]],
              keep: tuple[str | None, str | None] = (None, None)) -> dict[str, dict[str, AxisValue]]:
    """What plans, fill-in shots and top-ups choose from; without settings the axes themselves. keep: the (axis, value)
    a fill-in shot must have. Where settings clash with it, or leave nothing, those of as few axes as possible are
    ignored."""
    have = [a for a, values in axes.items() if _applies(p, a, values)]
    for n in range(len(have)):
        for ignore in combinations(have, n):
            if (out := fitted_axes(p, axes, keep, ignore)) is not None:
                return out
    return axes


def plan_outfits(p: Project) -> list[str]:
    """The alternative outfits in the order the planner deals them out: a "rarely" one once per four rounds."""
    looks = p.options.alt_outfits
    if not p.plan_fit.values.get("outfit"):
        return looks
    often = [x for x in looks if p.plan_fit.factor("outfit", x) == 1]
    return often * 4 + [x for x in looks if 0 < p.plan_fit.factor("outfit", x) < 1]


def offered(p: Project) -> dict[str, list[str]]:
    """What can be set: every axis with a choice, and a character's alternative outfits."""
    from .kinds import kind_of  # local: the kinds import this module
    out = {a: list(values) for a, values in kind_of(p).axes(p).items() if len(values) > 1}
    if p.kind == "character" and p.options.outfit_mode == "varied" and p.options.alt_outfits:
        out["outfit"] = list(dict.fromkeys(p.options.alt_outfits))
    return out


def set_fit(p: Project, values: dict[str, dict[str, str]]) -> None:
    """Store the settings ("normal" clears one). A value that is not offered now (an angle no view shows any more, an
    outfit taken off the list) keeps what it had. ValueError when they leave no plan."""
    from .kinds import kind_of
    offer = offered(p)
    for axis, row in values.items():
        if axis not in offer:
            raise ValueError(f"the plan has no {axis} to choose")
        if bad := [v for v in row if v not in offer[axis]]:
            raise ValueError(f"unknown {axis}: {bad[0]}")
    new = {}
    for axis in dict.fromkeys([*p.plan_fit.values, *offer]):
        row = {v: f for v, f in p.plan_fit.values.get(axis, {}).items() if v not in offer.get(axis, [])}
        row |= {v: f for v, f in values.get(axis, {}).items() if f != "normal"}
        if row:
            new[axis] = row
    p.plan_fit.values = new
    for axis, keys in offer.items():
        if axis != "outfit" and all(p.plan_fit.factor(axis, v) < 1 for v in keys):
            raise ValueError(f"leave at least one {axis} on normal")
    factors = {p.plan_fit.factor("outfit", v) for v in offer.get("outfit", [])}
    if 1 not in factors and 0.25 in factors:  # compared with each other only: they would be as frequent as before
        raise ValueError("leave at least one outfit on normal, or set them all to never")
    if fitted_axes(p, kind_of(p).axes(p)) is None:
        raise ValueError("no shot can be planned with these settings: the values left do not go together")


def _surplus(p: Project, axis: str, values: dict[str, AxisValue], used: Counter, mine: list[str | None],
             rng: random.Random) -> set[int]:
    """Which of my shots (their values on this axis) must get another value: each "never" one, and as many of a
    "rarely" one as are planned above its share."""
    total = sum(used[v] for v in values)
    share = Counter(apportion(list(values.values()), total)) if values else Counter()
    out = {i for i, v in enumerate(mine) if v is not None and v not in values}
    for v in values:
        if p.plan_fit.factor(axis, v) < 1:
            have = [i for i, x in enumerate(mine) if x == v]
            out |= set(rng.sample(have, min(len(have), max(0, used[v] - share[v]))))
    return out


def replan(p: Project, rng: random.Random) -> list[str]:
    """Bring the shots that have no images yet in line with the settings, changing as little as possible. Shots with
    images, sheet panels and imports are never changed. Returns the ids of the changed shots."""
    from .kinds import kind_of
    k = kind_of(p)
    axes = plan_axes(p, k.axes(p))
    planned = [s for s in p.shots if s.panel is None and not s.imported and not s.rejected]
    free = [s for s in planned if not s.candidates]
    before = {s.id: s.model_copy() for s in free}
    used = {a: Counter(getattr(s, a) for s in planned) for a in axes}
    rows = [{a: getattr(s, a) for a in axes} for s in free]
    drop = {a: _surplus(p, a, axes[a], used[a], [r[a] for r in rows], rng) for a in axes}
    for i in sorted(set().union(*drop.values())):
        new = fit_row({a: None if i in drop[a] else v for a, v in rows[i].items()}, axes, used, rng)
        for a in axes:
            used[a][rows[i][a]] -= 1
            used[a][new[a]] += 1
        rows[i] = new
    if any(drop.values()):
        _repair(rows, rng, pair=k.pair(p), swap_axes=tuple(a for a in _SWAP_AXES if len(axes[a]) > 1))
    for s, row in zip(free, rows):
        for a, v in row.items():
            setattr(s, a, v)
    _replan_outfits(p, planned, free, rng)
    for s in free:
        if s.framing in _NO_OUTFIT_FRAMINGS and before[s.id].framing not in _NO_OUTFIT_FRAMINGS and (
                s.outfit in p.options.alt_outfits):  # became a close-up: the clothes are not visible
            s.outfit = None
    return [s.id for s in free if s != before[s.id]]


def _replan_outfits(p: Project, planned: list[Shot], free: list[Shot], rng: random.Random) -> None:
    """The same for the alternative outfits; one the user typed into a row is theirs."""
    listed = p.options.alt_outfits
    looks = {x: AxisValue(x, "", "", p.plan_fit.factor("outfit", x)) for x in listed if p.plan_fit.factor("outfit", x)}
    used = Counter(s.outfit for s in planned)
    dressed = [s for s in free if s.outfit in listed]
    for i in sorted(_surplus(p, "outfit", looks, used, [s.outfit for s in dressed], rng)):
        s = dressed[i]
        used[s.outfit] -= 1
        s.outfit = _needed(looks, Counter({x: used[x] for x in looks}), list(looks), rng) if looks else None
        used[s.outfit] += 1


def fit_notes(p: Project, s: Shot) -> list[str]:
    """The values of a shot with images that the settings say never to plan: the review page marks it."""
    if s.imported or s.panel is not None or s.rejected or not s.candidates:
        return []
    from .kinds import kind_of
    axes = kind_of(p).axes(p)
    return [v.replace("_", " ") for a in p.plan_fit.values if a == "outfit" or _applies(p, a, axes.get(a, {}))
            if (v := getattr(s, a, None)) and p.plan_fit.factor(a, v) == 0]
