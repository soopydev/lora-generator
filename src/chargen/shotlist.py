"""Seeded shot-list sampling with coverage constraints (not a Cartesian product)."""
from __future__ import annotations

import math
import random
import re
from collections import Counter
from typing import Callable

from .models import Project, RunOptions, Shot
from .vocab import AXES, INCOMPATIBLE, INCOMPATIBLE_IF, AxisValue

# One incompatible row costs more than any achievable number of duplicate pairs (lexicographic cost).
_INCOMPATIBLE_COST = 1000
# Clothing is not visible in these framings, so they never get an alternate outfit.
_NO_OUTFIT_FRAMINGS = {"close_up"}


def apportion(values: list[AxisValue], n: int) -> list[str]:
    """Largest-remainder apportionment: each value appears in proportion to its weight."""
    total = sum(v.weight for v in values)
    raw = [v.weight / total * n for v in values]
    counts = [int(r) for r in raw]
    order = sorted(range(len(values)), key=lambda i: raw[i] - counts[i], reverse=True)
    for i in order[: n - sum(counts)]:
        counts[i] += 1
    out: list[str] = []
    for v, c in zip(values, counts):
        out.extend([v.key] * c)
    return out


def is_incompatible(row: dict) -> bool:
    return any(all(row.get(a) == v for a, v in rule.items()) for rule in INCOMPATIBLE)         or any(rule(row) for rule in INCOMPATIBLE_IF)


_RESTARTS = 4
# Restarts allowed while a plan still has incompatible rows. 27 poses with tight limits (art-guide vocabulary) left
# some counts invalid after 4 restarts although valid plans exist; plans valid within _RESTARTS are unchanged.
_MAX_RESTARTS = 30


PAIR = ("pose", "angle")  # character plans: no pose repeated from the same angle
_SWAP_AXES = ("pose", "angle", "framing", "expression")


def _min_repeat(columns: dict[str, list[str]], axes: dict, pair: tuple[str, str]) -> int:
    """Lower bound on the max repeat of a pair (e.g. pose+angle): each value of the second axis, over the values of
    the first axis allowed with it."""
    first, second = pair
    allowed = {v: sum(not is_incompatible({first: f, second: v}) for f in axes[first]) for v in axes[second]}
    col = columns[second]
    return max(math.ceil(c / allowed[v]) for v, c in Counter(col).items()) if col else 0


def _cost(rows: list[dict], pair: tuple[str, str] = PAIR) -> int:
    """The same lexicographic cost _repair minimises: incompatible rows first, then pair clashes."""
    pairs = Counter(_pair(r, pair) for r in rows)
    return _INCOMPATIBLE_COST * sum(is_incompatible(r) for r in rows) + sum(_clash(c) for c in pairs.values())


def _clash(count: int) -> int:
    """Number of row pairs sharing one pose+angle combination."""
    return count * (count - 1) // 2


def _pair(row: dict, pair: tuple[str, str] = PAIR) -> tuple[str, str]:
    return row[pair[0]], row[pair[1]]


def _repair(rows: list[dict], rng: random.Random, max_passes: int = 50, pair: tuple[str, str] = PAIR,
            swap_axes: tuple[str, ...] = _SWAP_AXES) -> None:
    """Local search over value swaps between rows; swaps keep every axis's value counts unchanged.

    Cost is lexicographic: incompatible rows first, then rows sharing a pose+angle pair, counted as
    c*(c-1)/2 per pair so repeats spread evenly instead of piling up. Above ~40 shots duplicates are
    unavoidable (12 poses, and the largest angle share exceeds 12), so they are minimised, not forbidden.
    A swap is kept only if it strictly lowers the cost, so the search always terminates."""
    n = len(rows)
    key = lambda r: _pair(r, pair)
    pairs = Counter(key(r) for r in rows)

    def bad(i: int) -> bool:
        return is_incompatible(rows[i]) or pairs[key(rows[i])] > 1

    def try_swap(i: int, j: int, axis: str) -> bool:
        a, b = rows[i], rows[j]
        if a[axis] == b[axis]:
            return False
        old_pairs, old_inc = (key(a), key(b)), is_incompatible(a) + is_incompatible(b)
        a[axis], b[axis] = b[axis], a[axis]
        new_pairs = (key(a), key(b))
        touched = set(old_pairs) | set(new_pairs)
        old_dup = sum(_clash(pairs[p]) for p in touched)
        for p in old_pairs:
            pairs[p] -= 1
        for p in new_pairs:
            pairs[p] += 1
        new_dup = sum(_clash(pairs[p]) for p in touched)
        delta = _INCOMPATIBLE_COST * (is_incompatible(a) + is_incompatible(b) - old_inc) + new_dup - old_dup
        if delta < 0:
            return True
        for p in new_pairs:
            pairs[p] -= 1
        for p in old_pairs:
            pairs[p] += 1
        a[axis], b[axis] = b[axis], a[axis]
        return False

    for _ in range(max_passes):
        improved = False
        for i in [i for i in range(n) if bad(i)]:
            if not bad(i):
                continue
            others = [j for j in range(n) if j != i]
            rng.shuffle(others)
            if any(try_swap(i, j, axis) for axis in swap_axes for j in others):
                improved = True
        if not improved:
            return


# Dealing order: each axis is dealt knowing the axes before it, so the rules between them can be respected.
_DEAL_ORDER = ["framing", "angle", "pose", "expression", "background"]


def _deal(columns: dict[str, list[str]], rng: random.Random) -> list[dict]:
    """Rows with every axis value used exactly as often as apportioned, dealt constraint-aware: per axis, the rows
    with the fewest allowed values choose first, among values still in the pool and allowed for them. Plain random
    rows plus single swaps got stuck once rules interact (close-up limits the pose, back view the expression)."""
    n = len(columns["framing"])
    rows: list[dict] = [{} for _ in range(n)]
    for axis in [a for a in _DEAL_ORDER if a in columns]:
        pool = Counter(columns[axis])
        allowed = lambda r: [v for v in pool if pool[v] > 0 and not is_incompatible(r | {axis: v})]
        order = sorted(range(n), key=lambda i: (len(allowed(rows[i])), rng.random()))
        for i in order:
            choices = allowed(rows[i]) or [v for v in pool if pool[v] > 0]  # nothing fits: _repair fixes it later
            value = rng.choices(choices, weights=[pool[v] for v in choices])[0]
            rows[i][axis] = value
            pool[value] -= 1
    return [{axis: r[axis] for axis in columns} for r in rows]


def _draw(axes: dict[str, dict[str, AxisValue]], fixed: dict, pick: Callable[[str, list[str]], str]) -> dict:
    """One valid row with the fixed values; pick(axis, values) chooses among those that fit the row so far. Invalid
    only when 100 tries found none."""
    order = [a for a in _DEAL_ORDER if a in axes] + [a for a in axes if a not in _DEAL_ORDER]
    row: dict = {}
    for _ in range(100):
        # each axis picks among the values still compatible with the row so far: blind random rows all clashed now
        # and then for tightly limited poses (crossed legs fits 1 row in 15; batch A review)
        row = dict(fixed)
        for a in order:
            if a not in row:
                row[a] = pick(a, [v for v in axes[a] if not is_incompatible(row | {a: v})] or list(axes[a]))
        if not is_incompatible(row):
            break
    return row


def _needed(values: dict[str, AxisValue], used: Counter, fits: list[str], rng: random.Random) -> str:
    """A random value, likelier the further it is below its weight's share of the shots."""
    total, n = sum(v.weight for v in values.values()), sum(used.values()) + 1
    return rng.choices(fits, weights=[max(0.01, values[v].weight / total * n - used[v]) for v in fits])[0]


def fit_row(row: dict, axes: dict[str, dict[str, AxisValue]], used: dict[str, Counter], rng: random.Random) -> dict:
    """The row made valid for these axes, changing as little of it as possible: first only the values that are not
    theirs, then the expression, the pose, the angle, at last everything. used: how often each value is planned."""
    keep = {a: v for a, v in row.items() if v in axes[a]}
    new = row
    for free in ((), ("expression",), ("pose",), ("pose", "expression"), ("pose", "expression", "angle"), tuple(axes)):
        fixed = {a: v for a, v in keep.items() if a not in free}
        if len(fixed) == len(row) or is_incompatible(fixed):
            continue
        new = _draw(axes, fixed, lambda a, fits: _needed(axes[a], used[a], fits, rng))
        if not is_incompatible(new):
            break
    return new


def generate_shots(options: RunOptions, axes: dict[str, dict[str, AxisValue]] = AXES,
                   pair: tuple[str, str] = PAIR, fitted: bool = False) -> list[Shot]:
    """axes: the shot axes and their values (character: vocab.AXES; concepts: concept_vocab); pair: the two axes
    whose value combination should not repeat. fitted: the axes follow plan settings (plan_fit.py), which can leave
    counts no valid plan has; after a few tries the rows that do not fit are then drawn again."""
    rng = random.Random(options.seed)
    n = options.shot_count
    columns = {axis: apportion(list(values.values()), n) for axis, values in axes.items()}
    swap_axes = tuple(a for a in _SWAP_AXES if len(axes[a]) > 1)  # a pinned axis (an action's pose) never swaps
    best, best_cost = None, None
    target = _min_repeat(columns, axes, pair)
    for attempt in range(_RESTARTS if fitted else _MAX_RESTARTS):  # local search can get stuck: retry (seeded) until the plan reaches the bound
        if attempt >= _RESTARTS and best_cost < _INCOMPATIBLE_COST:
            break  # valid, only the pair bound missed: as before, 4 restarts are enough
        rows = _deal(columns, rng)
        _repair(rows, rng, pair=pair, swap_axes=swap_axes)
        cost = _cost(rows, pair)
        improved = best_cost is None or cost < best_cost
        if improved:
            best, best_cost = rows, cost
        if cost < _INCOMPATIBLE_COST and max(Counter(_pair(r, pair) for r in rows).values()) <= target:
            break
        # _min_repeat ignores the first axis's weights: for framing+angle (actions) the bound is often unreachable,
        # so stop once a restart no longer helps. Character plans keep the old rule (their golden plans are fixed).
        if pair != PAIR and not improved:
            break
    if fitted and best_cost >= _INCOMPATIBLE_COST:
        used = {a: Counter(r[a] for r in best) for a in axes}
        for i, row in enumerate(best):
            if is_incompatible(row):
                best[i] = fit_row(row, axes, used, rng)
                for a in axes:
                    used[a][row[a]] -= 1
                    used[a][best[i][a]] += 1
        _repair(best, rng, pair=pair, swap_axes=swap_axes)
    shots = [Shot(id=f"s{i + 1:03d}", **row) for i, row in enumerate(best)]

    # Separate seeded streams, so changing the outfit options never reshuffles the style picks (and vice versa).
    if options.outfit_mode == "varied" and options.alt_outfits:
        orng = random.Random(f"{options.seed}:outfit")
        eligible = [i for i, s in enumerate(shots) if s.framing not in _NO_OUTFIT_FRAMINGS]
        k = min(len(eligible), round(n * options.alt_outfit_share))
        for j, idx in enumerate(sorted(orng.sample(eligible, k))):
            shots[idx].outfit = options.alt_outfits[j % len(options.alt_outfits)]
    if options.style_mode == "varied" and options.alt_styles:
        srng = random.Random(f"{options.seed}:style")
        for j, idx in enumerate(sorted(srng.sample(range(n), round(n * options.alt_style_share)))):
            shots[idx].style = options.alt_styles[j % len(options.alt_styles)]
    return shots


def next_shot_id(project: Project) -> str:
    nums = [int(m.group(1)) for s in project.shots if (m := re.fullmatch(r"s(\d+)", s.id))]
    return f"s{max(nums, default=0) + 1:03d}"


def _most_needed(project: Project, axis: str, fits: list[str], values: dict[str, AxisValue],
                 rng: random.Random) -> str:
    return _needed(values, Counter(getattr(s, axis) for s in project.shots if not s.rejected), fits, rng)


def choose(project: Project, axis: str, values: list[str], rng: random.Random) -> str:
    """A random one of the values; the project's "rarely" ones (plan_fit.py) a quarter as likely."""
    factors = [project.plan_fit.factor(axis, v) or 1 for v in values]  # 0: the user chose it, so it is there
    return rng.choice(values) if len(set(factors)) < 2 else rng.choices(values, weights=factors)[0]


def add_fill_shot(project: Project, axis: str | None = None, value: str | None = None,
                  rng: random.Random | None = None, axes: dict[str, dict[str, AxisValue]] = AXES) -> Shot:
    """Append one random valid shot, optionally forcing one axis value (coverage fill-in). A translated LoRA's dataset
    is nothing but these, so its shots keep to the weights (a real translated run: 11 back views, no front view)."""
    rng = rng or random.Random()
    row = _draw(axes, {axis: value} if axis else {},
                lambda a, fits: (_most_needed(project, a, fits, axes[a], rng) if project.source == "lora"
                                 else choose(project, a, fits, rng)))
    shot = Shot(id=next_shot_id(project), **{a: row[a] for a in axes})
    project.shots.append(shot)
    return shot
