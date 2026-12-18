"""Random generic people for concept shots, from the editable subject pool."""
from __future__ import annotations

import math
import random

from .concept_vocab import GENDER_NOUN, GENDERED_DIMS, SUBJECT_DIMENSIONS, gendered_key
from .models import CastSlot, Person


def _deal(values: list[str], n: int, r: random.Random, single: bool) -> list[str]:
    """n values, each used equally often (round-robin from a random start, then shuffled); a single cast draws
    independently instead."""
    if single:
        return [r.choice(values) for _ in range(n)]
    start = r.randrange(len(values))  # a few short casts must not always deal the first values
    col = [values[(start + i) % len(values)] for i in range(n)]
    r.shuffle(col)
    return col


def _gendered(pool: dict[str, list[str]], dim: str) -> bool:
    return dim in GENDERED_DIMS and any(gendered_key(dim, g) in pool for g in GENDER_NOUN)


def _clean(values: list[str]) -> list[str]:
    return [v.strip() for v in values if v.strip()]


def sample_casts(pool: dict[str, list[str]], sizes: list[int], seed,
                 fixed: list[list[str]] | None = None) -> list[list[Person]]:
    """One cast per shot, sizes[i] people each.

    Per dimension, the pool's values are dealt round-robin over all people, then shuffled with that dimension's own
    seeded stream: every value is used equally often (a value listed twice counts twice), without the clumps plain
    random picks give. A single cast (one re-rolled or fill-in shot) is drawn independently instead: dealt, a pair
    from [1girl, 1boy] would always be mixed. A dimension without values leaves the Person default (gender: 1girl,
    everything else blank).

    A gendered dimension (one with "<dim>:<gender>" lists) is dealt the same way within each gender group, from the
    shared values plus that gender's own, with a stream per gender; a pool without such lists deals as before.

    fixed (per cast, per person: a gender or ""): people whose gender is set in advance (an interaction's slot); the
    pool's genders are dealt to the others only, and every gendered trait follows the final genders."""
    total, single = sum(sizes), len(sizes) == 1
    columns: dict[str, list[str]] = {}
    for dim in SUBJECT_DIMENSIONS:
        values = _clean(pool.get(dim, []))
        if values and not _gendered(pool, dim):
            columns[dim] = _deal(values, total, random.Random(f"{seed}:cast:{dim}"), single)
    flat = [g for cast in fixed for g in cast] if fixed else []
    if any(flat):
        free = [i for i, g in enumerate(flat) if not g]
        values = _clean(pool.get("gender", [])) or ["1girl"]
        dealt = iter(_deal(values, len(free), random.Random(f"{seed}:cast:gender"), single))
        columns["gender"] = [g or next(dealt) for g in flat]
    genders = columns.get("gender", ["1girl"] * total)  # the Person default
    for dim in (d for d in GENDERED_DIMS if _gendered(pool, d)):
        col = [""] * total
        for g in dict.fromkeys(genders):
            idx = [i for i, x in enumerate(genders) if x == g]
            values = _clean(pool.get(dim, []) + pool.get(gendered_key(dim, g), []))
            if values:
                for i, v in zip(idx, _deal(values, len(idx), random.Random(f"{seed}:cast:{dim}:{g}"), single)):
                    col[i] = v
        columns[dim] = col
    people = [Person(**{d: col[i] for d, col in columns.items()}) for i in range(total)]
    out, i = [], 0
    for n in sizes:
        out.append(people[i:i + n])
        i += n
    return out



def _character_places(count: int, slots: list[CastSlot], seed) -> list[dict[int, Person]]:
    """Per cast: slot index -> the character playing it. Over a plan each character gets exactly its share (30% of
    20 shots is 6, rounded half up); a single cast (a fill-in or re-rolled shot) rolls against the share."""
    names = [s.character for s in slots if s.character]
    if len(names) != len(set(names)):
        raise ValueError("a character can fill only one slot")
    r = random.Random(f"{seed}:characters")
    places: list[dict[int, Person]] = [{} for _ in range(count)]
    for i, slot in enumerate(slots):
        if not slot.character:
            continue
        if count == 1:
            picked = [0] if r.random() * 100 < slot.share else []
        else:
            picked = r.sample(range(count), math.floor(count * slot.share / 100 + 0.5))
        for j in picked:
            places[j][i] = Person(gender=slot.subject, character=slot.character, trigger=slot.trigger,
                                  identity=list(slot.identity))
    return places


def sample_interaction_casts(pool: dict[str, list[str]], slots: list[CastSlot], count: int, seed,
                             characters: bool = True) -> list[list[Person]]:
    """count casts of len(slots) people. The characters are placed first and the pool is dealt to the remaining
    places only, so the pool's balance holds (dealing everyone and then overwriting some would drop a random part
    of every trait column). Everyone carries their slot's role, as dealt."""
    places = _character_places(count, slots, seed) if characters else [{} for _ in range(count)]
    fixed = [[s.gender for i, s in enumerate(slots) if i not in pl] for pl in places]
    rest = sample_casts(pool, [len(slots) - len(pl) for pl in places], seed, fixed)
    casts = []
    for pl, pool_people in zip(places, rest):
        dealt = iter(pool_people)
        cast = [pl[i] if i in pl else next(dealt) for i in range(len(slots))]
        for person, slot in zip(cast, slots):
            person.role = slot.role
        casts.append(cast)
    return casts


def sample_viewers(pool: dict[str, list[str]], slot: CastSlot, count: int, seed) -> list[Person]:
    """POV: one viewer per shot, dealt from the pool like anyone else but with their own streams, so the people on
    screen are dealt exactly as without a viewer. The slot's gender when set; its role on every viewer."""
    fixed = [[slot.gender]] * count if slot.gender else None
    viewers = [cast[0] for cast in sample_casts(pool, [1] * count, f"{seed}:viewer", fixed)]
    for v in viewers:
        v.role = slot.role
    return viewers
