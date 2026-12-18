from collections import Counter

from chargen.cast import sample_casts
from chargen.concept_vocab import DEFAULT_SUBJECT_POOL


def test_casts_have_the_requested_sizes_and_are_seeded():
    casts = sample_casts(DEFAULT_SUBJECT_POOL, [1, 2, 3], seed=5)
    assert [len(c) for c in casts] == [1, 2, 3]
    assert casts == sample_casts(DEFAULT_SUBJECT_POOL, [1, 2, 3], seed=5)
    assert casts != sample_casts(DEFAULT_SUBJECT_POOL, [1, 2, 3], seed=6)


def test_every_value_gets_a_fair_share():
    people = [p for c in sample_casts(DEFAULT_SUBJECT_POOL, [1] * 40, seed=1) for p in c]
    counts = Counter(p.hair_color for p in people)
    assert set(counts) == set(DEFAULT_SUBJECT_POOL["hair_color"]) and max(counts.values()) - min(counts.values()) <= 1


def test_repeated_values_weigh_more_and_empty_dimensions_stay_blank():
    people = [p for c in sample_casts({"gender": ["1girl", "1girl", "1boy"]}, [1] * 30, seed=1) for p in c]
    assert Counter(p.gender for p in people) == {"1girl": 20, "1boy": 10}
    assert all(p.hair_color == "" for p in people)


def test_an_empty_gender_list_keeps_the_default():
    (cast,) = sample_casts({"gender": [" "]}, [1], seed=1)
    assert cast[0].gender == "1girl"


def test_single_fill_in_casts_differ_across_seeds():
    people = {sample_casts(DEFAULT_SUBJECT_POOL, [1], seed=s)[0][0].describe() for s in range(12)}
    assert len(people) > 6  # not always the head of every list


# The default pool before the per-gender lists, and what today's dealing makes of it (recorded 2026-12-04, before
# the change): a pool without "<dim>:<gender>" lists must keep dealing exactly this.
OLD_POOL = {
    "gender": ["1girl", "1boy"], "age": ["young adult", "adult", "middle-aged"],
    "body": ["slim", "average build", "athletic", "tall", "petite", "curvy", "muscular", "plump"],
    "skin": ["pale skin", "light skin", "tan skin", "brown skin", "dark skin"],
    "hair_color": ["black hair", "brown hair", "blonde hair", "red hair", "white hair", "grey hair", "blue hair",
                   "pink hair"],
    "hair_style": ["short hair", "long hair", "medium hair", "ponytail", "bob cut", "braid", "very short hair",
                   "twintails"],
    "outfit": ["t-shirt, jeans", "hoodie, shorts", "sweater, skirt", "suit", "sundress", "tank top, cargo pants",
               "jacket, trousers"],
}
EXPECTED = [
    ["an adult man (slim, light skin, red hair, ponytail) / hoodie, shorts"],
    ["a young adult woman (muscular, pale skin, brown hair, short hair) / suit",
     "a middle-aged man (tall, pale skin, pink hair, bob cut) / sundress"],
    ["a middle-aged man (plump, tan skin, white hair, long hair) / suit",
     "a middle-aged man (average build, dark skin, blonde hair, very short hair) / t-shirt, jeans",
     "a young adult woman (athletic, brown skin, grey hair, medium hair) / tank top, cargo pants"],
    ["an adult woman (petite, light skin, black hair, braid) / sweater, skirt",
     "an adult woman (curvy, tan skin, blue hair, twintails) / jacket, trousers"],
]


def test_a_pool_without_gendered_lists_deals_exactly_as_before():
    casts = sample_casts(OLD_POOL, [1, 2, 3, 2], seed=7)
    assert [[f"{x.describe()} / {x.outfit}" for x in c] for c in casts] == EXPECTED
    assert [x.describe() for x in sample_casts(OLD_POOL, [2], seed=9)[0]] == [
        "a young adult man (slim, light skin, blonde hair, medium hair)",
        "an adult man (slim, dark skin, grey hair, twintails)"]


def test_gendered_lists_are_dealt_within_each_gender():
    pool = {"gender": ["1girl", "1boy"], "hair_style": ["short hair"], "hair_style:1girl": ["bob cut", "twintails"],
            "hair_style:1boy": ["buzz cut"]}
    people = [p for c in sample_casts(pool, [2] * 30, seed=3) for p in c]
    women = Counter(p.hair_style for p in people if p.gender == "1girl")
    men = Counter(p.hair_style for p in people if p.gender == "1boy")
    assert set(women) == {"short hair", "bob cut", "twintails"} and set(men) == {"short hair", "buzz cut"}
    assert max(women.values()) - min(women.values()) <= 1 and max(men.values()) - min(men.values()) <= 1


def test_single_casts_draw_gendered_lists_too():
    pool = {"gender": ["1boy"], "hair_style:1boy": ["buzz cut"], "hair_style:1girl": ["twintails"]}
    for seed in range(5):
        (cast,) = sample_casts(pool, [1], seed=seed)
        assert cast[0].hair_style == "buzz cut"


def test_a_gender_with_no_values_leaves_the_trait_blank():
    pool = {"gender": ["1girl", "1boy"], "hair_style:1girl": ["bob cut"]}
    people = [p for c in sample_casts(pool, [2] * 4, seed=1) for p in c]
    assert {p.hair_style for p in people if p.gender == "1boy"} == {""}
    assert {p.hair_style for p in people if p.gender == "1girl"} == {"bob cut"}


# ---------- interactions: cast characters (2026-12-05) ----------
import pytest

from chargen.cast import sample_interaction_casts
from chargen.models import CastSlot, Person

RIKA = CastSlot(role="rides", character="Rika", share=30, trigger="rikachan", subject="1girl",
                identity=["red hair", "green eyes"])
POOL = {"gender": ["1boy"], "hair_color": ["black hair", "blue hair"]}


def _deal(slots, count, seed="x"):
    return sample_interaction_casts(POOL, slots, count, seed)


def test_character_share_is_exact_over_a_plan():
    casts = _deal([RIKA, CastSlot(role="carries")], 20)
    hits = [c[0] for c in casts if c[0].is_character()]
    assert len(hits) == 6  # 30% of 20, apportioned, not rolled
    assert all(h == Person(gender="1girl", role="rides", character="Rika", trigger="rikachan",
                           identity=["red hair", "green eyes"]) for h in hits)  # no pool traits: its sheet's look
    assert not any(c[1].is_character() for c in casts) and all(c[1].role == "carries" for c in casts)
    assert _deal([RIKA, CastSlot(role="carries")], 20) == casts  # seeded


def test_pool_balance_holds_next_to_characters():
    casts = _deal([RIKA.model_copy(update={"share": 50}), CastSlot()], 20)
    pool = [c.hair_color for cast in casts for c in cast if not c.is_character()]
    assert len(pool) == 30 and pool.count("black hair") == pool.count("blue hair") == 15


def test_shares_round_half_up():
    for count, share, expected in ((5, 10, 1), (7, 50, 4), (5, 50, 3), (4, 10, 0)):
        casts = _deal([RIKA.model_copy(update={"share": share}), CastSlot()], count)
        assert sum(c[0].is_character() for c in casts) == expected, (count, share)


def test_full_share_and_single_casts():
    casts = _deal([CastSlot(), RIKA.model_copy(update={"share": 100})], 3)
    assert all(c[1].character == "Rika" and not c[0].is_character() for c in casts)
    for share, expected in ((0, False), (100, True)):  # a fill-in or re-rolled shot rolls against the share
        (one,) = _deal([RIKA.model_copy(update={"share": share}), CastSlot()], 1, seed="y")
        assert one[0].is_character() is expected


def test_two_characters_and_no_characters():
    natsume = RIKA.model_copy(update={"character": "Natsume", "trigger": "natsu", "share": 100})
    casts = _deal([RIKA.model_copy(update={"share": 100}), CastSlot(), natsume], 4)
    assert all([c.character for c in cast] == ["Rika", None, "Natsume"] for cast in casts)
    plain = sample_interaction_casts(POOL, [RIKA, CastSlot()], 4, "x", characters=False)
    assert not any(c.is_character() for cast in plain for c in cast)


def test_one_character_in_two_slots_is_refused():
    with pytest.raises(ValueError, match="only one slot"):
        _deal([RIKA, RIKA], 2)


def test_slot_genders_are_kept_and_their_traits_fit():
    from chargen.cast import sample_interaction_casts
    from chargen.models import CastSlot
    pool = {"gender": ["1girl", "1boy"], "hair_style": ["short hair"], "hair_style:1girl": ["twintails"],
            "hair_style:1boy": ["buzz cut"]}
    slots = [CastSlot(gender="1boy"), CastSlot(), CastSlot(gender="1girl")]
    casts = sample_interaction_casts(pool, slots, 20, "s")
    assert all(c[0].gender == "1boy" and c[2].gender == "1girl" for c in casts)
    assert all(c[0].hair_style != "twintails" and c[2].hair_style != "buzz cut" for c in casts)
    free = [c[1].gender for c in casts]
    assert free.count("1girl") == free.count("1boy") == 10  # "any" rows stay balanced among themselves


def test_no_slot_genders_deal_as_before():
    from chargen.cast import sample_casts, sample_interaction_casts
    from chargen.models import CastSlot
    pool = {"gender": ["1girl", "1boy"], "hair_color": ["red hair", "black hair", "blonde hair"]}
    old = sample_casts(pool, [2] * 7, "s")
    new = sample_interaction_casts(pool, [CastSlot(), CastSlot()], 7, "s")
    assert [[(x.gender, x.hair_color) for x in c] for c in old] == [[(x.gender, x.hair_color) for x in c] for c in new]


# ---------- POV viewers ----------
from chargen.cast import sample_viewers  # noqa: E402
from chargen.models import CastSlot  # noqa: E402

VIEWER_POOL = {"gender": ["1girl", "1boy"], "skin": ["light skin", "dark skin"], "outfit": ["suit", "hoodie, shorts"]}


def test_viewers_are_dealt_like_people_and_carry_the_slot():
    v = sample_viewers(VIEWER_POOL, CastSlot(role="holds out banknotes", gender="1boy"), 6, "s")
    assert len(v) == 6 and {x.gender for x in v} == {"1boy"} and {x.role for x in v} == {"holds out banknotes"}
    assert sorted(x.skin for x in v) == ["dark skin"] * 3 + ["light skin"] * 3  # dealt evenly
    free = sample_viewers(VIEWER_POOL, CastSlot(), 6, "s")
    assert sorted(x.gender for x in free) == ["1boy"] * 3 + ["1girl"] * 3
    assert sample_viewers(VIEWER_POOL, CastSlot(), 6, "s") == free  # seeded


def test_viewers_do_not_change_how_the_people_are_dealt():
    before = sample_casts(VIEWER_POOL, [1] * 6, "s")
    assert sample_viewers(VIEWER_POOL, CastSlot(), 6, "s") != [c[0] for c in before]  # own streams: "<seed>:viewer"
    assert sample_casts(VIEWER_POOL, [1] * 6, "s") == before
