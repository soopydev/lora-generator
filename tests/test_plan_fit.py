"""Plan settings (design 2026-12-14): values of the shot plan that are rarely or never planned for this LoRA."""
import random
from collections import Counter

import pytest
from pydantic import ValidationError

from chargen.dataset import gap, meter, plan_topup
from chargen.kinds import kind_of
from chargen.models import ConceptBible, Person, PlanFit, Project, RunOptions, Shot
from chargen.plan_fit import plan_axes, plan_outfits
from chargen.shotlist import is_incompatible
from chargen.vocab import AXES, AXIS_ORDER
from tests.test_translated import character as translated

ONLY_FACES = {"framing": {f: "never" for f in ("full_body", "cowboy_shot", "upper_body")}}
ONLY_WHOLE = {"framing": {f: "never" for f in ("close_up", "portrait", "upper_body", "cowboy_shot")}}


def character(values=None, **options):
    return Project(name="demo", plan_fit=PlanFit(values=values or {}), options=RunOptions(**options))


def outfit(values=None, **options):
    return Project(name="uni", bible=ConceptBible(concept_type="outfit", tags=["boots"]),
                   plan_fit=PlanFit(values=values or {}), options=RunOptions(**options))


def counts(shots, axis):
    return Counter(getattr(s, axis) for s in shots)


def invalid(shots):
    return [s.id for s in shots if is_incompatible({a: getattr(s, a) for a in AXIS_ORDER})]


def test_settings_take_only_rarely_and_never():
    assert PlanFit(values={"pose": {"running": "never"}}).factor("pose", "running") == 0
    fit = PlanFit(values={"pose": {"running": "rarely"}})
    assert fit.factor("pose", "running") == 0.25 and fit.factor("pose", "sitting") == fit.factor("angle", "back") == 1
    with pytest.raises(ValidationError):
        PlanFit(values={"pose": {"running": "sometimes"}})


def test_without_settings_the_plan_is_the_old_one():
    for p in (character(), outfit()):
        axes = kind_of(p).axes(p)
        assert plan_axes(p, axes) is axes
        assert plan_outfits(p) == p.options.alt_outfits


def test_never_is_not_planned_and_rarely_is_rarer():
    p = character({"background": {"cafe": "never", "street": "rarely"}, "expression": {"laughing": "never"}}, shot_count=80)
    shots = kind_of(p).generate_shots(p)
    before = kind_of(p).generate_shots(character(shot_count=80))
    assert "cafe" not in counts(shots, "background") and "laughing" not in counts(shots, "expression")
    assert 0 < counts(shots, "background")["street"] < counts(before, "background")["street"] / 2
    assert len(shots) == 80 and not invalid(shots)


@pytest.mark.parametrize("make", (character, outfit))
@pytest.mark.parametrize("values", (ONLY_FACES, ONLY_WHOLE, {"pose": {"standing": "never", "looking_back": "never"}},
                                    {"angle": {a: "never" for a in AXES["angle"] if a != "back"}}))
def test_hard_settings_still_give_valid_plans(make, values):
    for n in (1, 13, 40):
        for seed in range(2):
            p = make(values, shot_count=n, seed=seed)
            shots = kind_of(p).generate_shots(p)
            assert len(shots) == n and not invalid(shots), (n, seed)
            for axis, never in values.items():
                assert not set(counts(shots, axis)) & set(never)


def test_values_nothing_fits_any_more_leave_the_plan_too():
    p = character(ONLY_WHOLE)
    axes = plan_axes(p, AXES)
    assert list(axes["framing"]) == ["full_body"]
    assert "v_sign" not in axes["pose"] and "kneeling" in axes["pose"]  # a peace sign is planned from the waist up only
    assert list(AXES["framing"]) == list(kind_of(p).axes(p)["framing"])  # the dropdowns keep every value


def test_fill_shots_follow_the_settings_but_a_chosen_value_wins():
    p = character(ONLY_FACES | {"background": {"cafe": "never", "white": "rarely"}})
    k, rng = kind_of(p), random.Random(1)
    shots = [k.fill_shot(p, None, None, rng) for _ in range(120)]
    assert set(counts(shots, "framing")) == {"portrait", "close_up"} and not invalid(shots)
    places = counts(shots, "background")
    assert "cafe" not in places and places["white"] < places["room"]
    chosen = k.fill_shot(p, "framing", "full_body", rng)
    assert chosen.framing == "full_body" and not invalid([chosen])


def test_outfits_follow_the_settings():
    looks = ["hoodie", "pajamas", "suit"]
    p = character({"outfit": {"pajamas": "never", "suit": "rarely"}}, outfit_mode="varied", alt_outfits=looks,
                  alt_outfit_share=0.5, shot_count=40)
    worn = counts(kind_of(p).generate_shots(p), "outfit")
    assert "pajamas" not in worn and 0 < worn["suit"] < worn["hoodie"]
    p.plan_fit = PlanFit(values={"outfit": {x: "never" for x in looks}})
    assert set(counts(kind_of(p).generate_shots(p), "outfit")) == {None}
    t = translated(outfit_mode="varied", alt_outfits=looks, alt_outfit_share=1.0)
    t.plan_fit = PlanFit(values={"outfit": {"pajamas": "never", "suit": "rarely"}})
    worn = counts([kind_of(t).fill_shot(t, "framing", "full_body", random.Random(i)) for i in range(20)], "outfit")
    assert worn["pajamas"] == 0 and 0 < worn["suit"] <= worn["hoodie"] / 3


def test_a_rule_nothing_can_fill_does_not_block_the_dataset():
    p = outfit({"angle": {"back": "never"}, "background": {"room": "never"}})
    rules = {r.name: r.plannable for r in meter(p).rules}
    assert rules == {"back view": False, "full body": True, "scene background": True}
    k = kind_of(p)
    assert all("back" not in values and "room" not in values for _, values in gap(p, k))
    shots = plan_topup(p, k, random.Random(0))
    assert shots and not {s.angle for s in shots} & {"back"} and not {s.background for s in shots} & {"room"}


def test_old_projects_load_without_settings():
    data = character().model_dump()
    del data["plan_fit"]
    assert Project.model_validate(data).plan_fit == PlanFit()
