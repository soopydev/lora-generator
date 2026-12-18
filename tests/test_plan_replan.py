"""Applying plan settings (design 2026-12-14): shots without images are planned again, the others only marked."""
import random
from collections import Counter

import pytest

from chargen.kinds import kind_of
from chargen.models import Candidate, ConceptBible, PlanFit, Shot
from chargen.pipeline import PipelineError
from chargen.plan_fit import fit_notes, offered
from chargen.shotlist import is_incompatible
from chargen.vocab import AXES, AXIS_ORDER


def plan(store, **options):
    def setup(p):
        for k, v in options.items():
            setattr(p.options, k, v)
        p.shots = kind_of(p).generate_shots(p)
    store.update("demo", setup)
    return store.load("demo").shots


def row(s):
    return {a: getattr(s, a) for a in AXIS_ORDER}


def counts(shots, axis):
    return Counter(getattr(s, axis) for s in shots)


def test_only_affected_shots_change(store, pipeline, project):
    before = {s.id: s for s in plan(store)}
    hit = {i for i, s in before.items() if s.expression == "laughing"}
    changed = pipeline.apply_plan_fit("demo", {"expression": {"laughing": "never"}})
    after = {s.id: s for s in store.load("demo").shots}
    assert hit and hit <= set(changed) and list(after) == list(before)
    assert "laughing" not in counts(after.values(), "expression")
    assert not any(is_incompatible(row(s)) for s in after.values())
    same = [i for i in before if i not in changed]
    assert len(same) > len(before) / 2 and all(row(after[i]) == row(before[i]) for i in same)
    # nothing but what is affected: the framings stay
    assert counts(after.values(), "framing") == counts(before.values(), "framing")


def test_shots_with_images_stay_and_are_marked(store, pipeline, project):
    plan(store)

    def rendered(p):
        for s in p.shots[:20]:
            s.candidates = [Candidate(id="c1", seed=1, status="queued" if s.id == "s001" else "done", path="x.png")]
    store.update("demo", rendered)
    before = {s.id: row(s) for s in store.load("demo").shots}
    changed = pipeline.apply_plan_fit("demo", {"framing": {"portrait": "never"}})
    p = store.load("demo")
    assert not set(changed) & {s.id for s in p.shots[:20]}
    assert all(row(s) == before[s.id] for s in p.shots[:20])
    assert all(s.framing != "portrait" for s in p.shots[20:])
    marked = [s for s in p.shots if fit_notes(p, s)]
    assert marked and all(s.framing == "portrait" and fit_notes(p, s) == ["portrait"] for s in marked)
    marked[0].rejected = True
    assert fit_notes(p, marked[0]) == []


def test_rarely_moves_only_the_surplus(store, pipeline, project):
    before = counts(plan(store, shot_count=60), "background")["street"]
    pipeline.apply_plan_fit("demo", {"background": {"street": "rarely"}})
    after = counts(store.load("demo").shots, "background")["street"]
    assert before == 9 and 1 <= after <= 4


def test_hard_settings_replan_validly(store, pipeline, project):
    plan(store)
    pipeline.apply_plan_fit("demo", {"framing": {f: "never" for f in AXES["framing"] if f != "full_body"}})
    shots = store.load("demo").shots
    assert set(counts(shots, "framing")) == {"full_body"} and not any(is_incompatible(row(s)) for s in shots)


def test_sheet_items_imports_and_typed_outfits_stay(store, pipeline, project):
    plan(store, outfit_mode="varied", alt_outfits=["hoodie", "pajamas"])

    def more(p):
        p.shots[0].outfit, p.shots[0].framing = "a red cape", "full_body"
        base = dict(framing="full_body", angle="front", pose="standing", expression="neutral", background="white")
        p.shots += [Shot(id="sheet_front", panel="front", **base), Shot(id="i001", imported=True, **base)]
    store.update("demo", more)
    pipeline.apply_plan_fit("demo", {"outfit": {"pajamas": "never"}, "background": {"white": "never"}})
    p = store.load("demo")
    assert p.shot("sheet_front").background == p.shot("i001").background == "white"
    worn = counts(p.shots, "outfit")
    assert worn["pajamas"] == 0 and worn["a red cape"] == 1 and worn["hoodie"] >= 12
    pipeline.apply_plan_fit("demo", {"outfit": {"pajamas": "never", "hoodie": "never"}})  # no outfit needs to be left
    assert set(counts(store.load("demo").shots, "outfit")) == {None, "a red cape"}


@pytest.mark.parametrize("values, says", [
    ({"framing": {f: "rarely" for f in AXES["framing"]}}, "framing"),
    ({"pose": {"flying": "never"}}, "flying"),
    ({"mood": {"smile": "never"}}, "mood"),
    ({"framing": {f: "never" for f in AXES["framing"] if f != "close_up"},
      "angle": {a: "never" for a in AXES["angle"] if a != "back"}}, "together"),
])
def test_refused_settings_change_nothing(store, pipeline, project, values, says):
    plan(store)
    before = store.load("demo")
    with pytest.raises(PipelineError, match=says):
        pipeline.apply_plan_fit("demo", values)
    assert store.load("demo") == before


def test_normal_clears_a_setting_and_values_not_offered_now_are_kept(store, pipeline, concept_project):
    store.update("uni", lambda p: setattr(p, "plan_fit", PlanFit(values={
        "pose": {"running": "never"}, "framing": {"close_up": "never"}})))
    p = store.load("uni")
    assert "close_up" not in offered(p)["framing"] and "outfit" not in offered(p)  # an outfit LoRA has no close-ups
    pipeline.apply_plan_fit("uni", {"pose": {"running": "normal", "sitting": "rarely"}})
    assert store.load("uni").plan_fit.values == {"pose": {"sitting": "rarely"}, "framing": {"close_up": "never"}}


def test_an_actions_single_pose_is_not_offered(store, concept_project):
    def action(p):
        p.bible = ConceptBible(concept_type="action", tags=["sleeping"], camera="pov")
    store.update("uni", action)
    assert set(offered(store.load("uni"))) == {"angle", "expression", "background"}


# ---------- findings of the review (2026-12-14) ----------
def views(p, *names):
    """An interaction whose references show these views."""
    from chargen.kinds.concept import rebuild_panels
    p.input_images = [f"input/{i}.png" for i in range(len(names))]
    p.bible = ConceptBible(concept_type="action", tags=["hugging"], people=2, views=list(names))
    rebuild_panels(p)


def test_a_setting_on_an_axis_that_lost_its_choice_is_ignored(store, pipeline, concept_project):
    store.update("uni", lambda p: views(p, "front", "side"))
    pipeline.apply_plan_fit("uni", {"angle": {"front": "never"}, "expression": {"angry": "never"}})
    store.update("uni", lambda p: views(p, "front", "front"))  # relabelled: only one angle is left
    p = store.load("uni")
    p.options.shot_count = 60
    shots = kind_of(p).generate_shots(p)
    assert set(counts(shots, "angle")) == {"front"} and "angry" not in counts(shots, "expression")
    shots[0].candidates = [Candidate(id="c", seed=1, status="done", path="x.png")]
    assert fit_notes(p, shots[0]) == []
    pipeline.apply_plan_fit("uni", {"expression": {"angry": "normal"}})  # not refused
    store.update("uni", lambda p: views(p, "front", "side"))
    assert store.load("uni").plan_fit.values == {"angle": {"front": "never"}}  # in force again


def test_a_plan_without_settings_is_never_repaired_differently(store, concept_project, monkeypatch):
    from chargen import shotlist
    monkeypatch.setattr(shotlist, "fit_row", lambda *a: pytest.fail("changes plans that have no settings"))
    store.update("uni", lambda p: views(p, "back"))  # its plans break a rule: no expression from behind
    p = store.load("uni")
    assert len(kind_of(p).generate_shots(p)) == p.options.shot_count


def test_a_chosen_value_wins_only_over_the_settings_it_clashes_with(store, project):
    p = store.load("demo")
    p.plan_fit = PlanFit(values={"framing": {f: "never" for f in AXES["framing"] if f != "full_body"},
                                 "background": {b: "never" for b in AXES["background"] if b not in ("white", "color")}})
    rng = random.Random(0)
    shots = [kind_of(p).fill_shot(p, "pose", "v_sign", rng) for _ in range(40)]
    assert set(counts(shots, "pose")) == {"v_sign"} and set(counts(shots, "background")) <= {"white", "color"}
    assert not any(is_incompatible(row(s)) for s in shots)


def test_settings_do_not_make_planning_slow(store, project, monkeypatch):
    from chargen import shotlist
    deals, deal = [], shotlist._deal
    monkeypatch.setattr(shotlist, "_deal", lambda *a: deals.append(1) or deal(*a))
    p = store.load("demo")
    p.options.shot_count = 60
    p.plan_fit = PlanFit(values={"pose": {x: "never" for x in ("v_sign", "selfie", "hand_on_cheek", "holding_cup",
                                                               "arms_crossed")}})
    shots = kind_of(p).generate_shots(p)
    assert len(deals) <= shotlist._RESTARTS and not any(is_incompatible(row(s)) for s in shots)


def test_a_listed_outfit_typed_on_a_close_up_stays(store, pipeline, project):
    plan(store)

    def typed(p):
        s = next(s for s in p.shots if s.framing == "close_up")
        s.outfit = p.options.alt_outfits[0]
        return s.id
    sid = store.update("demo", typed)
    pipeline.apply_plan_fit("demo", {})
    assert store.load("demo").shot(sid).outfit


def test_outfits_cannot_all_be_rarely(store, pipeline, project):
    plan(store, outfit_mode="varied", alt_outfits=["hoodie", "pajamas"])
    with pytest.raises(PipelineError, match="outfit"):  # compared with each other they would be as frequent as before
        pipeline.apply_plan_fit("demo", {"outfit": {"hoodie": "rarely", "pajamas": "never"}})
