from chargen.models import Candidate, Project, Shot, Stage
from chargen.vocab import PANEL_KEYS


def _shot(**kw):
    base = dict(id="s001", framing="portrait", angle="front", pose="standing", expression="smile", background="white")
    return Shot(**(base | kw))


def test_new_project_has_all_panels_and_roundtrips():
    p = Project(name="demo")
    assert [pl.key for pl in p.panels] == PANEL_KEYS
    assert p.stage is Stage.NEW
    again = Project.model_validate_json(p.model_dump_json())
    assert again == p


def test_approved_path_requires_done_candidate():
    s = _shot(candidates=[Candidate(id="a", seed=1, status="queued"), Candidate(id="b", seed=2, status="done", path="shots/b.png")])
    assert s.approved_path() is None
    s.approved = "a"
    assert s.approved_path() is None
    s.approved = "b"
    assert s.approved_path() == "shots/b.png"
    assert s.busy()


def test_options_validate_on_assignment():
    import pydantic
    import pytest

    p = Project(name="demo")
    with pytest.raises(pydantic.ValidationError):
        p.options.outfit_mode = "sometimes"


def test_lookup_helpers():
    p = Project(name="demo", shots=[_shot()])
    assert p.shot("s001").pose == "standing"
    assert p.panel("back").key == "back"


def test_persisted_models_validate_on_assignment():
    import pydantic
    import pytest

    c = Candidate(id="a", seed=1)
    with pytest.raises(pydantic.ValidationError):
        c.status = "error"
    p = Project(name="demo")
    p.stage = "sheet"
    assert p.stage is Stage.SHEET


def test_project_has_training_and_grid_defaults():
    from chargen.models import GridCell, Project
    p = Project(name="x")
    assert p.training.status == "idle" and p.training.epochs == 10
    assert p.grid.model == "hassakuMoss2.safetensors" and p.grid.strength == 1.0 and p.grid.cells == []
    c = GridCell(id="t1", seed=3, prompt=0, epoch="final", run_id="r1", text="1girl", model="m", strength=1.0)
    assert c.status == "queued"
    p.grid.cells.append(c)
    assert Project.model_validate_json(p.model_dump_json()).grid.cells[0].epoch == "final"


def test_old_project_json_loads_without_the_new_fields():
    from chargen.models import Project
    p = Project.model_validate_json('{"name": "x"}')
    assert p.training.status == "idle" and p.grid.prompts == []


def test_old_project_json_is_a_character():
    from chargen.models import CharacterBible, Project
    p = Project.model_validate_json('{"name": "x", "bible": {"trigger": "xchr", "subject": "1boy"}}')
    assert isinstance(p.bible, CharacterBible) and p.kind == "character" and p.inputs() == [""]


def test_concept_project_round_trips():
    from chargen.models import ConceptBible, Person, Project, Shot
    p = Project(name="x", input_images=["input/ref1.png", "input/ref2.png"],
                bible=ConceptBible(concept_type="outfit", trigger="xcpt", tags=["serafuku"]))
    p.shots.append(Shot(id="s1", framing="full_body", angle="front", pose="standing", expression="smile",
                        background="white", cast=[Person(gender="1boy", hair_color="red hair")]))
    q = Project.model_validate_json(p.model_dump_json())
    assert q.kind == "concept" and q.bible.concept_type == "outfit" and q.inputs() == p.input_images
    assert q.shots[0].cast[0].hair_color == "red hair"


def test_bible_assignment_switches_kind():
    from chargen.models import ConceptBible, Project
    p = Project(name="x")
    p.bible = ConceptBible(concept_type="action")
    assert p.kind == "concept"


def test_person_describe():
    from chargen.models import Person
    assert Person(gender="1girl", age="young adult", body="slim", skin="dark skin", hair_color="red hair",
                  hair_style="short hair").describe() == "a young adult woman (slim, dark skin, red hair, short hair)"
    assert Person(gender="1boy").describe() == "a man"


def test_concept_people_are_bounded():
    import pytest
    from pydantic import ValidationError
    from chargen.models import ConceptBible
    with pytest.raises(ValidationError):
        ConceptBible(concept_type="action", people=4)


def test_subject_pool_defaults_are_copies():
    from chargen.models import RunOptions
    a, b = RunOptions(), RunOptions()
    a.subject_pool["gender"].append("1other")
    assert "1other" not in b.subject_pool["gender"]


def test_subject_pool_is_normalised_and_genders_are_checked():
    import pytest
    from pydantic import ValidationError
    from chargen.models import RunOptions
    o = RunOptions(subject_pool={"gender": [" 1Girl ", "1boy", ""], "hair_color": ["Red  Hair"]})
    assert o.subject_pool == {"gender": ["1girl", "1boy"], "hair_color": ["red hair"]}
    with pytest.raises(ValidationError):
        RunOptions(subject_pool={"gender": ["girl"]})


def test_concept_files_without_panels_get_the_concept_panels():
    from chargen.models import Project
    p = Project.model_validate({"name": "c", "bible": {"kind": "concept", "concept_type": "action"}})
    assert [x.key for x in p.panels] == ["front", "three_quarter", "side"]
    outfit = Project.model_validate({"name": "c", "bible": {"kind": "concept"}})
    assert [x.key for x in outfit.panels] == ["front", "side", "back", "front_m", "side_m", "back_m"]
    women = Project.model_validate({"name": "c", "bible": {"kind": "concept", "genders": "women"}})
    assert [x.key for x in women.panels] == ["front", "side", "back"]
    from chargen.vocab import PANEL_KEYS
    assert [x.key for x in Project(name="x").panels] == PANEL_KEYS


def test_person_describe_picks_the_article():
    from chargen.models import Person
    assert Person(gender="1boy", age="adult").describe() == "an adult man"
    assert Person(age="young adult", hair_color="red hair").describe() == "a young adult woman (red hair)"


def test_older_concepts_get_their_genders_from_the_pool():
    """Review: projects saved before the gender option loaded as "both" and the next save overwrote their pool."""
    from chargen.models import Project
    def load(pool):
        return Project.model_validate({"name": "c", "bible": {"kind": "concept"}, "panels": [{"key": "front"}],
                                       "options": {"subject_pool": {"gender": pool}}}).bible.genders
    assert (load(["1girl"]), load(["1boy", "1boy"]), load(["1girl", "1boy"]), load(["1other"])) == (
        "women", "men", "both", "both")
    new = Project.model_validate({"name": "c", "bible": {"kind": "concept", "genders": "men"},
                                  "options": {"subject_pool": {"gender": ["1girl"]}}})
    assert new.bible.genders == "men"  # a stored option wins


def test_gendered_pool_lists_are_normalised_and_checked():
    import pydantic
    import pytest
    from chargen.models import RunOptions
    o = RunOptions(subject_pool={"gender": ["1girl"], "hair_style:1girl": ["Hime  Cut"]})
    assert o.subject_pool["hair_style:1girl"] == ["hime cut"]
    for bad in ("hair_color:1girl", "hair_style:girl", "hair_style:"):
        with pytest.raises(pydantic.ValidationError):
            RunOptions(subject_pool={"gender": ["1girl"], bad: ["x"]})


# ---------- interactions (2026-12-05) ----------
def test_cast_slots_follow_people():
    from chargen.models import CastSlot, ConceptBible
    b = ConceptBible(concept_type="action", people=3, slots=[CastSlot(role="carries the others")])
    assert [s.role for s in b.cast_slots()] == ["carries the others", "", ""]
    b.people = 1
    assert [s.role for s in b.cast_slots()] == ["carries the others"]


def test_old_concept_loads_without_slots_or_views():
    p = Project.model_validate({"name": "x", "bible": {"kind": "concept", "concept_type": "action", "people": 2}})
    assert p.bible.slots == [] and p.bible.views == [] and len(p.bible.cast_slots()) == 2


def test_views_are_known_angles():
    import pytest
    from pydantic import ValidationError
    from chargen.models import ConceptBible
    assert ConceptBible(views=["side", "back"]).views == ["side", "back"]
    with pytest.raises(ValidationError):
        ConceptBible(views=["sideways"])


def test_character_person():
    from chargen.models import Person
    rika = Person(gender="1girl", character="Rika", trigger="rikachan", identity=["red hair", "green eyes"])
    assert rika.is_character() and not Person().is_character()
    assert Person(body="muscular", hair_color="black hair", outfit="t-shirt, jeans").traits() == \
        ["muscular", "black hair", "t-shirt", "jeans"]


def test_slot_share_bounds():
    import pytest
    from pydantic import ValidationError
    from chargen.models import CastSlot
    with pytest.raises(ValidationError):
        CastSlot(share=101)


def test_cast_slot_cleaning_and_checks():
    import pytest
    from pydantic import ValidationError
    from chargen.models import CastSlot, ConceptBible, Person
    slot = CastSlot(role="  Carries the other  on their back. ", character="Rika", trigger="rikachan",
                    identity=["Green_Eyes", " red  hair", ""])
    assert slot.role == "carries the other on their back" and slot.identity == ["green eyes", "red hair"]
    assert CastSlot(role="TV host").role == "TV host"  # an acronym keeps its case
    assert Person(identity=["Blue_Hair"]).identity == ["blue hair"]
    with pytest.raises(ValidationError, match="no trigger"):
        CastSlot(character="Rika")
    rika = CastSlot(character="Rika", trigger="rikachan")
    with pytest.raises(ValidationError, match="only one slot"):
        ConceptBible(concept_type="action", people=2, slots=[rika, rika])


def test_cast_slot_gender():
    import pytest
    from pydantic import ValidationError
    from chargen.models import CastSlot
    assert CastSlot().gender == "" and CastSlot(gender="1boy").gender == "1boy"
    with pytest.raises(ValidationError):
        CastSlot(gender="man")


# ---------- POV (camera switch, viewer) ----------
import pytest  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from chargen.models import CastSlot, ConceptBible, Person  # noqa: E402


def test_camera_defaults_to_scene_and_old_bibles_load():
    b = ConceptBible.model_validate({"kind": "concept", "concept_type": "action"})
    assert b.camera == "scene" and b.viewer == CastSlot() and b.viewer_body == []


def test_pov_is_for_actions_with_at_most_two_people_on_screen():
    ConceptBible(concept_type="action", camera="pov", people=2)
    with pytest.raises(ValidationError, match="on screen"):
        ConceptBible(concept_type="action", camera="pov", people=3)
    with pytest.raises(ValidationError, match="only an action"):
        ConceptBible(concept_type="outfit", camera="pov")
    b = ConceptBible(concept_type="action", people=3)
    with pytest.raises(ValidationError):  # validate_assignment: the switch is checked too
        b.camera = "pov"


def test_the_viewer_is_never_a_character():
    with pytest.raises(ValidationError, match="viewer"):
        ConceptBible(concept_type="action", camera="pov", viewer=CastSlot(character="rika", trigger="rikachr"))


def test_shot_viewer_and_input_sizes_default_empty():
    s = Shot(id="s1", framing="full_body", angle="front", pose="action", expression="smile", background="cafe")
    assert s.viewer is None
    assert Project(name="x").input_sizes == []
    s.viewer = Person(gender="1boy", skin="light skin")
    assert Shot.model_validate(s.model_dump()).viewer.gender == "1boy"
    p = Project(name="x", input_sizes=[(300, 400)])
    assert Project.model_validate_json(p.model_dump_json()).input_sizes == [(300, 400)]


def test_a_pov_project_without_panels_gets_view_panels():
    p = Project.model_validate({"name": "x", "input_images": ["input/ref1.png", "input/ref2.png"],
                                "bible": {"kind": "concept", "concept_type": "action", "camera": "pov"}})
    assert [pl.key for pl in p.panels] == ["view1", "view2"]


def test_new_grid_defaults_to_moss_saved_projects_keep_their_model():
    from chargen.backends import MOSS
    from chargen.models import LoraGrid
    g = LoraGrid()
    assert g.model == MOSS.default_model and g.negative == MOSS.negative
    old = Project.model_validate({"name": "x", "grid": {"model": "anima-base-v1.0.safetensors", "negative": "n"}})
    assert (old.grid.model, old.grid.negative) == ("anima-base-v1.0.safetensors", "n")


def test_concept_bible_mannequin_options_default_to_todays_sheet():
    from chargen.models import ConceptBible
    b = ConceptBible(concept_type="outfit")
    assert b.mannequins is True and b.depth_panels is False and b.depth_strength == 0.6


def test_depth_panels_need_the_mannequin_sheet():
    from pydantic import ValidationError
    from chargen.models import ConceptBible
    with pytest.raises(ValidationError, match="depth-guided panels need the mannequin sheet"):
        ConceptBible(concept_type="action", people=2, mannequins=False, depth_panels=True)
    with pytest.raises(ValidationError):
        ConceptBible(concept_type="action", depth_strength=1.5)


def test_old_projects_load_as_illustration_projects():
    p = Project.model_validate({"name": "old"})
    assert p.source == "illustration" and p.topup_rounds == 0 and p.full_fired is False
    assert p.dataset_error is None
    t = p.options.target
    assert t.min_images is None and t.rules is None and t.train_when_full is False  # None = the kind's default


def test_imported_shot_round_trips():
    s = Shot(id="i001", imported=True, framing="unknown", angle="unknown", pose="unknown", expression="unknown",
             background="unknown")
    assert Shot.model_validate_json(s.model_dump_json()).imported is True
    assert Shot(id="s001", framing="full_body", angle="front", pose="standing", expression="smile",
                background="white").imported is False


def test_dataset_target_rejects_unknown_features():
    from pydantic import ValidationError
    from chargen.models import DatasetTarget
    assert DatasetTarget(rules={"back view": 2}).rules == {"back view": 2}
    with pytest.raises(ValidationError):
        DatasetTarget(rules={"wings": 2})
    with pytest.raises(ValidationError):
        DatasetTarget(min_images=0)
    with pytest.raises(ValidationError):
        Project(name="x", source="folder")


def test_dataset_target_rules_are_bounded():
    import pytest
    from pydantic import ValidationError
    from chargen.models import DatasetTarget
    with pytest.raises(ValidationError):
        DatasetTarget(rules={"back view": 501})


def test_a_translated_project_round_trips_and_needs_its_lora():
    import pytest
    from chargen.models import ProbeCell, Project, SourceLora
    lora = SourceLora(file="a.safetensors", trigger="a_b", tags={"x": 2},
                      probe=[ProbeCell(id="b1", seed=1, checkpoint="c.safetensors", strength=0, text="t")])
    p = Project(name="t", source="lora", source_lora=lora, panels=[])
    again = Project.model_validate_json(p.model_dump_json())
    assert again == p and again.plans_by_topup and again.source_lora.cell("b1").strength == 0
    assert again.panels == []
    with pytest.raises(ValueError):
        Project(name="t", source="lora")
    old = Project(name="o")
    assert old.source_lora is None and not old.plans_by_topup and Project(name="i", source="import").plans_by_topup


def test_civitai_state_defaults_and_round_trip():
    from chargen.models import CivitaiFields, Project
    old = Project(name="x").model_dump()
    del old["civitai"]
    p = Project.model_validate(old)
    assert p.civitai.fields is None and p.civitai.images is None and p.civitai.prepared == ""
    p.civitai.fields = CivitaiFields(name="X", version="v1", tags=["character"])
    p.civitai.images = ["t1"]
    assert Project.model_validate_json(p.model_dump_json()) == p
