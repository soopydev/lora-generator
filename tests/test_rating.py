from chargen.models import Project
from chargen.rating import ADULT_ONLY, RATINGS, minor_tags, quality, retag


def test_old_projects_load_as_safe():
    assert Project.model_validate({"name": "old"}).rating == "safe"


def test_ratings_are_animas_four():
    assert RATINGS == ("safe", "sensitive", "nsfw", "explicit")
    assert ADULT_ONLY == {"nsfw", "explicit"}


def test_quality_prefix():
    assert quality() == "masterpiece, best quality, score_7, safe"
    assert quality("explicit") == "masterpiece, best quality, score_7, explicit"


def test_retag_swaps_only_the_prefix():
    old = quality("safe") + ", 1girl, solo, safe zone"
    assert retag(old, "safe", "nsfw") == quality("nsfw") + ", 1girl, solo, safe zone"
    assert retag("1girl, hand-written", "safe", "nsfw") == "1girl, hand-written"  # no prefix: left alone


def test_minor_tags_reads_tagger_and_caption_spellings():
    assert minor_tags(["1girl", "loli", "Aged_Down", "smile", "loli"]) == ["loli", "aged down"]
    assert minor_tags(["petite", "flat chest", "school uniform"]) == []  # adults can be all of these


# ---------- adults-only guard (nsfw / explicit): flags, never edits ----------
from chargen.models import (Candidate, CastSlot, CharacterBible, ConceptBible, Panel, Person, Project as P, Shot, Tag,  # noqa: E402
                            TagCategory)
from chargen.rating import adult_warnings, check, generation_block, item_minor_tags, minor_flags  # noqa: E402


def _shot(sid="s001", **kw):
    return Shot(id=sid, framing="full_body", angle="front", pose="standing", expression="smile", background="park", **kw)


def test_nothing_is_checked_below_nsfw():
    p = P(name="x", rating="sensitive")
    p.bible.tags = [Tag(name="loli", category=TagCategory.OTHER)]
    assert check(p).blocks == [] and generation_block(p) is None


def test_character_bible_tags_of_any_category_block():
    p = P(name="x", rating="explicit")
    p.bible.tags = [Tag(name="loli", category=TagCategory.OTHER)]
    assert generation_block(p) == "explicit projects are adults only: bible: loli"


def test_free_text_prompts_use_blocks_by_word():
    p = P(name="x", rating="nsfw")
    p.bible.description = "A teen with silver hair; childhood friend vibe, kid gloves"
    assert check(p).blocks == ["description: teen, kid"]  # whole words: "childhood" is not "child"


def test_unused_alternate_lists_are_not_checked():
    p = P(name="x", rating="explicit")  # the default alternate outfits include a school uniform, unused while fixed
    assert check(p).warnings == []
    p.options.outfit_mode = "varied"
    assert check(p).warnings == ["bible: school uniform (check that everyone reads as an adult)"]
    assert generation_block(p) is None  # borderline: never blocking


def test_concept_pool_ages_block_minors_and_warn_on_unknown():
    p = P(name="x", rating="nsfw", bible=ConceptBible())
    p.options.subject_pool["age"] = ["adult", "elderly", "mature female", "teen", "ageless"]
    p.options.subject_pool["body:1girl"] = ["petite", "aged down"]
    c = check(p)
    assert c.blocks == ["age pool: age teen", "people pool (body:1girl): aged down"]
    assert c.warnings == ["age pool: age 'ageless' is not a known adult age (check it)"]


def test_reference_readings_only_warn():
    p = P(name="x", rating="nsfw", bible=ConceptBible(seen_tags=["child", "1girl"]))
    assert check(p).blocks == [] and adult_warnings(p) == ["the tagger reads the references as child (check them)"]


def test_reference_readings_block_when_the_shots_copy_the_references():
    p = P(name="x", rating="nsfw", bible=ConceptBible(seen_tags=["child", "1girl"], mannequins=False))
    c = check(p)
    assert c.blocks == ["references (the shots copy them without the mannequin sheet): child"] and c.warnings == []
    assert generation_block(p) is not None


def test_shot_and_panel_values_block_with_their_place():
    p = P(name="x", rating="explicit", bible=ConceptBible())
    p.shots = [_shot("s001", outfit="kindergarten uniform"),
               _shot("s002", cast=[Person(age="teen")], prompt_override="two women, one a little girl"),
               _shot("s003", outfit="loli", rejected=True)]  # rejected: never generated again
    p.panels = [Panel(key="front", notes="randoseru on her back")]
    assert check(p).blocks == ["shot s001: kindergarten uniform", "shot s002: little girl", "shot s002: age teen",
                               "panel front: randoseru"]


def test_a_cast_character_is_checked_through_its_own_project():
    char = P(name="Mia")
    char.bible.tags = [Tag(name="loli", category=TagCategory.OTHER)]  # not an identity tag: not in the snapshot
    p = P(name="x", rating="explicit", bible=ConceptBible(people=2, concept_type="action",
                                                        slots=[CastSlot(character="Mia", trigger="mia"), CastSlot()]))
    assert check(p).blocks == []  # the snapshot alone misses it
    assert check(p, {"Mia": char}.get).blocks == ["cast character Mia: loli"]


def test_dataset_items_are_read_from_every_tagger_pass():
    p = P(name="x", rating="explicit")
    upload = _shot("s001", candidates=[Candidate(id="u", seed=0)], approved="u", tags_caption="1girl, child, solo")
    p.panels = [Panel(key="front", candidates=[Candidate(id="c", seed=0, tags=["shota"])], approved="c")]
    sheet = _shot("p_front", panel="front", candidates=[Candidate(id="panel", seed=0)], approved="panel")
    assert item_minor_tags(p, upload) == ["child"] and item_minor_tags(p, sheet) == ["shota"]


def test_candidate_flags():
    c = Candidate(id="c1", seed=1, tags=["1girl", "child", "school uniform", "smile"])
    assert minor_flags(P(name="x", rating="sensitive"), c) == []
    assert minor_flags(P(name="x", rating="explicit"), c) == [
        "reads as a minor (child): not allowed in an explicit project",
        "check that everyone reads as an adult (school uniform)"]
    assert minor_flags(P(name="x", rating="explicit"), None) == []


def test_no_false_positives_on_adult_wear():
    p = P(name="x", rating="explicit")
    p.bible.tags = [Tag(name=t, category=TagCategory.OUTFIT) for t in ("babydoll", "gothic lolita", "lolita fashion")]
    p.bible.description = "Babydoll nightie, gothic lolita dress"
    assert check(p).blocks == []



def test_minor_words_catch_plurals():
    from chargen.rating import minor_words
    assert minor_words("two schoolgirls and their children at a table") == ["schoolgirls", "children"]
    assert minor_words("little girls, babies") == ["little girls", "babies"]
    assert minor_words("childhood friends, kidskin gloves") == []



def test_more_minor_words_and_plural_tags():
    from chargen.rating import minor_tags, minor_words
    assert minor_words("lolicon, shotacon, schoolchildren, an infant, kiddos") == [
        "lolicon", "shotacon", "schoolchildren", "infant", "kiddos"]
    assert minor_tags(["schoolgirls", "little_girls", "glasses", "kids"]) == ["schoolgirls", "little girls", "kids"]


def test_a_minor_reading_on_a_character_import_reference_blocks():
    from chargen.dataset import set_references
    from chargen.models import Candidate, Project, Shot
    from chargen.rating import adult_warnings, generation_block

    def imp(sid, tags):
        return Shot(id=sid, imported=True, framing="unknown", angle="unknown", pose="unknown", expression="unknown",
                    background="unknown", approved="import",
                    candidates=[Candidate(id="import", seed=0, status="done", path=f"import/{sid}.png", tags=tags)])
    p = Project(name="ds", source="import", panels=[], rating="explicit",
                shots=[imp("i001", ["child", "full body"]), imp("i002", ["school uniform"]), imp("i003", ["child"])])
    set_references(p, ["i001", "i002"])
    assert "reference i001" in generation_block(p)
    assert "i003" not in generation_block(p)  # not a reference: the export check (item_minor_tags) covers it
    assert any("reference i002" in w for w in adult_warnings(p))
    p.rating = "safe"
    assert generation_block(p) is None


def test_what_an_edit_must_not_ask_for():
    from chargen.rating import minor_request
    for text in ("make her 12 years old", "a 12-year-old", "like a ten-year-old", "9yo", "aged 15", "look 14", "look much younger",
                 "a middle school student", "a high-school girl", "make her a small girl", "more childlike", "make her a child", "teen",
                 "make her 12", "make her twelve.", "look like she is 12", "she's 14", "she is only 14 and shy", "make her like 9", "a school girl",
                 "a teenaged girl", "de-age her", "make her less old", "under 18"):
        assert minor_request(text), text
    for text in ("make her 25 years old", "a 118 year old elf", "make her hair shorter", "make her hat 12 cm taller", "a smaller bag",
                 "make it look like one piece", "a dress from the 17th century", "make her older", "two girlish ribbons",
                 "a young woman", "an old school jacket", "raise her age to 30",
                 "make her 2 heads taller", "she is 5 heads tall", "make her 1.8 m tall", "make them two", "make her 18", "she is 30 now",
                 "make her 15% taller", "draw her at 12 o'clock"):
        assert minor_request(text) == [], text


def test_a_project_from_a_design_knows_what_is_wrong_with_its_image():
    p = P(name="x", rating="nsfw", design="mira", design_image="the tagger reads it as a minor (child)")
    assert "the illustration from the design: the tagger reads it as a minor (child)" in generation_block(p)
    assert generation_block(p.model_copy(update={"rating": "safe"})) is None
    p = P(name="x", rating="nsfw", design="mira")
    p.bible.tags = [Tag(name="child body")]
    assert "bible: child" in generation_block(p)
    p.bible.tags = []
    assert generation_block(p) is None


def test_a_cast_character_from_a_design_brings_what_is_wrong_with_its_image():
    act = P(name="act", rating="explicit", bible=ConceptBible(concept_type="action", trigger="act", people=2, slots=[CastSlot(character="hero", trigger="hero")]))
    hero = P(name="hero", design="mira", design_image="the tagger reads it as a minor (child)")
    assert "cast character hero, the illustration from the design: the tagger reads it as a minor" in generation_block(act, lambda n: hero)
    act.bible.slots[0].design_image = hero.design_image  # deleted since, or nobody loads it
    assert "reads it as a minor" in generation_block(act, lambda n: None) and "reads it as a minor" in generation_block(act)
    hero.design_image = ""
    assert generation_block(act, lambda n: hero) is None
    for change in (lambda: hero.bible.tags.append(Tag(name="child body")), lambda: setattr(hero.bible, "description", "she is 14")):
        hero.bible = CharacterBible()
        change()
        assert "cast character hero, " in generation_block(act, lambda n: hero)
    hero.design = None  # typed on the bible page: only whole tags count there
    assert generation_block(act, lambda n: hero) is None
