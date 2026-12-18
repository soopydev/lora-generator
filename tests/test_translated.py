"""Projects drawn by an old LoRA (design 2026-12-13): prompts, axes, verdicts, captions."""
import random

from chargen.kinds import kind_of
from chargen.kinds.translated import original_prompt, probe_prompt, source_negative
from chargen.models import (Candidate, CharacterBible, ConceptBible, Person, ProbeCell, Project, Shot, SourceLora, Tag,
                            TagCategory)
from chargen.source_lora import added_tags, readable_tags, shared_tags
from chargen.tags import split_tags

CKPTS = ["waiIllustrious.safetensors", "hassakuXLIllustrious.safetensors"]


def concept(kind="action", trigger="holding_money_pov", tags=("holding money",), extra=(), stored=None, **bible):
    return Project(name="t", source="lora", panels=[],
                   source_lora=SourceLora(file="m.safetensors", trigger=trigger, extra=list(extra), checkpoints=CKPTS,
                                          tags=stored or {}),
                   bible=ConceptBible(concept_type=kind, trigger="moneycpt", tags=list(tags), **bible))


def character(**options):
    p = Project(name="t", source="lora", panels=[],
                source_lora=SourceLora(file="s.safetensors", trigger="starlily", checkpoints=CKPTS),
                bible=CharacterBible(trigger="lilychr", tags=[Tag(name="white hair", category=TagCategory.IDENTITY),
                                                              Tag(name="blue collar", category=TagCategory.OUTFIT)]))
    for k, v in options.items():
        setattr(p.options, k, v)
    return p


def shot(**kw):
    return Shot(**({"id": "s001", "framing": "full_body", "angle": "side", "pose": "sitting", "expression": "smile",
                    "background": "park"} | kw))


def prompt(p, s):
    return kind_of(p).shot_prompt(p, s, [])


def test_the_kind_has_no_sheet_and_no_references():
    for p in (concept(), concept("outfit"), character()):
        k = kind_of(p)
        assert k.panel_keys(p) == [] and k.sheet_shots(p) == [] and k.shot_refs(p, shot()) == []
        assert k.reframe(p, shot(framing="upper_body")) is None and k.background_fix(p, shot(), ["simple background"]) is None
        k.after_analyze(p)
        assert p.panels == []


def test_character_prompt_order():
    assert prompt(character(), shot()) == (
        "masterpiece, best quality, amazing quality, very aesthetic, general, 1girl, solo, starlily, white hair, "
        "blue collar, full body, from side, sitting, smile, outdoors, park, tree, day")
    swapped = prompt(character(), shot(outfit="red dress"))
    assert "red dress" in swapped and "blue collar" not in swapped


def test_action_prompt_names_one_persons_traits_and_keeps_the_trigger_verbatim():
    p = concept(extra=["pov", "pov hands"], camera="pov")
    s = shot(framing="upper_body", pose="action", angle="front", viewer=Person(gender="1boy"),
             cast=[Person(gender="1girl", age="adult", body="tall", skin="tan skin", hair_color="red hair",
                          hair_style="short hair", outfit="suit")])
    tags = [t.strip() for t in prompt(p, s).split(",")]
    assert tags[5:11] == ["1girl", "1boy", "holding_money_pov", "pov", "pov hands", "holding money"]
    assert {"tall", "tan skin", "red hair", "short hair", "suit", "smile"} <= set(tags)
    assert not {"solo", "upper body", "adult"} & set(tags)  # the LoRA frames a POV; "adult" is no booru tag


def test_groups_get_few_traits_per_person():
    p = concept(people=2)
    s = shot(pose="action", cast=[Person(hair_color="red hair", hair_style="twintails", skin="tan skin", outfit="suit"),
                                  Person(hair_color="blue hair", hair_style="bob cut", outfit="kimono")])
    tags = split_tags(prompt(p, s))
    assert "2girls" in tags and {"red hair", "suit", "blue hair", "kimono"} <= set(tags)
    assert not {"solo", "twintails", "bob cut", "tan skin"} & set(tags)


def test_parentheses_are_escaped_once():
    p = concept(trigger=r"wiz \(konosuba\)", tags=["lily (flower)"])
    text = prompt(p, shot(pose="action"))
    assert r"wiz \(konosuba\)" in text and r"lily \(flower\)" in text and r"\\(" not in text


def test_prompt_override_is_sent_as_typed():
    assert prompt(character(), shot(prompt_override="just (this:1.2)")) == "just (this:1.2)"


def test_the_setting_replaces_the_background():
    p = concept(setting="at a bar counter")
    key = next(iter(kind_of(p).axes(p)["background"]))
    assert "at a bar counter" in prompt(p, shot(pose="action", background=key))


def test_an_action_plans_only_angles_its_lora_knows():
    stored = {"hug": 100, "from side": 10, "from above": 1, "upper body": 30}
    k = kind_of(p := concept(stored=stored))
    assert list(k.axes(p)["angle"]) == ["front", "three_quarter", "side"]  # from above: 1 %, from behind: never
    assert list(k.axes(p)["framing"]) == ["upper_body"]
    unknown = concept()
    assert list(k.axes(unknown)["angle"]) == ["front", "three_quarter"]
    assert list(k.axes(unknown)["framing"]) == ["full_body", "upper_body"]
    outfit = concept("outfit", stored=stored)
    assert len(k.axes(outfit)["angle"]) == 6  # an outfit can be turned


def test_a_pov_never_waits_for_full_body_images():
    from chargen.dataset import meter
    p = concept(camera="pov", extra=["pov"])
    assert not next(r for r in meter(p).rules if r.name == "full body").plannable


def test_fill_shots_rotate_the_checkpoints():
    for p in (concept(), character()):
        k, rng = kind_of(p), random.Random(1)
        shots = [k.fill_shot(p, None, None, rng) for _ in range(6)]
        assert sorted(s.checkpoint for s in shots) == sorted(CKPTS * 3) and shots == p.shots
    k.fill_shot(p, "background", "night", None)  # the review page's +1 passes no rng


def test_character_fill_shots_vary_the_outfit_in_its_share():
    p = character(outfit_mode="varied", alt_outfits=["suit", "kimono"], alt_outfit_share=0.5)
    k, rng = kind_of(p), random.Random(2)
    shots = [k.fill_shot(p, "framing", "full_body", rng) for _ in range(8)]
    assert sum(bool(s.outfit) for s in shots) == 4 and {s.outfit for s in shots} == {None, "suit", "kimono"}


def test_sizes_are_sdxl_ones():
    for p in (concept(people=2), character()):
        for framing in ("full_body", "upper_body"):
            w, h = kind_of(p).shot_size(p, shot(framing=framing, cast=[Person(), Person()]))
            assert w % 64 == h % 64 == 0 and 0.95 < w * h / 1024**2 < 1.05


def test_verdict_concept_missing_needs_readable_tags():
    p = concept()
    c = lambda *tags: Candidate(id="c", seed=1, status="done", path="x.png", tags=["1girl", "solo", *tags])
    s = shot(pose="action", cast=[Person()])
    k = kind_of(p)
    assert k.verdict(p, s, c("smile")) == []  # nothing the tagger is known to read: it cannot judge
    p.source_lora.readable = ["money", "holding money"]
    assert k.verdict(p, s, c("smile")) == ["concept missing: no money, holding money"]
    assert k.verdict(p, s, c("money")) == []
    assert k.verdict(p, s, Candidate(id="c", seed=1)) == []  # not read yet


def test_verdict_people():
    p = concept(people=2)
    k = kind_of(p)
    s = shot(pose="action", cast=[Person(), Person(gender="1boy")])
    c = lambda tags: Candidate(id="c", seed=1, status="done", tags=split_tags(tags))
    assert k.verdict(p, s, c("1girl, 1boy")) == []
    assert k.verdict(p, s, c("1girl, solo")) == ["only one person"]
    assert k.verdict(p, s, c("2girls, 1boy")) == ["3 people instead of 2"]
    assert k.verdict(p, s, c("2girls")) == ["no man, though one was planned"]
    pov = concept(camera="pov", extra=["pov", "pov hands"])
    one = shot(pose="action", cast=[Person()], viewer=Person(gender="1boy"))
    assert k.verdict(pov, one, c("1girl, 1boy, pov")) == [] == k.verdict(pov, one, c("1girl, solo, pov"))
    assert k.verdict(pov, one, c("2girls, 1boy")) == ["3 people instead of 1 and the viewer"]


def test_plan_notes_are_separate_from_the_verdict():
    p = character()
    c = Candidate(id="c", seed=1, status="done", tags=["1girl", "solo", "white hair", "white background"])
    k = kind_of(p)
    assert k.verdict(p, shot(), c) == []
    assert "not a side view" in k.mismatches(p, shot(), c)


def test_captions_absorb_the_old_trigger():
    p = concept(trigger="female pov", tags=["breasts apart"], camera="pov", extra=["pov"])
    s = shot(pose="action", cast=[Person()], tagger_tags=["1girl", "solo", "female pov", "pov", "smile"])
    assert kind_of(p).tag_caption(p, s) == "1girl, solo, moneycpt, pov, smile"
    q = character()
    q.source_lora.trigger = "Star_Lily"
    assert "star lily" not in kind_of(q).tag_caption(q, shot(tagger_tags=["1girl", "star lily", "smile"]))


def _probed(p, readings):
    """readings: (checkpoint index, strength, tags)"""
    p.source_lora.probe = [ProbeCell(id=f"b{i}", seed=1, status="done", checkpoint=CKPTS[c], strength=st, text="x",
                                     tags=split_tags(tags)) for i, (c, st, tags) in enumerate(readings)]
    return p


def test_the_probe_finds_what_the_lora_adds():
    p = _probed(concept(tags=[], trigger="holding_money_pov"), [
        (0, 0, "1girl, solo, smile"), (0, 0.8, "1girl, money, holding money, long hair"), (0, 1.0, "1girl, money, smile"),
        (1, 0, "1girl, long hair"), (1, 0.8, "1girl, money, holding money"), (1, 1.0, "1girl, banknote, hat")])
    assert added_tags(p) == ["money", "holding money"]  # in at least half of the four; long hair is a person's
    p.bible.tags = ["money", "holding money", "cash"]
    assert readable_tags(p, 0.8, CKPTS) == ["money", "holding money"]
    assert readable_tags(p, 1.0, CKPTS[1:]) == []


def test_tags_the_checkpoint_draws_from_the_trigger_alone_are_offered_apart():
    # the real Money probe: "holding_money_pov" makes the base model draw money too, without the LoRA
    p = _probed(concept(tags=[], trigger="holding_money_pov"), [
        (0, 0, "1girl, money, holding money, looking at viewer"), (0, 0.8, "1girl, money, holding money, playboy bunny"),
        (1, 0, "1girl, money, holding money, long hair"), (1, 0.8, "1girl, money, holding money, playboy bunny, long hair")])
    assert added_tags(p) == ["playboy bunny"]
    assert shared_tags(p) == ["money", "holding money"]
    p.source_lora.probe[0].text = p.source_lora.probe[1].text = p.source_lora.probe[3].text = "1girl, money"
    assert shared_tags(p) == ["holding money"]  # what the prompt names says nothing


def test_the_probe_of_a_character_offers_looks_and_clothes():
    p = _probed(character(), [(0, 0, "1girl"), (0, 0.8, "1girl, purple eyes, hat, outdoors, white hair")])
    assert added_tags(p) == ["purple eyes", "hat"]  # white hair is a bible tag already


def test_probe_prompt_is_a_plain_shot():
    text = probe_prompt(concept())
    assert "holding_money_pov" in text and "white background" in text and "1girl" in text


def test_original_prompt_speaks_the_old_loras_language():
    p = concept(extra=["pov"])
    text = original_prompt(p, "masterpiece, best quality, score_7, safe, 1girl, solo, moneycpt, pov, indoors")
    assert text == ("masterpiece, best quality, amazing quality, very aesthetic, general, 1girl, solo, "
                    "holding_money_pov, pov, holding money, indoors")
    bare = original_prompt(p, "masterpiece, best quality, score_7, safe, 1girl, indoors")
    assert "holding" not in bare  # the row without the trigger stays without it


def test_adults_only_negative_keeps_minors_out():
    assert "nsfw" in source_negative("safe") and "nsfw" not in source_negative("explicit")
    assert "child" in source_negative("explicit")


# ---------- the real Money run: what the tagger makes of the viewer's hand ----------
def test_pov_verdicts_on_real_readings():
    p = concept(camera="pov", extra=["pov"], tags=["money"])
    k = kind_of(p)

    def notes(subject, viewer, tags):
        s = shot(pose="action", cast=[Person(gender=subject)], viewer=Person(gender=viewer))
        return k.verdict(p, s, Candidate(id="c", seed=1, tags=split_tags("money, solo focus, pov, pov hands, " + tags)))
    # one man, read as 1boy, 2boys and 1other at once (s024, s055, s058)
    assert notes("1boy", "1boy", "1boy, male focus, multiple boys, 2boys, 1other") == []
    assert notes("1boy", "1girl", "male focus, multiple boys, 2boys, 1other") == []
    assert notes("1boy", "1boy", "1girl, 1boy, male focus, 1other") == []  # s028
    # one woman and the hand: 1boy, 1other or both, whoever the viewer is (s002, s011)
    assert notes("1girl", "1boy", "1girl, 1boy, 1other") == []
    assert notes("1girl", "1girl", "1girl, 1boy") == []
    # a woman where a man was planned: the 1boy is only the hand (s005, s015, s023)
    for seen in ("1girl, 1boy", "1girl", "1girl, 1boy, 1other"):
        assert notes("1boy", "1girl", seen) == ["a woman, though a man was planned"]
    assert notes("1girl", "1boy", "1boy, male focus, 1other") == ["a man, though a woman was planned"]
    assert notes("1girl", "1boy", "2girls, 1boy") == ["3 people instead of 1 and the viewer"]


def test_captions_count_each_person_once():
    p = concept(camera="pov", extra=["pov"], tags=["money"])
    k = kind_of(p)

    def caption(tags, viewer="1boy"):
        s = shot(pose="action", cast=[Person()], viewer=Person(gender=viewer))
        s.tagger_tags = split_tags(tags)
        return split_tags(k.tag_caption(p, s))
    tags = caption("1boy, multiple boys, 2boys, 1other, pov hands, smile")
    assert "2boys" in tags and not {"1boy", "1other"} & set(tags)
    tags = caption("1girl, 1boy, 1other, pov hands, smile")
    assert {"1girl", "1boy"} <= set(tags) and "1other" not in tags
    assert "1other" in caption("1other, pov hands, smile")  # all it saw


def test_a_lone_man_is_prompted_with_male_focus():
    # the real Money run: half the planned men came out as women; with the tag 8 of 10 of those seeds drew a man
    for p in (concept(camera="pov", extra=["pov"]), concept()):
        prompt = lambda *cast: split_tags(kind_of(p).shot_prompt(p, shot(pose="action", cast=list(cast)), []))
        assert "male focus" in prompt(Person(gender="1boy"))
        assert "male focus" not in prompt(Person(gender="1girl"))
        assert "male focus" not in prompt(Person(gender="1boy"), Person(gender="1girl"))


def test_pov_sentences_get_no_example_to_copy():
    # the real Money run: 33 of 60 captions gave bare hands the "black sleeves" of the instruction's example
    p = concept(camera="pov", extra=["pov"])
    s = shot(pose="action", cast=[Person()], viewer=Person(gender="1boy"))
    text = kind_of(p).nl_instruction(p, s)
    assert "black sleeves" not in text and "for example" not in text
    assert "viewer's hands show" in text and "only if you see them" in text


def test_a_translated_datasets_angles_follow_the_weights():
    # the real translated run: 48 random top-up shots had 11 back views and no front view
    from collections import Counter
    from chargen.dataset import plan_topup
    for seed in range(10):
        p = character()
        plan_topup(p, kind_of(p), random.Random(seed))
        n, angles = len(p.shots), Counter(s.angle for s in p.shots)
        assert angles["front"] + angles["three_quarter"] >= 0.45 * n, angles
        assert angles["front"] >= 0.2 * n and angles["back"] <= 0.2 * n, angles
        assert len(Counter(s.expression for s in p.shots)) >= 6


def test_a_close_up_names_only_what_it_shows():
    # the real translated run: with outfit, chest and tail in the prompt 1 of 14 close-ups was read as one; without, 7 of 7
    p = character()
    p.bible.tags += [Tag(name=t, category=TagCategory.IDENTITY) for t in
                     ("purple eyes", "chest tattoo", "large breasts", "cetacean tail", "facial tattoo", "long hair")]
    prompt = lambda framing: set(split_tags(kind_of(p).shot_prompt(p, shot(framing=framing), [])))
    body = {"chest tattoo", "large breasts", "cetacean tail"}
    assert not body & prompt("close_up")
    assert {"white hair", "purple eyes", "facial tattoo", "long hair", "starlily", "close-up"} <= prompt("close_up")
    for framing in ("portrait", "upper_body", "full_body"):
        assert body <= prompt(framing)


# ---------- findings of the review before the merge ----------
def _character(outfit=(), identity=("white hair",), **options):
    p = character(**options)
    p.bible.tags = [Tag(name=t, category=TagCategory.OUTFIT) for t in outfit] + [
        Tag(name=t, category=TagCategory.IDENTITY) for t in identity]
    return p


def test_a_close_up_keeps_what_is_worn_on_the_head_and_neck():
    seen = ["glasses", "eyepatch", "witch hat", "hair ribbon", "earrings", "mask", "headphones", "choker", "blue collar"]
    hidden = ["blue sailor collar", "skirt", "bikini", "collared shirt", "navel piercing"]
    look = ["hair slicked back", "head wings", "low twintails", "low twin tails", "animal ears", "facial tattoo", "purple eyes"]
    below = ["shoulder tattoo", "hand tattoo", "large pectorals", "wide hips", "claws", "angel wings", "fox tail"]
    p = _character([*seen, *hidden], [*look, *below])
    tags = set(split_tags(kind_of(p).shot_prompt(p, shot(framing="close_up"), [])))
    assert {*seen, *look} <= tags
    assert not {*hidden, *below} & tags
    # an outfit set on the shot itself is the user's: it stays
    assert "red dress" in split_tags(kind_of(p).shot_prompt(p, shot(framing="close_up", outfit="red dress"), []))


def test_a_close_up_is_judged_by_what_it_shows():
    p = _character(["skirt", "choker"], ["cetacean tail", "white hair"])
    read = lambda tags: Candidate(id="c", seed=1, tags=split_tags(tags))
    verdict = lambda framing, tags: kind_of(p).verdict(p, shot(framing=framing), read(tags))
    p.source_lora.readable = ["cetacean tail", "skirt"]
    assert verdict("close_up", "1girl, smile") == []
    assert verdict("full_body", "1girl, smile") == ["off-model: missing cetacean tail, skirt"]
    p.source_lora.readable = ["cetacean tail", "white hair", "choker"]
    assert verdict("close_up", "1girl, smile") == ["off-model: missing white hair, choker"]


def test_a_varied_close_up_is_not_captioned_as_the_outfit():
    # its prompt does not ask for the outfit: what it wears is named as it is
    p = _character(["sailor shirt", "skirt"], outfit_mode="varied")
    k = kind_of(p)

    def captions(framing, tags, outfit=None):
        s = shot(framing=framing, outfit=outfit)
        s.tagger_tags = split_tags(tags)
        return split_tags(k.tag_caption(p, s)), k.nl_instruction(p, s)
    tags, nl = captions("close_up", "1girl, white hair, black shirt, smile")
    assert "black shirt" in tags and "lilychr outfit" not in tags and "white hair" not in tags
    assert "outfit" not in nl and "Describe the clothing briefly" in nl
    tags, nl = captions("close_up", "1girl, white hair, smile")
    assert "lilychr outfit" not in tags and "lilychr outfit" not in nl
    tags, nl = captions("upper_body", "1girl, white hair, sailor shirt, smile")
    assert "lilychr outfit" in tags and "sailor shirt" not in tags and "lilychr outfit" in nl
    p.options.outfit_mode = "fixed"
    assert "black shirt" not in captions("close_up", "1girl, black shirt, smile")[0]  # the trigger stands for it


def test_a_man_seen_by_a_woman_is_not_a_woman():
    # "1girl" is the viewer's own body in a female POV
    def notes(p, viewer, tags):
        s = shot(pose="action", cast=[Person(gender="1boy")], viewer=Person(gender=viewer))
        return kind_of(p).verdict(p, s, Candidate(id="c", seed=1, tags=split_tags(tags)))
    wrong = ["a woman, though a man was planned"]
    p = concept(camera="pov", extra=["pov"], tags=["kiss"])
    assert notes(p, "1girl", "1girl, 1boy, hetero, pov") == []
    assert notes(p, "1girl", "1girl, 1boy, female pov") == []
    assert notes(p, "1boy", "1girl, 1boy, hetero, pov") == wrong  # no woman but the one on screen
    assert notes(p, "1girl", "1girl, hetero, pov") == wrong
    p = concept(camera="pov", extra=["pov"], tags=["kiss"], trigger="female pov")
    assert notes(p, "1girl", "1girl, 1boy, pov") == []


def test_pov_counts_other_people_and_crowds():
    p = concept(camera="pov", extra=["pov"], tags=["kiss"], people=2)
    s = shot(pose="action", cast=[Person(), Person(gender="1other")], viewer=Person(gender="1boy"))
    read = lambda tags: Candidate(id="c", seed=1, tags=split_tags(tags))
    assert kind_of(p).verdict(p, s, read("1girl, 1other, pov")) == []
    s.tagger_tags = split_tags("1girl, 1other, pov")
    assert "1other" in split_tags(kind_of(p).tag_caption(p, s))
    p = concept(camera="pov", extra=["pov"], tags=["kiss"])
    s = shot(pose="action", cast=[Person(gender="1boy")], viewer=Person(gender="1boy"))
    assert kind_of(p).verdict(p, s, read("1girl, 3boys")) == ["4 people instead of 1 and the viewer"]


def test_shared_tags_leave_out_weighted_prompt_tags_and_generic_ones():
    p = _probed(concept(tags=[]), [(0, 0, "money, holding, solo focus, blurry, banknote"),
                                   (0, 0.8, "money, holding, solo focus, blurry, banknote")])
    for c in p.source_lora.probe:
        c.text = "1girl, (money:1.2)"
    assert shared_tags(p) == ["banknote"]


def test_top_ups_make_up_for_rejected_shots():
    from collections import Counter
    p, rng = character(), random.Random(3)
    for _ in range(24):
        kind_of(p).fill_shot(p, None, None, rng)
    for s in p.shots:
        s.rejected = s.angle == "front"
    for _ in range(24):
        kind_of(p).fill_shot(p, None, None, rng)
    left = Counter(s.angle for s in p.shots if not s.rejected)
    assert left["front"] >= 0.2 * sum(left.values()), left
