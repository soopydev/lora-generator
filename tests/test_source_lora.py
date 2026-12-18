"""Reading an old LoRA's metadata (design 2026-12-13). The counts are the real ones of the three trial LoRAs."""
import json

from chargen.source_lora import architecture, default_checkpoints, raw_trigger, suggest, tag_counts

MONEY = {"holding_money_pov": 79, "long hair": 54, "looking to the side": 36, "bangs": 34, "blue eyes": 33,
         "holding": 29, "covered navel": 28, "collarbone": 26, "hair ornament": 20, "blonde hair": 17, "pov": 17,
         "short hair": 16, "red leotard": 13, "white background": 5}
FEMALE_POV = {"female pov": 1426, "first person point of view": 1086, "female pov shot": 543, "multiple girls": 328,
              "2girls": 327, "pov": 308, "1girl": 182, "solo": 104, "indoors": 103, "blush": 83, "lying": 59,
              "night": 34, "dress": 33}
STARLILY = {"starlily": 1000, "white hair": 1000, "multicolored hair": 997, "virtual youtuber": 995, "1girl": 991,
           "black hair": 989, "collar": 914, "long hair": 889, "solo": 873, "animal ears": 829, "blush": 822,
           "tattoo": 810, "purple eyes": 744, "bikini": 552, "school uniform": 419, "smile": 380}


def meta(counts, **extra):
    return {"ss_tag_frequency": json.dumps({"img": counts}), **extra}


def test_architecture_reads_the_metadata():
    assert architecture("a.safetensors", {"modelspec.architecture": "stable-diffusion-xl-v1-base/lora"}) == "sdxl"
    assert architecture("a.safetensors", {"ss_base_model_version": "sdxl_base_v0-9"}) == "sdxl"
    assert architecture("a.safetensors", {"ss_base_model_version": "sd_1.5"}) == "other"
    assert architecture("a.safetensors", {"modelspec.architecture": "zimage"}) == "other"
    assert architecture("a.safetensors", {}) == ""  # unknown: offered with a warning


def test_architecture_trusts_the_folder_before_the_metadata():
    # 15 real Anima LoRAs say stable-diffusion-v1, one says stable-diffusion-xl
    assert architecture("Anima\\x.safetensors", {"modelspec.architecture": "stable-diffusion-xl/lora"}) == "other"
    assert architecture("chargen\\Rika\\1\\rikachr.safetensors", {}) == "other"  # chargen's own links
    assert architecture("Illustrious\\x.safetensors", {}) == "sdxl"


def test_tag_counts_sums_the_datasets_and_survives_odd_metadata():
    m = {"ss_tag_frequency": json.dumps({"a": {"Long_Hair ": 2, "": 5}, "b": {"long hair": 3, "x": "no"}})}
    assert tag_counts(m) == {"long hair": 5}
    assert tag_counts({"ss_tag_frequency": {"a": {"smile": 1}}}) == {"smile": 1}  # already parsed
    for bad in ({}, {"ss_tag_frequency": "{"}, {"ss_tag_frequency": "[]"}, {"ss_tag_frequency": '{"a": 3}'}):
        assert tag_counts(bad) == {}


def test_trigger_keeps_the_files_spelling():
    assert raw_trigger(meta(MONEY)) == "holding_money_pov"
    assert raw_trigger(meta(FEMALE_POV)) == "female pov"
    assert raw_trigger(meta(STARLILY)) == "starlily"  # not "white hair", as frequent
    assert raw_trigger(meta(STARLILY, **{"modelspec.trigger_phrase": "star lily"})) == "star lily"
    assert raw_trigger({}) == ""


def test_a_frequent_people_tag_is_not_a_concept_tag():
    s = suggest("action", tag_counts(meta(MONEY)), "holding_money_pov")
    assert s.core == []  # the file never names the money: the probe has to
    assert "long hair" in s.seen and "holding" in s.seen
    assert s.pov and s.extra == ["pov"] and s.people == 1


def test_female_pov_is_a_pov_seen_by_a_woman():
    s = suggest("action", tag_counts(meta(FEMALE_POV)), "female pov")
    assert s.pov and s.viewer == "1girl"
    assert s.core == ["first person point of view"]  # 76 %; "female pov shot" has 38 %
    assert s.genders == "women"


def test_character_tags_are_sorted_and_the_trigger_left_out():
    s = suggest("character", tag_counts(meta(STARLILY)), "starlily")
    assert {"white hair", "long hair", "purple eyes", "tattoo"} <= set(s.core)
    assert "collar" in s.core and "bikini" in s.core  # 55 %: the user decides about the outfit
    assert not {"starlily", "1girl", "solo", "blush", "school uniform", "virtual youtuber"} & set(s.core)
    assert "school uniform" in s.seen and not s.pov


def test_people_come_from_the_count_tags():
    assert suggest("action", {"hug": 50, "2girls": 40, "solo": 3}, "hug").people == 2
    assert suggest("action", {"kabedon": 50, "1girl": 45, "1boy": 45}, "kabedon").people == 2
    both = suggest("action", {"wave": 50, "1girl": 25, "1boy": 22, "solo": 47}, "wave")
    assert both.people == 1 and both.genders == "both"
    assert suggest("outfit", {"suitx": 50, "1boy": 50}, "suitx").genders == "men"


def test_default_checkpoints_are_the_illustrious_ones():
    names = ["sam3.1_multiplex_fp16.safetensors", "waiIllustriousSDXL_v160.safetensors",
             "prefectIllustriousXL_v3.safetensors", "sdpose_wholebody_fp16.safetensors"]
    assert default_checkpoints(names) == ["waiIllustriousSDXL_v160.safetensors", "prefectIllustriousXL_v3.safetensors"]


def test_a_few_stray_count_tags_decide_nothing():
    # the real Money file: 79 images, "solo" on 3 and "1boy" on 1
    s = suggest("outfit", {"holding money pov": 79, "solo": 3, "1boy": 1}, "holding_money_pov")
    assert s.genders == "both"
    assert suggest("action", {"hug": 79, "2girls": 2}, "hug").people == 1
