from chargen.concept_vocab import (ACTION_AXES, ACTION_PANELS, OUTFIT_AXES, OUTFIT_PANELS, mannequins, panel_size,
                                   shot_size)


def test_panels_per_concept_type():
    assert OUTFIT_PANELS == ["front", "side", "back"]
    assert ACTION_PANELS == ["front", "three_quarter", "side"]


def test_axes_show_what_the_concept_needs():
    assert "close_up" not in OUTFIT_AXES["framing"] and "portrait" in OUTFIT_AXES["framing"]
    assert list(ACTION_AXES["framing"]) == ["full_body", "upper_body"]  # spike: cowboy zooms changed nothing
    assert list(ACTION_AXES["pose"]) == ["action"]
    assert list(OUTFIT_AXES) == list(ACTION_AXES) == ["framing", "angle", "pose", "expression", "background"]


def test_groups_get_landscape_canvases():
    assert shot_size("full_body", 1) == (1024, 1536) and shot_size("full_body", 2) == (1536, 1024)
    assert panel_size("front", 1) == (1024, 1536) and panel_size("front", 3) == (1536, 1024)


def test_mannequin_wording():
    assert mannequins(1) == ("a plain featureless grey mannequin (smooth grey skin, no face, no hair, an average, "
                             "neutral build, no jewelry)")
    assert mannequins(2) == ("two plain featureless grey mannequins (smooth grey skin, no faces, no hair, average, "
                             "neutral builds, no jewelry)")


def test_default_pool_keeps_feminine_traits_off_the_men():
    from chargen.concept_vocab import DEFAULT_SUBJECT_POOL as pool, GENDERED_DIMS
    assert GENDERED_DIMS == ("body", "hair_style", "outfit")
    for value, dim in (("twintails", "hair_style"), ("bob cut", "hair_style"), ("curvy", "body"), ("sundress", "outfit")):
        assert value not in pool[dim] and value in pool[f"{dim}:1girl"]
    assert "undercut" in pool["hair_style:1boy"] and "muscular" in pool["body:1boy"]
    assert "jacket, pants" in pool["outfit"] and not any("trousers" in v for v in pool["outfit"])


def test_pool_values_list_only_the_genders_dealt():
    from chargen.concept_vocab import pool_values, value_genders
    pool = {"gender": ["1girl"], "hair_style": ["short hair"], "hair_style:1girl": ["bob cut"],
            "hair_style:1boy": ["buzz cut"]}
    assert pool_values(pool, "hair_style") == ["short hair", "bob cut"]
    assert pool_values(pool, "skin") == []
    assert value_genders(pool, "hair_style", "bob cut") == ["1girl"]
    assert value_genders(pool, "hair_style", "short hair") == ["1girl"]  # shared: every dealt gender
    assert value_genders(pool, "hair_style", "buzz cut") == []  # men are not dealt in this pool


def test_value_genders_for_both_lists_the_gender_trait_and_an_empty_gender_list():
    from chargen.concept_vocab import pool_values, value_genders
    both = {"gender": ["1girl", "1boy"], "hair_style:1girl": ["ponytail"], "hair_style:1boy": ["ponytail"]}
    assert value_genders(both, "hair_style", "ponytail") == ["1girl", "1boy"]  # batch B review: not the first only
    assert value_genders(both, "gender", "1boy") == ["1boy"] and value_genders(both, "gender", "1other") == []
    # no gender list: the cast deals the Person default (1girl), so its lists count
    assert pool_values({"hair_style:1girl": ["bob cut"]}, "hair_style") == ["bob cut"]


def test_hair_styles_that_did_not_render_are_gone():
    # spike 2026-12-04 (tools/vocab_experiment.py hair): afro drew very short hair, hime cut and half updo tied-back
    # hair, double bun one bun, side ponytail a plain ponytail
    from chargen.concept_vocab import DEFAULT_SUBJECT_POOL
    drawn = {v for k, vs in DEFAULT_SUBJECT_POOL.items() if k.startswith("hair_style") for v in vs}
    assert not drawn & {"afro", "hime cut", "half updo", "double bun", "side ponytail"}
    assert {"messy hair", "swept bangs", "undercut", "high ponytail"} <= drawn  # tagger missed them, the images did not


def test_view_from_tags():
    from chargen.concept_vocab import view_from_tags
    assert view_from_tags(["2girls", "from behind", "hug"]) == "back"
    assert view_from_tags(["from side"]) == "side"
    assert view_from_tags(["from above", "from side"]) == "above"  # the camera height decides first
    assert view_from_tags(["hug"]) == "three_quarter"  # front and three-quarter: the tagger cannot tell


def test_interaction_panel_keys():
    from chargen.concept_vocab import concept_panel_keys, view_index
    assert concept_panel_keys("action", "both", people=2, refs=3) == ["view1", "view2", "view3"]
    assert concept_panel_keys("action", "both", people=1, refs=3) == ["front", "three_quarter", "side"]
    assert concept_panel_keys("outfit", "both", people=1, refs=2) == ["front", "side", "back", "front_m", "side_m",
                                                                      "back_m"]
    assert view_index("view3") == 2 and view_index("front") is None and view_index("viewx") is None


def test_pov_actions_get_one_view_panel_per_reference_even_alone():
    from chargen.concept_vocab import concept_panel_keys
    assert concept_panel_keys("action", "both", 1, 3, camera="pov") == ["view1", "view2", "view3"]
    assert concept_panel_keys("action", "both", 1, 3) == ["front", "three_quarter", "side"]


def test_pov_canvas_follows_the_reference_shape():
    from chargen.concept_vocab import pov_size
    assert pov_size((1256, 1672), 1) == (1152, 1536)
    assert pov_size((1920, 1080), 1) == (1664, 928)
    assert pov_size((1080, 1920), 1) == (928, 1664) and pov_size((1000, 1500), 1) == (1024, 1536)
    assert pov_size((1600, 1200), 1) == (1536, 1152)
    assert pov_size((1000, 1000), 2) == (1328, 1328)
    assert pov_size(None, 1) == (1152, 1536) and pov_size(None, 2) == (1536, 1152)  # old projects


def test_without_mannequins_every_concept_gets_one_view_panel_per_reference():
    from chargen.concept_vocab import concept_panel_keys
    assert concept_panel_keys("outfit", "both", refs=2, mannequins=False) == ["view1", "view2"]
    assert concept_panel_keys("action", "women", people=1, refs=3, mannequins=False) == ["view1", "view2", "view3"]
    assert concept_panel_keys("action", "both", people=1, refs=3) == ["front", "three_quarter", "side"]  # unchanged
