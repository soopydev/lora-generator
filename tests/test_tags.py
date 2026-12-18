import pytest

from chargen.models import TagCategory as C
from chargen.tags import classify, normalize, split_tags


def test_normalize_follows_anima_rules():
    assert normalize(" Blue_Hair ") == "blue hair"
    assert normalize("score_9") == "score_9"
    assert normalize(r"watercolor_\(medium\)") == "watercolor (medium)"


def test_split_dedups_and_drops_empty():
    assert split_tags("1girl, solo,, blue_hair, Blue hair") == ["1girl", "solo", "blue hair"]


@pytest.mark.parametrize("tag,cat", [
    ("blue hair", C.IDENTITY), ("red eyes", C.IDENTITY), ("cat ears", C.IDENTITY), ("long hair", C.IDENTITY),
    ("hair ribbon", C.OUTFIT), ("school uniform", C.OUTFIT), ("earrings", C.OUTFIT), ("black thighhighs", C.OUTFIT),
    ("watercolor (medium)", C.STYLE), ("sketch", C.STYLE), ("monochrome", C.STYLE),
    ("closed eyes", C.OTHER), ("looking at viewer", C.OTHER), ("smile", C.OTHER), ("hand in own hair", C.OTHER),
    ("collarbone", C.OTHER),
    # common WD14 tags the first word lists missed
    ("animal ear fluff", C.IDENTITY), ("two side up", C.IDENTITY), ("hime cut", C.IDENTITY), ("double bun", C.IDENTITY),
    ("dark-skinned female", C.IDENTITY), ("single horn", C.IDENTITY), ("multiple tails", C.IDENTITY),
    ("flat chest", C.IDENTITY), ("sharp teeth", C.IDENTITY), ("facial mark", C.IDENTITY),
    ("whisker markings", C.IDENTITY), ("beauty mark", C.IDENTITY), ("muscular female", C.IDENTITY),
    ("arm tattoo", C.IDENTITY), ("arm warmers", C.OUTFIT), ("wrist cuffs", C.OUTFIT), ("thigh strap", C.OUTFIT),
    ("neckerchief", C.OUTFIT), ("sleeveless", C.OUTFIT), ("off shoulder", C.OUTFIT), ("eyepatch", C.OUTFIT),
    ("arm ribbon", C.OUTFIT), ("hands on hips", C.OTHER), ("arms behind back", C.OTHER), ("arms up", C.OTHER),
    # spike 1 leaks: compound and generic clothing tags
    ("miniskirt", C.OUTFIT), ("pencil skirt", C.OUTFIT), ("sundress", C.OUTFIT), ("high heels", C.OUTFIT),
    ("formal", C.OUTFIT), ("office lady", C.OUTFIT), ("undershirt", C.OUTFIT), ("raincoat", C.OUTFIT),
    ("blazer", C.OUTFIT), ("notched lapels", C.OUTFIT),
    # expression / symbol tags that share words with identity tags
    ("clenched teeth", C.OTHER), ("teeth", C.OTHER), ("upper teeth only", C.OTHER), ("spoken question mark", C.OTHER),
])
def test_classify(tag, cat):
    assert classify(tag) is cat


def test_count_people():
    from chargen.tags import count_people
    assert count_people(["1boy", "2girls", "hug"]) == 3
    assert count_people(["solo", "1girl"]) == 1
    assert count_people(["multiple girls", "1boy"]) is None and count_people(["6+boys"]) is None  # not exact
    assert count_people(["3girls", "multiple girls"]) == 3  # danbooru adds "multiple girls" to exact counts
    assert count_people(["2girls", "multiple girls", "1boy"]) == 3
    assert count_people(["hug"]) is None


def test_gender_counts_and_add_count():
    from chargen.tags import add_count, gender_counts
    assert gender_counts(["2girls", "1boy", "multiple girls", "smile"]) == {"girl": 2, "boy": 1}
    assert gender_counts(["multiple boys", "1girl"]) is None and gender_counts(["smile"]) is None
    assert add_count(["1girl", "solo"], "1boy") == ["1girl", "1boy"]
    assert add_count(["1girl", "solo", "muscular"], "1girl") == ["2girls", "muscular"]
    assert add_count(["1boy", "solo", "dark skin"], "1girl") == ["1boy", "1girl", "dark skin"]
    assert add_count(["2girls"], "") == ["2girls"]  # a viewer of any gender: nothing to add
