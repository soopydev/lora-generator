"""The character designer's chat: what the AI is asked, what its answer may change, and the job around it."""
import json
from types import SimpleNamespace

import pytest

from chargen import design_chat
from chargen.basalt import MAX_CONTEXT, THINKING_ROOM, BasaltError
from chargen.design_chat import TooLarge, chat_question, clashes, read_answer, read_search
from chargen.designs import Change, Design, DesignLora, Message, Trait
from chargen.errors import AdultsOnlyError, PipelineError
from chargen.llm_prompts import CHAT, CHAT_OPS, chat_schema
from chargen.lora_catalog import Correction, Entry, entry_id, strength_range
from tests.conftest import manage
from tests.test_designer import HAT, HOOD, add, designer, draw, mira, put, root  # noqa: F401  (fixtures)


def entry(file, family="anima", type="outfit", **kw):
    base = dict(id=entry_id(file), file=file, family=family, title=file.title(), type=type, summary=f"Adds a {file}.", trigger=file,
                more_tags=(), strength=0.7, adult=False, counts={})
    return Entry(**(base | kw))


def design(**kw):
    return Design(name="mira", traits=[Trait(group="hair", tag="red hair"), Trait(group="face", tag="smile", by="chat")],
                  loras=[DesignLora(file="own", title="Own", family="anima"),
                         DesignLora(file="its", title="Its", family="anima", by="chat")], **kw)


def said(*changes, reply="Done."):
    blank = dict(op="", group="", tag="", old_tag="", lora="", strength=0, text="", why="")
    return json.dumps({"reply": reply, "changes": [blank | c for c in changes]})


# ---------- the answer ----------
def test_changes_are_made_one_after_the_other():
    a = read_answer(said(dict(op="add_trait", group="outfit", tag="Wizard_Hat", why="a witch"), dict(op="replace_trait", old_tag="smile", tag="grin"),
                         dict(op="remove_trait", tag="grin"), dict(op="add_lora", lora="L3", strength=0.9, why="the hat"),
                         dict(op="set_strength", lora="l1", strength=-2), dict(op="remove_lora", lora="L2"),
                         dict(op="set_scene", text="sitting,  park"), dict(op="set_subject", text="1boy"), dict(op="suggest_render")),
                    design(), [entry("hat")])
    assert a.rejected == [] and a.suggestions == [] and a.render and a.reply == "Done."
    assert [c.text() for c in a.changes] == [
        "added wizard hat", "smile → grin", "removed grin", "added LoRA Hat", "LoRA Own: strength 0.8 → -2.0", "removed LoRA Its",
        "scene: sitting, park", "subject: 1boy"]
    assert a.changes[0].after == {"group": "outfit", "tag": "wizard hat", "by": "chat"} and a.changes[0].why == "a witch"
    assert a.changes[1].after["group"] == "face"  # as the one it replaces
    assert (a.changes[3].after["strength"], a.changes[3].after["by"]) == (0.9, "chat")


def test_what_the_user_set_needs_the_users_click():
    a = read_answer(said(dict(op="replace_trait", old_tag="red hair", group="hair", tag="blue hair"), dict(op="remove_lora", lora="L1", why="clashes"),
                         dict(op="remove_trait", tag="red hair")), design(), [])
    assert a.changes == [] and [c.text() for c in a.suggestions] == ["red hair → blue hair", "removed LoRA Own"]
    assert a.rejected == ["removed red hair: there is a suggestion about it already"]
    assert a.suggestions[0].after["by"] == "user"  # it stays the user's


@pytest.mark.parametrize("change, reason", [
    (dict(op="add_lora", lora="L9"), "no LoRA L9"), (dict(op="add_lora", lora=""), "without a number"),
    (dict(op="add_lora", lora="hat.safetensors"), "no LoRA hat.safetensors"), (dict(op="add_lora", lora="L0"), "no LoRA L0"),
    (dict(op="add_lora", lora="L²"), "no LoRA"), (dict(op="add_lora", lora="L1"), "already in the design"),
    (dict(op="add_lora", lora="L3", strength=50), "out of range"), (dict(op="set_strength", lora="L1"), "no strength"),
    (dict(op="set_strength", lora="L3", strength=1), "not in the design"), (dict(op="remove_lora", lora="L3"), "not in the design"),
    (dict(op="add_trait", group="face", tag="2girls"), "2girls is no trait"), (dict(op="add_trait", group="face", tag="solo"), "no trait"),
    (dict(op="add_trait", group="", tag="hat"), "no group"), (dict(op="add_trait", group="hats", tag="hat"), "no group hats"),
    (dict(op="add_trait", group="face", tag=" , "), "without a tag"), (dict(op="add_trait", group="face", tag="x" * 200), "100 characters"),
    (dict(op="add_trait", group="hair", tag="red hair"), "already in the design"),
    (dict(op="remove_trait", tag="hat"), "not in the design"), (dict(op="replace_trait", old_tag="hat", tag="cap", group="outfit"), "hat is not"),
    (dict(op="set_subject", text="2girls"), "no subject 2girls"), (dict(op="paint"), "unknown change paint"), (dict(op=""), "without a name")])
def test_what_cannot_be_done_is_left_out_with_the_reason(change, reason):
    a = read_answer(said(change, dict(op="add_trait", group="face", tag="freckles")), design(), [entry("hat")])
    assert [c.text() for c in a.changes] == ["added freckles"] and a.suggestions == []
    assert len(a.rejected) == 1 and reason in a.rejected[0]


def test_several_tags_in_one_change():
    a = read_answer(said(dict(op="add_trait", group="outfit", tag="witch hat, black cape, red hair")), design(), [])
    assert [c.text() for c in a.changes] == ["added witch hat", "added black cape"] and a.rejected == []


def test_a_lora_is_added_once_with_its_usual_strength():
    a = read_answer(said(dict(op="add_lora", lora="L3"), dict(op="add_lora", lora="L3")), design(), [entry("hat", strength=0.65)])
    assert [c.after["strength"] for c in a.changes] == [0.65] and "already" in a.rejected[0]


def test_a_scene_that_stays_is_no_change():
    d = design()
    assert read_answer(said(dict(op="set_scene", text=d.scene)), d, []).changes == []


def test_reading_an_answer_changes_nothing():
    d = design()
    before = d.model_dump()
    read_answer(said(dict(op="remove_lora", lora="L2"), dict(op="set_scene", text="park")), d, [])
    assert d.model_dump() == before


@pytest.mark.parametrize("text", ["", "sure!", "{", '{"reply": "x"}', '{"reply": "", "changes": []}', '{"reply": 3, "changes": []}',
                                  '{"reply": "x", "changes": "none"}'])
def test_unreadable_answers(text):
    assert read_answer(text, design(), []) is None


def test_odd_entries_do_no_harm():
    a = read_answer('{"reply": "x", "changes": [3, null, {"op": 5}, {"op": "set_strength", "lora": "L1", "strength": "2"}]}', design(), [])
    assert a.changes == [] and len(a.rejected) == 2
    many = said(*(dict(op="add_trait", group="face", tag=f"mole {i}") for i in range(30)))
    assert len(read_answer(many, design(), []).changes) == design_chat.MAX_CHANGES


def test_the_search():
    assert read_search('{"search": ["witch hat", "", 3, "cape"], "types": ["outfit", "hats"]}', "x") == (["witch hat", "cape"], ["outfit"])
    assert read_search('{"search": [], "types": []}', "thanks") == ([], [])
    assert read_search("no idea", "a witch hat") == (["a witch hat"], [])


def test_the_schema_knows_every_operation():
    ops = chat_schema(["face"])["properties"]["changes"]["items"]["properties"]["op"]["enum"]
    assert tuple(ops) == CHAT_OPS and all(f"\n- {op}: " in CHAT for op in CHAT_OPS)  # the AI never sees the schema


def test_the_example_is_a_whole_answer():
    example = CHAT.split("Knitted Scarf:\n")[1].split("\nAnswer with")[0]
    schema = chat_schema(["hair", "accessories"])
    assert list(json.loads(example)) == list(schema["properties"]) == ["changes", "reply"]
    assert all(list(c) == list(schema["properties"]["changes"]["items"]["properties"]) for c in json.loads(example)["changes"])
    d = Design(name="x", traits=[Trait(group="hair", tag="long hair", by="chat")], loras=design().loras)
    a = read_answer(example, d, [entry("cap"), entry("knitted scarf")])
    assert [c.text() for c in a.changes] == ["long hair → short hair", "added LoRA Knitted Scarf", "added scarf"] and not a.rejected


# ---------- the question ----------
def test_what_the_ai_reads():
    known = {"own": entry("own", type="body", manager=SimpleNamespace(description="Usable weight: from -3 to 3+", favorite=False, tags=())),
             "its": entry("its")}
    m = Message(text="Give her a hat")
    text, hits = chat_question(design(rating="nsfw", description="A witch.", messages=[m]), known, m, [entry("hat", "illustrious")])
    for line in ("Subject: 1girl. Rating: nsfw (adults only).", "Description: A witch.", "- hair: red hair*", "- face: smile",
                 "L1 [Anima, body, strength 0.8, added by the user, takes strengths from -3 to 3] Own: Adds a own.",
                 "L2 [Anima, outfit, strength 0.8] Its: Adds a its.", "L3 [Illustrious, outfit] Hat: Adds a hat.", "THE USER NOW SAYS\nGive her a hat"):
        assert line in text
    assert len(hits) == 1 and "THE CHAT SO FAR" not in text and "picture" not in text


def test_the_chat_so_far():
    d = design()
    undone = Change(kind="trait", after={"group": "face", "tag": "grin", "by": "chat"}, undone=True)
    d.messages = [Message(text="first", status="done", reply="ok", changes=[undone], suggestions=[undone.model_copy(update={"undone": False})]),
                  Message(text="broken", status="failed"), Message(text="now", image="i1")]
    text, _ = chat_question(d, {}, d.messages[2], [], note="The library has no LoRA for: x.")
    assert "User: first\nYou: ok\n(changed: added grin (the user undid this))\n(suggested, not agreed to: added grin)\nUser: broken" in text
    assert text.count("now") == 1 and "The picture is a render" in text and "The library has no LoRA for: x." in text


def test_what_the_user_set_is_said_again_at_the_end():
    m = Message(text="now")
    text = chat_question(design(messages=[m]), {}, m, [])[0]
    assert "Set by the user: red hair, the LoRA Own. When you" in text.split("THE USER NOW SAYS")[1] and "smile" not in text.split("NOW SAYS")[1]
    assert "Set by the user" not in chat_question(Design(name="x", messages=[m]), {}, m, [])[0]


def test_the_question_always_fits():
    d = design(description="long " * 200)
    d.messages = [*(Message(text=f"message {i} " + "word " * 300, status="done", reply="answer " * 100) for i in range(60)), Message(text="now")]
    hits = [entry(f"dress {i}", summary="A long summary " * 20) for i in range(16)]
    text, shown = chat_question(d, {}, d.messages[-1], hits)
    tokens = (len(text) + len(CHAT)) / design_chat.CHARS_PER_TOKEN
    assert tokens + design_chat.ANSWER_TOKENS + THINKING_ROOM <= MAX_CONTEXT
    assert len(shown) == 16 and "message 59 " in text and "message 0 " not in text  # the newest ones
    d.description = "界" * 5600
    with pytest.raises(TooLarge, match="too large"):  # a Chinese character is a token of its own
        chat_question(d, {}, d.messages[-1], hits)


def test_only_loras_that_were_shown_can_be_named():
    d = design(description="word " * 1900)
    d.messages = [Message(text="now")]
    hits = [entry(f"dress {i}", summary="A long summary " * 20) for i in range(16)]
    text, shown = chat_question(d, {}, d.messages[0], hits)
    assert 0 < len(shown) < 16 and f"L{len(shown) + 2} [" in text and f"L{len(shown) + 3} [" not in text


def test_loras_that_do_not_go_together():
    known = {f: entry(f, type=t) for f, t in (("a", "character"), ("b", "character"), ("c", "style"), ("d", "outfit"), ("e", "outfit"))}
    d = Design(name="x", loras=[DesignLora(file=f, title=f, family="anima") for f in "abcde"])
    assert [c.split(" (")[0] for c in clashes(d, known)] == ["Anima: 2 character LoRAs at once", "Anima: 2 outfit LoRAs at once"]
    d.loras[0].on, d.loras[3].family = False, "illustrious"
    assert clashes(d, known) == []


@pytest.mark.parametrize("text, range_", [
    ("Usable weight: from -3 to 3+, depending", (-3, 3)), ("Usable weight 0-6", (0, 6)), ("use a strength of 0.6~0.8", (0.6, 0.8)),
    ("prompts use lora at -3 to 3 Adetailer", (-3, 3)), ("Recommended weights are 0.7 – 1", (0.7, 1)), ("weight 20-30 kg", None),
    ("strength 0.8", None), ("weight 0.8 and 2 steps", None), ("strength between 0.5 and 1.2", (0.5, 1.2)), ("weight 1 to 0.5", None), ("", None), ("steps 20-30", None)])
def test_strengths_a_description_names(text, range_):
    assert strength_range(text) == range_


# ---------- the job ----------
@pytest.fixture
def ai(fake_comfy):
    """The AI's answers: ai.search and ai.chat (a text, or a function of the question)."""
    out = SimpleNamespace(search='{"search": ["hood", "hats"], "types": ["outfit"]}', chat=said(), llm=fake_comfy.llm)

    def answer(q):
        a = out.search if "What should the library be searched for" in q.prompt else out.chat
        return a(q) if callable(a) else a
    fake_comfy.llm.analysis = answer
    return out


def talk(designer, text="a red hood please", **kw):  # noqa: F811
    mid = designer.queue_message("mira", text, **kw)
    designer.answer("design:mira", mid)
    return mira(designer).message(mid)


def test_a_whole_turn(designer, ai, fake_comfy):  # noqa: F811
    fake_comfy.vram = 1
    ai.chat = said(dict(op="add_lora", lora="L1", why="a hood"), dict(op="add_trait", group="outfit", tag="red hood"),
                   dict(op="replace_trait", old_tag="red hair", tag="black hair"), dict(op="remove_trait", tag="hat"), reply="Here it is.")
    m = talk(designer)
    d = mira(designer)
    assert (m.status, m.reply, m.error) == ("done", "Here it is.", None)
    assert [c.text() for c in m.changes] == ["added LoRA Red hood", "added red hood"]
    assert [c.text() for c in m.suggestions] == ["red hair → black hair"] and m.rejected == ["hat is not in the design"]
    assert d.loras[0].file == HOOD and d.trait("red hood").by == "chat" and d.trait("red hair")
    assert d.versions[-1].what == "chat: a red hood please" and d.version == 2  # one version
    one, two, _ = ai.llm.asked  # once more: there is no hat to remove
    assert "L1 [" not in one.prompt and not one.think and two.think and two.image is None
    assert "L1 [Illustrious, unsorted] Red hood" in two.prompt and "L2 [Anima, unsorted] Hats" in two.prompt  # both families


def test_a_question_searches_for_nothing(designer, ai):  # noqa: F811
    ai.search, ai.chat = '{"search": [], "types": []}', said(reply="It is red.")
    m = talk(designer, "what colour is her hair?")
    assert m.reply == "It is red." and m.changes == [] and mira(designer).version == 1 and "LORAS OF" not in ai.llm.asked[1].prompt


def test_the_library_has_nothing(designer, ai):  # noqa: F811
    ai.search = '{"search": ["spaceship"], "types": []}'
    talk(designer)
    assert "The library has no LoRA for: spaceship." in ai.llm.asked[1].prompt


def test_what_must_not_be_offered_is_not_shown(designer, ai, pipeline):  # noqa: F811
    pipeline.catalog.correct(entry_id(HOOD), Correction(hidden=True))
    add(designer, HAT)
    talk(designer)
    assert "LORAS OF" not in ai.llm.asked[1].prompt  # one is hidden, the other in the design


def test_an_unreadable_answer_is_asked_for_once_more(designer, ai):  # noqa: F811
    answers = iter(["hm", said(reply="Now.")])
    ai.chat = lambda q: next(answers)
    assert talk(designer).reply == "Now." and [q.think for q in ai.llm.asked] == [False, True, False]
    ai.chat = "never"
    m = talk(designer)
    assert (m.status, m.error) == ("failed", "the AI gave no usable answer")
    ai.chat = said(reply="Again.")
    assert designer.retry_message("mira", m.id) and not designer.retry_message("mira", m.id)
    designer.answer("design:mira", m.id)
    assert mira(designer).message(m.id).reply == "Again."


def test_thinking_without_an_end_is_asked_again(designer, ai):  # noqa: F811
    def chat(q):
        if q.think:
            raise BasaltError("Basalt gave no answer")
        return said(reply="Short.")
    ai.chat = chat
    assert talk(designer).reply == "Short."


def test_a_failure_changes_nothing(designer, ai, fake_comfy):  # noqa: F811
    before = mira(designer)
    fake_comfy.llm.fail = BasaltError("not installed")
    m = talk(designer)
    d = mira(designer)
    assert (m.status, m.error) == ("failed", "not installed") and (d.traits, d.version) == (before.traits, before.version)


def test_changed_by_hand_while_the_ai_was_thinking(designer, ai):  # noqa: F811
    designer.store.update("mira", put(traits=[Trait(group="face", tag="smile", by="chat"), Trait(group="hair", tag="bun", by="chat")]))

    def chat(q):
        designer.store.update("mira", put(traits=[Trait(group="face", tag="grin"), Trait(group="hair", tag="bun", by="chat")]))
        return said(dict(op="replace_trait", old_tag="smile", tag="frown"), dict(op="replace_trait", old_tag="bun", tag="ponytail"))
    ai.chat = chat
    m = talk(designer)
    assert [t.tag for t in mira(designer).traits] == ["grin", "ponytail"] and m.rejected == ["smile was removed since"]


def test_one_message_at_a_time(designer, ai):  # noqa: F811
    designer.queue_message("mira", "x")
    with pytest.raises(PipelineError, match="no answer yet"):
        designer.queue_message("mira", "y")
    for text, why in (("  ", "write a message"), ("x" * 2001, "2000")):
        with pytest.raises(PipelineError, match=why):
            designer.queue_message("mira", text)


def test_cancel_and_restart(designer, ai, pipeline, fake_comfy):  # noqa: F811
    mid = designer.queue_message("mira", "x")
    pipeline.cancelled(SimpleNamespace(fn=designer.answer, args=("design:mira", mid), label="x"))
    assert mira(designer).message(mid).error == "cancelled"
    designer.answer("design:mira", mid)  # not queued any more
    assert ai.llm.asked == []

    def stopped(q):
        fake_comfy.llm.stopped = True
        return fake_comfy.llm.ask("again JSON")
    ai.chat = stopped
    m = talk(designer)
    assert (m.status, m.error) == ("failed", "cancelled")
    fake_comfy.llm.stopped = False
    designer.retry_message("mira", mid), designer.reconcile()
    assert mira(designer).message(mid).error == "interrupted - ask again"


def test_deleted_meanwhile(designer, ai):  # noqa: F811
    mid = designer.queue_message("mira", "x")
    ai.chat = lambda q: designer.store.delete("mira") or said()
    designer.answer("design:mira", mid)
    designer.answer("design:mira", mid)
    assert designer.store.names() == []


def test_comfyui_is_down(designer, ai, pipeline, fake_comfy, monkeypatch):  # noqa: F811
    from chargen.comfy import ComfyOffline
    from chargen.lora_catalog import Catalog

    def down(*a):
        raise ComfyOffline("ComfyUI unreachable")
    for f in ("node_info", "folder_paths", "holds_models"):
        monkeypatch.setattr(fake_comfy, f, down)
    pipeline.catalog = Catalog(pipeline)
    ai.chat = said(dict(op="add_trait", group="face", tag="smile"))
    m = talk(designer)
    assert m.status == "done" and len(ai.llm.asked) == 1 and "library cannot be read now" in ai.llm.asked[0].prompt


def test_a_picture_goes_with_the_second_question(designer, ai):  # noqa: F811
    (i,) = draw(designer)
    m = talk(designer, "longer hair than here", image=i.id)
    assert m.status == "done" and [q.image and q.image.name for q in ai.llm.asked] == [None, i.path]
    with pytest.raises(PipelineError, match="not there"):
        designer.queue_message("mira", "x", image="../x")


# ---------- undo and agreeing ----------
def test_undo_one_change_or_all(designer, ai):  # noqa: F811
    ai.chat = said(dict(op="add_trait", group="face", tag="smile"), dict(op="add_trait", group="face", tag="mole"), dict(op="set_scene", text="park"))
    m = talk(designer)
    designer.undo_message("mira", m.id, m.changes[0].id)
    d = mira(designer)
    assert not d.trait("smile") and d.trait("mole") and [c.undone for c in d.message(m.id).changes] == [True, False, False]
    assert d.versions[-1].what == "undone: added smile"
    designer.undo_message("mira", m.id)
    assert [t.tag for t in mira(designer).traits] == ["red hair", "green eyes"] and mira(designer).scene != "park"
    with pytest.raises(PipelineError, match="nothing to undo"):
        designer.undo_message("mira", m.id)
    designer.agree("mira", m.id, m.changes[1].id)  # after all
    d = mira(designer)
    assert d.trait("mole") and [c.undone for c in d.message(m.id).changes] == [True, False, True]


def test_undo_does_not_overwrite_something_newer(designer, ai):  # noqa: F811
    ai.chat = said(dict(op="add_trait", group="face", tag="smile"), dict(op="add_trait", group="face", tag="mole"))
    m = talk(designer)
    designer.store.update("mira", lambda d: setattr(d.trait("smile"), "by", "user"))
    with pytest.raises(PipelineError, match="not undone: smile was changed since"):
        designer.undo_message("mira", m.id)
    assert mira(designer).trait("smile") and not mira(designer).trait("mole")  # the other one was


def test_agreeing_to_a_suggestion(designer, ai):  # noqa: F811
    ai.chat = said(dict(op="replace_trait", old_tag="red hair", tag="blue hair"), dict(op="remove_trait", tag="green eyes"))
    m = talk(designer)
    first, second = m.suggestions
    designer.store.update("mira", lambda d: setattr(d, "traits", d.traits[:1]))
    designer.agree("mira", m.id, first.id)
    d = mira(designer)
    assert d.trait("blue hair").by == "user" and [c.id for c in d.message(m.id).changes] == [first.id]
    with pytest.raises(PipelineError, match="removed since"):  # the green eyes
        designer.agree("mira", m.id, second.id)
    with pytest.raises(PipelineError, match="not there"):
        designer.agree("mira", m.id, first.id)
    designer.undo_message("mira", m.id, first.id)
    assert mira(designer).trait("red hair").by == "user"


# ---------- adults only ----------
def test_what_the_ai_adds_is_guarded(designer, ai, root, pipeline):  # noqa: F811
    designer.store.update("mira", put(rating="explicit"))
    ai.chat = said(dict(op="add_trait", group="body", tag="loli"), dict(op="add_trait", group="face", tag="smile"),
                   dict(op="replace_trait", old_tag="red hair", tag="child"), dict(op="set_scene", text="a schoolgirl in a park"))
    m = talk(designer)
    assert [c.text() for c in m.changes] == ["added smile"] and m.suggestions == []
    assert len(m.rejected) == 3 and all("adults only" in r for r in m.rejected)
    designer.guard(mira(designer))


def test_an_adult_lora_is_not_added_next_to_a_child(designer, ai, root, pipeline):  # noqa: F811
    manage(root, HOOD, model_name="Red hood", civitai={"model": {"nsfw": True}})
    designer.store.update("mira", put(traits=[Trait(group="body", tag="child")]))
    ai.chat = said(dict(op="add_lora", lora="L1"))
    m = talk(designer)
    assert m.changes == [] and "adults only, trait (body): child" in m.rejected[0]


def test_a_block_from_before_does_not_stop_the_chat(designer, ai):  # noqa: F811
    designer.store.update("mira", put(rating="nsfw", traits=[Trait(group="body", tag="child", by="chat")]))
    ai.chat = said(dict(op="replace_trait", old_tag="child", tag="adult"))
    assert [c.text() for c in talk(designer, "make her an adult woman").changes] == ["child → adult"]


def test_messages_in_an_adults_only_design(designer, ai, fake_comfy):  # noqa: F811
    waiting = designer.queue_message("mira", "a schoolgirl")  # a safe design
    designer.store.update("mira", put(rating="nsfw"))
    designer.answer("design:mira", waiting)
    m = mira(designer).message(waiting)
    assert m.status == "failed" and "names: schoolgirl" in m.error and ai.llm.asked == []
    for again in (lambda: designer.queue_message("mira", "a little girl"), lambda: designer.retry_message("mira", waiting)):
        with pytest.raises(AdultsOnlyError):
            again()
    fake_comfy.tags = "1girl, child"
    (i,) = draw(designer)
    with pytest.raises(AdultsOnlyError, match="cannot be shown to the AI"):
        designer.queue_message("mira", "like this", image=i.id)


# ---------- findings of the review of batch C ----------
def test_the_loras_are_numbered_as_the_question_showed_them():
    a = read_answer(said(dict(op="remove_lora", lora="L2"), dict(op="add_lora", lora="L4"), dict(op="set_strength", lora="L1", strength=1),
                         dict(op="add_lora", lora="L3", why="L3 goes with L1"), reply="L3 and L4 are in, L2 is out, L77 is not."),
                    design(), [entry("hat"), entry("cape")])
    assert [c.text() for c in a.changes] == ["removed LoRA Its", "added LoRA Cape", "LoRA Own: strength 0.8 → 1.0", "added LoRA Hat"]
    assert a.reply == "Hat and Cape are in, Its is out, L77 is not." and a.changes[3].why == "Hat goes with Own"


def test_a_number_stays_when_a_lora_before_it_goes():
    d = design()
    d.loras[0].by = "chat"
    a = read_answer(said(dict(op="remove_lora", lora="L1"), dict(op="set_strength", lora="L2", strength=1)), d, [])
    assert [c.text() for c in a.changes] == ["removed LoRA Own", "LoRA Its: strength 0.8 → 1.0"] and a.rejected == []


def test_changes_that_come_close_to_the_users_click():
    d = design()
    a = read_answer(said(dict(op="replace_trait", old_tag="red hair", tag="long hair, blue hair"), dict(op="set_strength", lora="L1", strength=0.01),
                         dict(op="remove_lora", lora="L1"), dict(op="set_strength", lora="L2", strength=0.01)), d, [])
    assert [c.text() for c in a.suggestions] == ["red hair → long hair", "added blue hair", "LoRA Own: strength 0.8 → 0.01"]
    assert [c.text() for c in a.changes] == ["LoRA Its: strength 0.8 → 0.01"] and len(a.rejected) == 1
    a = read_answer(said(dict(op="remove_lora", lora="L1"), dict(op="set_strength", lora="L1", strength=1)), d, [])
    assert [c.text() for c in a.suggestions] == ["removed LoRA Own"] and a.changes == [] and "suggestion about it" in a.rejected[0]


def test_an_adult_lora_needs_the_users_click_in_a_safe_design():
    hits = [entry("lace", adult=True, grown=True)]
    a = read_answer(said(dict(op="add_lora", lora="L3", why="pretty")), design(), hits)
    assert a.changes == [] and a.suggestions[0].why == "pretty. It is an adult LoRA: with it the design is adults only"
    assert len(read_answer(said(dict(op="add_lora", lora="L3")), design(), hits, adult=True).changes) == 1
    m = Message(text="x")
    assert "L3 [Anima, outfit, adult] Lace" in chat_question(design(messages=[m]), {}, m, hits)[0]


def test_several_tags_to_remove_and_odd_values():
    d = design()
    d.traits.append(Trait(group="face", tag="mole", by="chat"))
    a = read_answer(said(dict(op="remove_trait", tag="smile, hat, mole"), dict(op="set_scene"), dict(op="set_strength", lora="L2", strength=10 ** 400)), d, [])
    assert [c.text() for c in a.changes] == ["removed smile", "removed mole"]
    assert a.rejected == ["hat is not in the design", "a scene without a text", "strength inf of L2 is out of range"]


def test_a_question_only_gets_suggestions(designer, ai):  # noqa: F811
    ai.chat = said(dict(op="add_trait", group="face", tag="smile"), dict(op="set_scene", text="park"))
    m = talk(designer, "does it fit?", only_suggest=True)
    assert m.changes == [] and len(m.suggestions) == 2 and design_chat.ONLY_SUGGEST in ai.llm.asked[1].prompt
    assert design_chat.ONLY_SUGGEST not in ai.llm.asked[0].prompt and mira(designer).version == 1


def test_what_was_refused_is_in_the_history(designer, ai):  # noqa: F811
    ai.chat = said(dict(op="remove_trait", tag="crown"), reply="The crown is gone.")
    talk(designer), talk(designer, "and now?")
    assert "You: The crown is gone.\n(not possible, so not done: crown is not in the design)" in ai.llm.asked[-1].prompt


def test_clashes_and_many_loras_are_in_the_question():
    d = design(messages=[Message(text="x")])
    d.loras = [DesignLora(file=f, title=f, family="anima") for f in "abcde"]
    text, _ = chat_question(d, {f: entry(f, type="style") for f in "abcde"}, d.messages[0], [])
    assert "The program noticed:\n- Anima: 5 style LoRAs at once" in text and "Anima has 5 LoRAs: 5 or more" in text
    d.loras = d.loras[:4]
    assert "or more" not in chat_question(d, {}, d.messages[0], [])[0]


def test_room_for_the_picture():
    d = design(messages=[Message(text="x", image="i")])
    d.description = "word " * 1300
    hits = [entry(f"dress {i}", summary="A long summary " * 20) for i in range(16)]
    with_picture = len(chat_question(d, {}, d.messages[0], hits)[1])
    d.messages[0].image = None
    assert with_picture < len(chat_question(d, {}, d.messages[0], hits)[1])


def test_undo_leaves_what_a_later_message_did(designer, ai):  # noqa: F811
    ai.chat = said(dict(op="add_trait", group="face", tag="smile"))
    first = talk(designer)
    designer.store.update("mira", lambda d: setattr(d, "traits", d.traits[:2]))
    second = talk(designer, "a smile after all")
    with pytest.raises(PipelineError, match="added smile: a later message did the same"):
        designer.undo_message("mira", first.id)
    designer.undo_message("mira", second.id)
    assert not mira(designer).trait("smile")


def test_undo_one_message_after_the_other(designer, ai):  # noqa: F811
    ai.chat = said(dict(op="add_trait", group="face", tag="smile"), dict(op="replace_trait", old_tag="smile", tag="grin"))
    first = talk(designer)
    ai.chat = said(dict(op="replace_trait", old_tag="grin", tag="frown"))
    second = talk(designer)
    designer.undo_message("mira", second.id), designer.undo_message("mira", first.id)  # both of the first, the last one first
    assert [t.tag for t in mira(designer).traits] == ["red hair", "green eyes"]


def test_undoing_a_removal_puts_it_back_in_its_place(designer, ai):  # noqa: F811
    designer.store.update("mira", lambda d: setattr(d, "traits", [Trait(group="face", tag=t, by="chat") for t in ("a", "b", "c")]))
    ai.chat = said(dict(op="remove_trait", tag="a"), dict(op="remove_trait", tag="b"))
    designer.undo_message("mira", talk(designer).id)
    assert [t.tag for t in mira(designer).traits] == ["a", "b", "c"]


def test_agreeing_is_a_version(designer, ai):  # noqa: F811
    ai.chat = said(dict(op="remove_trait", tag="red hair"))
    m = talk(designer)
    designer.agree("mira", m.id, m.suggestions[0].id)
    assert (mira(designer).version, mira(designer).versions[-1].what) == (2, "agreed: removed red hair")


def test_cancelled_while_the_ai_answers(designer, ai):  # noqa: F811
    def chat(q):
        d = mira(designer)
        designer.close_message("mira", d.messages[-1].id, "cancelled")
        return said(dict(op="add_trait", group="face", tag="smile"))
    ai.chat = chat
    m = talk(designer)
    assert (m.status, m.error) == ("failed", "cancelled") and not mira(designer).trait("smile")
    designer.store.update("mira", lambda d: setattr(d.messages[-1], "status", "running"))
    waiting = m.id
    ai.chat = said()
    with pytest.raises(PipelineError, match="no answer yet"):
        designer.queue_message("mira", "another")
    designer.reconcile()  # also one that was being answered
    assert mira(designer).message(waiting).error == "interrupted - ask again"
    done = talk(designer)
    designer.close_message("mira", done.id, "late")
    assert mira(designer).message(done.id).status == "done"
    designer.queue_message("mira", "open")
    with pytest.raises(PipelineError, match="no answer yet"):
        designer.retry_message("mira", waiting)


def test_a_cancelled_question_is_not_asked_again(designer, ai, fake_comfy):  # noqa: F811
    def chat(q):
        ai.llm.stopped = True
        return ai.llm.ask("JSON")
    ai.chat = chat
    asked = []
    ask, ai.llm.ask = ai.llm.ask, lambda *a, **kw: asked.append(a) or ask(*a, **kw)
    assert talk(designer).error == "cancelled" and len(asked) == 3  # the search, the answer, and the one inside chat


def test_the_library_is_read_again_before_the_guard(designer, ai, root, fake_comfy):  # noqa: F811
    fake_comfy.tags = "1girl, child"
    add(designer)
    (i,) = draw(designer)
    manage(root, HOOD, model_name="Red hood", civitai={"model": {"nsfw": True}})  # found out since
    m = talk(designer, "like this", image=i.id)
    assert m.status == "failed" and "cannot be shown to the AI" in m.error and ai.llm.asked == []


def test_the_rating_changes_while_the_ai_is_asked(designer, ai, fake_comfy):  # noqa: F811
    fake_comfy.tags = "1girl, child"
    (i,) = draw(designer)

    def search(q):
        designer.store.update("mira", put(rating="explicit"))
        return '{"search": ["hood"], "types": []}'
    ai.search = search
    m = talk(designer, "like this", image=i.id)
    assert m.status == "failed" and "cannot be shown to the AI" in m.error and [q.image for q in ai.llm.asked] == [None]


def test_the_pinned_image_makes_a_message_adult(designer, ai):  # noqa: F811
    (i,) = draw(designer)
    designer.store.update("mira", lambda d: setattr(d.image(i.id), "rating", "nsfw"))
    designer.queue_message("mira", "a little girl")  # nothing uses the image
    designer.close_message("mira", mira(designer).messages[-1].id, "x")
    with pytest.raises(AdultsOnlyError):
        designer.queue_message("mira", "a little girl", image=i.id)
    designer.store.update("mira", put(look=i.id))
    with pytest.raises(AdultsOnlyError):
        designer.queue_message("mira", "a little girl")


def test_agree_and_undo_are_guarded(designer, ai):  # noqa: F811
    designer.store.update("mira", lambda d: d.traits.append(Trait(group="body", tag="child", by="chat")))
    ai.chat = said(dict(op="replace_trait", old_tag="red hair", tag="kid"), dict(op="add_trait", group="body", tag="loli"),
                   dict(op="replace_trait", old_tag="child", tag="adult"))
    m = talk(designer)
    designer.undo_message("mira", m.id, m.changes[0].id)
    designer.store.update("mira", put(rating="explicit"))
    for c in (m.suggestions[0], m.changes[0]):
        with pytest.raises(AdultsOnlyError, match="adults only"):
            designer.agree("mira", m.id, c.id)
    with pytest.raises(PipelineError, match="not undone: child → adult: adults only"):
        designer.undo_message("mira", m.id)
    d = mira(designer)
    assert [t.tag for t in d.traits] == ["red hair", "green eyes", "adult"] and [c.undone for c in d.messages[-1].changes] == [True, False]


def test_an_old_block_does_not_hide_a_new_one(designer, ai, root):  # noqa: F811
    manage(root, HOOD, model_name="Loli hood")
    designer.store.update("mira", put(rating="explicit", scene="a child, park"))
    ai.chat = said(dict(op="set_scene", text="child on a bed"), dict(op="add_lora", lora="L1"))
    m = talk(designer)
    assert [c.text() for c in m.changes] == ["added LoRA Hats"] and "adults only, child" in m.rejected[0]
    assert mira(designer).scene == "a child, park"
    assert "Loli hood" not in ai.llm.asked[1].prompt  # nor is such a LoRA offered
    designer.store.update("mira", put(rating="safe"))
    talk(designer)
    assert "Loli hood" in ai.llm.asked[-1].prompt


def test_a_lora_nobody_knows_counts_as_adult(designer, ai, pipeline, fake_comfy, monkeypatch):  # noqa: F811
    from chargen.comfy import ComfyOffline
    from chargen.lora_catalog import Catalog

    def down(*a):
        raise ComfyOffline("ComfyUI unreachable")
    add(designer)
    for f in ("node_info", "folder_paths", "holds_models"):
        monkeypatch.setattr(fake_comfy, f, down)
    pipeline.catalog = Catalog(pipeline)
    with pytest.raises(AdultsOnlyError, match="nothing is known about the LoRA Red hood now"):
        designer.queue_message("mira", "make her a little girl")
    ai.chat = said(dict(op="add_trait", group="body", tag="child"), dict(op="add_trait", group="face", tag="smile"))
    m = talk(designer, "another face")
    assert [c.text() for c in m.changes] == ["added smile"] and "adults only" in m.rejected[0]


def test_an_adults_only_design_forgets_what_was_said_about_a_minor(designer, ai):  # noqa: F811
    ai.chat = said(reply="She is a schoolgirl now.")
    talk(designer, "a school uniform"), talk(designer, "a little girl")
    ai.chat = said(reply="Fine.")
    talk(designer, "a red hood")
    assert "schoolgirl" in ai.llm.asked[-1].prompt and "little girl" in ai.llm.asked[-1].prompt
    designer.store.update("mira", put(rating="explicit"))
    talk(designer, "now?")
    for q in ai.llm.asked[-2:]:
        assert "schoolgirl" not in q.prompt and "little girl" not in q.prompt and "User: a red hood" in q.prompt


def test_stopping_a_job_says_nothing_about_the_library(designer, pipeline, fake_comfy, monkeypatch):  # noqa: F811
    from chargen.comfy import JobFailed
    pipeline.catalog.entries()

    def stopped(*a):
        raise JobFailed("cancelled")
    monkeypatch.setattr(fake_comfy, "folder_paths", stopped)
    assert pipeline.catalog.entries(fresh=True, wait=True) and not pipeline.catalog.problem


def test_an_answer_with_impossible_changes_is_asked_for_again(designer, ai):  # noqa: F811
    bad, good = said(dict(op="remove_trait"), reply="It is gone."), said(dict(op="add_trait", group="face", tag="smile"), reply="She smiles.")
    answers = iter([bad, good])
    ai.chat = lambda q: next(answers)
    m = talk(designer)
    assert (m.reply, m.rejected, len(ai.llm.asked)) == ("She smiles.", [], 3)
    assert "not possible: an unnamed trait is not in the design. Answer again" in ai.llm.asked[-1].prompt
    answers = iter([said(dict(op="remove_trait", tag="a"), dict(op="add_trait", group="face", tag="mole"), reply="First."), bad])
    assert talk(designer).reply == "First."  # not better
    for failure in ("hm", BasaltError("broken")):
        n = len(ai.llm.asked)

        def chat(q):
            if len(ai.llm.asked) < n + 3:
                return bad
            if isinstance(failure, Exception):
                raise failure
            return failure
        ai.chat = chat
        m = talk(designer)
        assert (m.status, m.reply) == ("done", "It is gone.") and m.rejected
