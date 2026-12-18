import pytest

from chargen.store import ProjectStore


def test_create_load_roundtrip(tmp_path):
    store = ProjectStore(tmp_path)
    p = store.create("demo", "My Char.PNG", b"fake")
    assert p.input_image == "input/source.png"
    assert (tmp_path / "demo" / "input" / "source.png").read_bytes() == b"fake"
    for sub in ("sheet", "shots", "dataset"):
        assert (tmp_path / "demo" / sub).is_dir()
    assert store.load("demo") == p
    assert store.names() == ["demo"]


def test_create_rejects_bad_and_duplicate_names(tmp_path):
    store = ProjectStore(tmp_path)
    with pytest.raises(ValueError):
        store.create("../evil", "a.png", b"x")
    store.create("demo", "a.png", b"x")
    with pytest.raises(FileExistsError):
        store.create("demo", "a.png", b"x")


def test_update_is_saved_atomically(tmp_path):
    store = ProjectStore(tmp_path)
    store.create("demo", "a.png", b"x")
    result = store.update("demo", lambda p: setattr(p.bible, "trigger", "abc") or 42)
    assert result == 42
    assert store.load("demo").bible.trigger == "abc"
    assert not (tmp_path / "demo" / "project.json.tmp").exists()


def test_path_rejects_traversal(tmp_path):
    store = ProjectStore(tmp_path)
    store.create("demo", "a.png", b"x")
    assert store.path("demo", "sheet/x.png") == (tmp_path / "demo" / "sheet" / "x.png").resolve()
    with pytest.raises(ValueError):
        store.path("demo", "../../etc/passwd")


def test_concurrent_updates_and_loads_lose_nothing(tmp_path):
    import threading

    store = ProjectStore(tmp_path)
    store.create("demo", "a.png", b"x")
    errors: list[BaseException] = []
    stop = threading.Event()

    def bump(p):
        p.options.seed += 1

    def writer():
        try:
            for _ in range(50):
                store.update("demo", bump)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    def reader():
        try:
            while not stop.is_set():
                store.load("demo")
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    writers = [threading.Thread(target=writer) for _ in range(4)]
    readers = [threading.Thread(target=reader) for _ in range(2)]
    for t in readers + writers:
        t.start()
    for t in writers:
        t.join()
    stop.set()
    for t in readers:
        t.join()
    assert errors == []
    assert store.load("demo").options.seed == 200


def test_lock_is_case_insensitive(tmp_path):
    store = ProjectStore(tmp_path)
    assert store.lock("Demo") is store.lock("demo")


def test_name_with_trailing_newline_is_rejected(tmp_path):
    store = ProjectStore(tmp_path)
    with pytest.raises(ValueError):
        store.create("demo\n", "a.png", b"x")


def test_create_whitelists_image_suffix(tmp_path):
    store = ProjectStore(tmp_path)
    assert store.create("a", "x.png?", b"x").input_image == "input/source.png"
    assert store.create("b", "x.JPEG", b"x").input_image == "input/source.jpeg"
    assert store.create("c", "x.exe", b"x").input_image == "input/source.png"


def test_create_failure_leaves_no_directory(tmp_path, monkeypatch):
    store = ProjectStore(tmp_path)

    def boom(project):
        raise RuntimeError("disk full")

    monkeypatch.setattr(store, "save", boom)
    with pytest.raises(RuntimeError):
        store.create("demo", "a.png", b"x")
    assert not (tmp_path / "demo").exists()


def test_names_skips_invalid_folder_names(tmp_path):
    store = ProjectStore(tmp_path)
    store.create("demo", "a.png", b"x")
    bad = tmp_path / "bad name"
    bad.mkdir()
    (bad / "project.json").write_text("{}", encoding="utf-8")
    assert store.names() == ["demo"]


def test_failed_update_saves_nothing(tmp_path):
    store = ProjectStore(tmp_path)
    store.create("demo", "a.png", b"x")

    def fn(p):
        p.bible.trigger = "changed"
        raise RuntimeError("nope")

    with pytest.raises(RuntimeError):
        store.update("demo", fn)
    assert store.load("demo").bible.trigger == ""


def test_path_rejects_absolute_paths(tmp_path):
    store = ProjectStore(tmp_path)
    store.create("demo", "a.png", b"x")
    with pytest.raises(ValueError):
        store.path("demo", "C:/Windows/win.ini")


def test_create_concept(store):
    from tests.conftest import png_bytes
    p = store.create_concept("uni", "action", [("a.png", png_bytes()), ("b.webp", png_bytes()), ("c.txt", png_bytes())])
    assert p.kind == "concept" and p.bible.concept_type == "action"
    assert p.input_images == ["input/ref1.png", "input/ref2.webp", "input/ref3.png"]
    assert [pl.key for pl in p.panels] == ["front", "three_quarter", "side"]
    assert p.options.style_mode == "varied" and p.options.alt_style_share == 0.4 and not p.options.include_sheet
    assert store.load("uni").input_images == p.input_images
    assert (store.dir("uni") / "input" / "ref2.webp").exists()


def test_create_concept_validates_before_writing(store):
    import pytest
    from tests.conftest import png_bytes
    for kind, files in (("outfit", []), ("outfit", [("a.png", png_bytes())] * 6), ("pose", [("a.png", png_bytes())])):
        with pytest.raises(ValueError):
            store.create_concept("x", kind, files)
    assert not store.dir("x").exists()


def test_create_still_writes_the_character_source(store):
    from tests.conftest import png_bytes
    p = store.create("chr", "art.JPG", png_bytes())
    assert p.input_image == "input/source.jpg" and p.input_images == [] and p.kind == "character"


def test_concepts_default_to_regularization_images(store):
    from tests.conftest import png_bytes
    assert store.create_concept("c", "outfit", [("a.png", png_bytes())]).options.reg_images
    assert not store.create("r", "a.png", png_bytes()).options.reg_images


def test_create_concept_records_reference_sizes(store):
    from tests.conftest import png_bytes
    p = store.create_concept("sz", "action", [("a.png", png_bytes((300, 400))), ("b.png", png_bytes((400, 300)))])
    assert p.input_sizes == [(300, 400), (400, 300)]
    assert store.load("sz").input_sizes == [(300, 400), (400, 300)]


def test_an_unreadable_reference_records_no_size(store):
    from tests.conftest import png_bytes
    p = store.create_concept("bad", "action", [("a.png", png_bytes((300, 400))), ("b.png", b"not an image")])
    assert p.input_sizes == [(300, 400), None]  # its POV canvas falls back to the people count


def test_reference_sizes_follow_exif_rotation(store):
    import io
    from PIL import Image
    im = Image.new("RGB", (400, 300))
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation: rotate 90 CW, as phones write portrait photos
    buf = io.BytesIO()
    im.save(buf, "JPEG", exif=exif)
    p = store.create_concept("rot", "action", [("a.jpg", buf.getvalue())])
    assert p.input_sizes == [(300, 400)]  # as ComfyUI and the browser show it


def test_delete_removes_the_project(tmp_path):
    store = ProjectStore(tmp_path)
    store.create("demo", "a.png", b"x")
    (tmp_path / "demo" / "shots" / "s1.png").write_bytes(b"y")
    store.delete("Demo".lower())
    assert not (tmp_path / "demo").exists() and store.names() == []
    assert not [d for d in tmp_path.iterdir()]  # no tombstone left behind
    store.create("demo", "a.png", b"x")  # the name is free again
    with pytest.raises(FileNotFoundError):
        store.delete("nope")
    with pytest.raises(ValueError):
        store.delete("..")


def test_delete_keeps_the_project_when_the_folder_cannot_be_moved(tmp_path, monkeypatch):
    import os
    store = ProjectStore(tmp_path)
    store.create("demo", "a.png", b"x")

    def locked(src, dst):
        raise PermissionError("file in use")
    monkeypatch.setattr(os, "replace", locked)
    monkeypatch.setattr("chargen.store._RETRIES", 2)
    with pytest.raises(PermissionError):
        store.delete("demo")
    assert store.names() == ["demo"]


def test_leftover_tombstones_are_removed_on_start(tmp_path):
    (tmp_path / ".deleted-demo-1" / "shots").mkdir(parents=True)
    ProjectStore(tmp_path)
    assert not (tmp_path / ".deleted-demo-1").exists()


def test_create_import_makes_approved_imported_items(store):
    from tests.conftest import png_bytes
    p, skipped = store.create_import("ds", "character", [("a.png", png_bytes((600, 900))),
                                                         ("b.jpg", png_bytes((700, 900), color=(1, 2, 3)))])
    assert skipped == [] and p.source == "import" and p.panels == [] and p.kind == "character"
    assert [s.id for s in p.shots] == ["i001", "i002"]
    s = p.shots[0]
    assert s.imported and s.approved == "import" and s.approved_path() == "import/i001.png"
    assert s.framing == s.angle == "unknown"
    assert store.path("ds", "import/i002.png").is_file()
    assert store.load("ds") == p


def test_create_import_skips_unreadable_and_duplicate_files(store):
    from tests.conftest import png_bytes
    p, skipped = store.create_import("ds", "outfit", [("a.png", png_bytes()), ("same.png", png_bytes()),
                                                      ("x.txt", b"not an image")])
    assert len(p.shots) == 1 and p.kind == "concept" and p.bible.concept_type == "outfit"
    assert p.options.reg_images and not p.options.include_sheet  # concept defaults, as create_concept
    assert skipped == ["same.png: already in the dataset", "x.txt: not a readable image"]


def test_create_import_with_nothing_usable_leaves_nothing_behind(store):
    import pytest
    with pytest.raises(ValueError, match="none of the files"):
        store.create_import("ds", "character", [("x.txt", b"nope")])
    assert not store.dir("ds").exists()


def test_add_imports_numbers_on_and_skips_copies(store):
    from tests.conftest import png_bytes
    store.create_import("ds", "character", [("a.png", png_bytes())])
    new, skipped = store.add_imports("ds", [("a2.png", png_bytes()), ("c.png", png_bytes(color=(9, 9, 9)))])
    assert new == ["i002"] and skipped == ["a2.png: already in the dataset"]
    assert [s.id for s in store.load("ds").shots] == ["i001", "i002"]


def test_add_imports_refuses_illustration_projects(store, project):
    import pytest
    from tests.conftest import png_bytes
    with pytest.raises(ValueError, match="imported datasets"):
        store.add_imports(project, [("a.png", png_bytes())])


def test_import_applies_exif_rotation(store):
    import io
    from PIL import Image
    im = Image.new("RGB", (40, 20), "red")
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90
    buf = io.BytesIO()
    im.save(buf, "JPEG", exif=exif)
    p, _ = store.create_import("ds", "character", [("r.jpg", buf.getvalue())])
    with Image.open(store.path("ds", p.shots[0].approved_path())) as out:
        assert out.size == (20, 40)


def test_import_ids_are_never_reused(store):
    from tests.conftest import png_bytes
    store.create_import("ds", "character", [("a.png", png_bytes()), ("b.png", png_bytes(color=(1, 1, 1)))])
    store.update("ds", lambda p: p.shots.remove(p.shot("i002")))  # the Dataset page's remove
    store.path("ds", "import/i002.png").unlink()
    new, _ = store.add_imports("ds", [("c.png", png_bytes(color=(2, 2, 2)))])
    assert new == ["i003"]


def test_import_records_digests_skipped_files_and_shrinks_big_images(store):
    from PIL import Image
    from tests.conftest import png_bytes
    p, _ = store.create_import("ds", "character", [("big.png", png_bytes((3000, 1500))), ("x.txt", b"no")],
                               rating="nsfw")
    assert p.rating == "nsfw" and p.shots[0].digest and p.import_skipped == ["x.txt: not a readable image"]
    with Image.open(store.path("ds", "import/i001.png")) as im:
        assert im.size == (2048, 1024)
    store.add_imports("ds", [("y.txt", b"no")])
    assert store.load("ds").import_skipped == ["y.txt: not a readable image"]  # the last upload's


def test_import_reads_file_objects_and_leaves_no_temp_files(store):
    import io
    from tests.conftest import png_bytes
    store.create_import("ds", "character", [("a.png", io.BytesIO(png_bytes()))])
    store.add_imports("ds", [("a.png", io.BytesIO(png_bytes()))])  # a copy: its temp file goes too
    assert sorted(f.name for f in store.path("ds", "import").iterdir()) == ["i001.png"]
