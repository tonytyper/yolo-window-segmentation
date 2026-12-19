import json
import random

import numpy as np
import pytest
import yaml
from shapely.geometry import box

from facade_windows.annotations import load_pair, to_polygons, write_image
from facade_windows.cli import main
from facade_windows.prepare import clip_windows, crop_starts, split_photos


@pytest.mark.parametrize("length", [500, 1600, 1601, 2880, 4056])
def test_crops_cover_every_pixel(length):
    covered = np.zeros(length, bool)
    for start in crop_starts(length, 1600, 1280):
        assert start == 0 or start + 1600 <= length
        covered[start:start + 1600] = True
    assert covered.all()


def test_clipping_scales_outlines_and_drops_slivers():
    half_inside, sliver = box(50, 10, 150, 60), box(95, 70, 195, 90)
    outlines = clip_windows([half_inside, sliver], 0, 0, 100, 100, min_visible=0.15)
    assert len(outlines) == 1
    assert outlines[0].min(axis=0).tolist() == [0.5, 0.1]
    assert outlines[0].max(axis=0).tolist() == [1.0, 0.6]


def test_self_crossing_outline_is_repaired():
    parts = to_polygons([[0, 0], [10, 10], [10, 0], [0, 10]])
    assert len(parts) == 2 and all(p.is_valid for p in parts)


def test_split_is_repeatable_and_keeps_every_photo_once():
    photos = list(range(100))
    first, second = (split_photos(photos, 0.15, 0.15, random.Random(0)) for _ in range(2))
    assert first == second
    assert sorted(photo for _, photo in first) == photos
    assert [sum(s == name for s, _ in first) for name in ("train", "val", "test")] == [70, 15, 15]


def make_photo(folder, name, width=300, height=200):
    write_image(folder / f"{name}.jpg", np.full((height, width, 3), 128, np.uint8))
    window = {"label": "window", "points": [[20, 20], [80, 20], [80, 90], [20, 90]], "shape_type": "polygon"}
    (folder / f"{name}.json").write_text(
        json.dumps({"shapes": [window], "imageWidth": width, "imageHeight": height}))


def test_prepare_never_shares_a_photo_between_splits(tmp_path):
    source, out = tmp_path / "source", tmp_path / "out"
    source.mkdir()
    for i in range(10):
        make_photo(source, f"c{i:04d}")
    make_photo(source, "d0241")
    main(["prepare", "--source", str(source), "--out", str(out), "--crop", "150"])

    photos = {s: {p.stem.split("_")[0] for p in (out / "images" / s).iterdir()} for s in ("train", "val", "test")}
    assert all(photos.values())
    assert not (photos["train"] & photos["val"] or photos["train"] & photos["test"] or photos["val"] & photos["test"])
    assert "d0241" not in set().union(*photos.values())
    assert yaml.safe_load((out / "data.yaml").read_text())["names"] == {0: "window"}


def test_prepare_will_not_delete_an_unrelated_folder(tmp_path):
    (tmp_path / "keep.txt").write_text("mine")
    with pytest.raises(SystemExit):
        main(["prepare", "--source", str(tmp_path), "--out", str(tmp_path)])
    assert (tmp_path / "keep.txt").exists()


def test_label_and_image_size_mismatch_is_reported(tmp_path):
    make_photo(tmp_path, "c0001")
    data = json.loads((tmp_path / "c0001.json").read_text())
    (tmp_path / "c0001.json").write_text(json.dumps({**data, "imageWidth": 999}))
    assert "labels say" in load_pair(tmp_path / "c0001.jpg", tmp_path / "c0001.json")[2]
