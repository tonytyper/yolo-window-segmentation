import numpy as np
from shapely.geometry import box

from facade_windows.evaluate import groups, match, read_labels


def test_each_prediction_matches_one_window():
    truth = [box(0, 0, 10, 10), box(20, 0, 30, 10)]
    duplicates = [box(0, 0, 10, 10), box(0, 0, 10, 9)]
    assert match(truth, duplicates) == {0}


def test_one_shape_over_two_windows_is_not_a_match_for_both():
    assert match([box(0, 0, 10, 10), box(10, 0, 20, 10)], [box(0, 0, 20, 10)]) <= {0, 1}
    assert len(match([box(0, 0, 10, 10), box(10, 0, 20, 10)], [box(0, 0, 20, 10)])) == 1


def test_low_overlap_is_a_miss():
    assert match([box(0, 0, 10, 10)], [box(6, 0, 16, 10)]) == set()


def test_groups_by_size_and_edge():
    assert groups(box(0, 40, 5, 45), 100, 100) == ("small (under 0.5%)", "cut off by the image edge")
    assert groups(box(30, 30, 60, 60), 100, 100) == ("large (over 2%)", "fully in view")


def test_labels_are_read_in_pixels(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("0 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5\n")
    (window,) = read_labels(path, 200, 100)
    assert np.allclose(window.bounds, (20, 10, 100, 50))
    assert read_labels(tmp_path / "missing.txt", 200, 100) == []


def test_looser_threshold_accepts_a_loose_outline():
    truth, loose_outline = [box(0, 0, 10, 10)], [box(4, 0, 14, 10)]
    assert match(truth, loose_outline) == set()
    assert match(truth, loose_outline, 0.3) == {0}
