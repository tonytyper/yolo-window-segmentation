import pytest

from facade_windows.cli import main
from facade_windows.report import render, replace_section


def record(run, score, public=True, found=8):
    return {"run": run, "test_set": "Public" if public else "Private", "images": 2, "windows": 10, "precision": 0.9,
            "recall": 0.8, "map50": 0.7, "map50_95": score, "note": "a|b", "pictures_are_public": public,
            "recall_by_group": {"fully in view": {"found": found, "windows": 10},
                                "small (under 0.5%)": {"found": 0, "windows": 0}}}


def test_best_public_run_is_featured_by_default():
    text = render([record("weak", 0.3), record("strong", 0.5), record("hidden", 0.9, public=False)],
                  picture_exists=lambda path: True)
    assert "docs/images/strong.jpg" in text and "docs/images/hidden.jpg" not in text
    assert "| Windows | Total | `strong` | `weak` |" in text
    assert "a/b" in text and "small" not in text


def test_featured_run_can_be_chosen():
    text = render([record("weak", 0.3, found=9), record("strong", 0.5)], "weak", lambda path: True)
    assert "docs/images/weak.jpg" in text and "docs/images/strong.jpg" not in text
    assert "| fully in view | 10 | 90.0% | 80.0% |" in text


def test_unknown_featured_run_is_an_error():
    with pytest.raises(SystemExit):
        render([record("strong", 0.5)], "typo")


def test_private_runs_get_scores_but_no_picture():
    text = render([record("hidden", 0.9, public=False)], "hidden", lambda path: True)
    assert "| fully in view | 10 | 80.0% |" in text and ".jpg" not in text


def test_report_replaces_only_the_results_section(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("# Title\n\n## Results\n\nold\ntable\n\n### Reading the results\n\nkeep\n")
    (tmp_path / "results").mkdir()
    for _ in range(2):
        main(["report", "--results", str(tmp_path / "results"), "--readme", str(readme)])
    assert readme.read_text() == "# Title\n\n## Results\n\nNo runs recorded yet.\n\n### Reading the results\n\nkeep\n"


def test_section_ends_at_the_next_heading_outside_code():
    text = "## Results\n\nold\n```\n# not a heading\n```\nold\n## Method\nkeep"
    assert replace_section(text, "new") == "## Results\n\nnew\n\n## Method\nkeep"


def test_results_section_can_be_last():
    assert replace_section("# A\n## Results\nold", "new") == "# A\n## Results\n\nnew\n"


@pytest.mark.parametrize("text", ["# A\nno section", "## Results\n## Results\n"])
def test_missing_or_repeated_heading_is_an_error(text):
    with pytest.raises(SystemExit):
        replace_section(text, "new")


def test_notes_state_crop_size_and_overall_recall():
    groups = {"fully in view": {"found": 6, "windows": 8}, "cut off by the image edge": {"found": 2, "windows": 2}}
    text = render([{**record("only", 0.5), "crop": 800, "recall_by_group": groups}])
    assert "Images are 800 px crops." in text and "(80.0% overall for `only` at that threshold)" in text


def test_diagnostic_tables_appear_when_recorded():
    groups = {"small (under 0.5%)": {"found": 1, "windows": 4}, "fully in view": {"found": 1, "windows": 4}}
    extra = {"recall_by_size_iou30": {"small (under 0.5%)": {"found": 3, "windows": 4}},
             "recall_by_size_and_position": {"small (under 0.5%), fully in view": {"found": 1, "windows": 4}}}
    text = render([{**record("new", 0.5), "recall_by_group": groups, **extra}])
    assert "| small (under 0.5%) | 4 | 25.0% | 75.0% |" in text
    assert "| small (under 0.5%) | 25.0% of 4 | none |" in text
    assert "two match thresholds" not in render([record("old", 0.5)])
