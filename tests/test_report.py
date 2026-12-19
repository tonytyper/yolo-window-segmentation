from facade_windows.cli import main
from facade_windows.report import END, START, render


def record(run, score, public=True):
    return {"run": run, "test_set": "Public" if public else "Private", "images": 2, "windows": 10, "precision": 0.9,
            "recall": 0.8, "map50": 0.7, "map50_95": score, "note": "a|b", "pictures_are_public": public,
            "recall_by_group": {"fully in view": {"found": 8, "windows": 10}}}


def test_breakdown_and_picture_come_from_the_best_public_run():
    text = render([record("weak", 0.3), record("strong", 0.5), record("hidden", 0.9, public=False)], lambda path: True)
    assert "Where `strong` misses" in text and "docs/images/strong.jpg" in text
    assert "docs/images/hidden.jpg" not in text
    assert "80.0%" in text and "a/b" in text


def test_report_replaces_only_the_marked_section(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"top\n{START}\nold\n{END}\nbottom\n")
    (tmp_path / "results").mkdir()
    for _ in range(2):
        main(["report", "--results", str(tmp_path / "results"), "--readme", str(readme)])
    assert readme.read_text() == f"top\n{START}\nNo runs recorded yet.\n{END}\nbottom\n"
