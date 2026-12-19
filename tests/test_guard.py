import pytest

from facade_windows.guard import file_problems


@pytest.mark.parametrize("path, content", [
    ("weights/best.pt", b""),
    ("private/frame.txt", b""),
    ("notes/frame.jpg", b""),
    ("docs/images/photo.jpg", b"\xff\xd8Exif\x00\x00"),
    ("notes.md", b"made for ACME corp"),
    ("acme.md", b""),
    ("config.yaml", b"path: " + b"/home/" + b"someone/data"),
    ("config.yaml", b"token: gh" + b"p_" + b"a" * 36),
    ("big.csv", b"0" * 2_000_001),
])
def test_private_content_is_blocked(path, content):
    assert list(file_problems(path, content, ["acme"]))


@pytest.mark.parametrize("path", ["README.md", "docs/images/sample.jpg", "results/baseline.json"])
def test_public_content_is_allowed(path):
    assert not list(file_problems(path, b"window scores", ["acme"]))
