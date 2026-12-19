"""Stop private files and words from being committed.

Enable once per clone, then list words that must never be published. The words
are stored in .git/config, which git never uploads:

    git config core.hooksPath .githooks
    git config --add guard.word "some private name"

Check everything already committed with: python src/facade_windows/guard.py --all
"""
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

PRIVATE_DIRS = {"data", "runs", "private"}
PRIVATE_TYPES = {".pt", ".pth", ".onnx", ".engine", ".torchscript", ".tflite", ".safetensors",
                 ".zip", ".mp4", ".mov", ".avi", ".mkv", ".m4v", ".env"}
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".heic", ".tif", ".tiff"}
MAX_BYTES = 2_000_000
PATTERNS = {
    "an access token": r"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_\w{30,}|hf_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}",
    "a private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "a path from a personal computer": r"[A-Za-z]:[\\/]+Users[\\/]+\w+|/(?:home|Users)/\w+/",
}


def git(*args, check=True):
    return subprocess.run(["git", *args], check=check, capture_output=True).stdout


def text_problems(text, words):
    for word in words:
        if word.lower() in text.lower():
            yield f'contains the private word "{word}"'
    for name, pattern in PATTERNS.items():
        if re.search(pattern, text):
            yield f"contains {name}"


def file_problems(path, content, words):
    p = PurePosixPath(path)
    suffix = p.suffix.lower()
    if p.parts[0] in PRIVATE_DIRS:
        yield f"the {p.parts[0]}/ folder is private"
    if suffix in PRIVATE_TYPES or p.name == ".env":
        yield "this file type is private"
    if len(content) > MAX_BYTES:
        yield f"file is {len(content) / 1e6:.1f} MB"
    if suffix in IMAGE_TYPES:
        if p.parts[:2] != ("docs", "images"):
            yield "pictures are only allowed in docs/images"
        if b"Exif\x00\x00" in content[:65536] or b"eXIf" in content[:65536]:
            yield "picture has camera metadata, which can include a GPS location"
        yield from text_problems(path, words)
    else:
        yield from text_problems(path + "\n" + content.decode("utf-8", "ignore"), words)


def main(argv):
    words = [w for w in git("config", "--get-all", "guard.word", check=False).decode().splitlines() if w.strip()]
    if not words:
        sys.exit('Blocked: add at least one private word with: git config --add guard.word "name"')
    if argv[:1] == ["--message"]:
        found = [("commit message", why) for why in text_problems(Path(argv[1]).read_text(encoding="utf-8"), words)]
        checked = None
    else:
        listing = git("ls-files", "-z", "--full-name", ":/") if "--all" in argv else \
            git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z")
        checked = [f for f in listing.decode().split("\0") if f]
        found = [(f, why) for f in checked for why in file_problems(f, git("show", f":{f}"), words)]
    if found:
        print("Blocked, this should not be public:")
        for name, why in found:
            print(f"  {name}: {why}")
        sys.exit(1)
    if checked is not None:
        print(f"Public check passed ({len(checked)} files)")


if __name__ == "__main__":
    main(sys.argv[1:])
