"""Rebuild the results section of the README from results/*.json."""
import json
from pathlib import Path

START, END = "<!-- results:start -->", "<!-- results:end -->"


def add_arguments(parser):
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--readme", type=Path, default=Path("README.md"))


def render(records, picture_exists=lambda path: Path(path).exists()):
    """Turn result records into Markdown."""
    if not records:
        return "No runs recorded yet."
    records = sorted(records, key=lambda r: (r["test_set"], -r["map50_95"]))
    lines = ["| Run | Test set | Images | Windows | Precision | Recall | Mask mAP50 | Mask mAP50-95 | Notes |",
             "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in records:
        scores = " | ".join(f"{r[k]:.3f}" for k in ("precision", "recall", "map50", "map50_95"))
        note = r["note"].replace("|", "/")
        lines.append(f"| {r['run']} | {r['test_set']} | {r['images']} | {r['windows']} | {scores} | {note} |")

    public = [r for r in records if r["pictures_are_public"]]
    best = max(public or records, key=lambda r: r["map50_95"])
    lines += ["", f"**Where `{best['run']}` misses windows** ({best['test_set']}, mask IoU of at least 0.5)", "",
              "| Windows | Found | Total | Recall |", "|---|---:|---:|---:|"]
    for group, t in best["recall_by_group"].items():
        if not t["windows"]:
            continue
        lines.append(f"| {group} | {t['found']} | {t['windows']} | {t['found'] / t['windows']:.1%} |")
    picture = f"docs/images/{best['run']}.jpg"
    if best in public and picture_exists(picture):
        lines += ["", f"![Labels and predictions for {best['run']}]({picture})", "",
                  "Labels on the left, predictions on the right. Rows are the photos with the worst, middle "
                  "and best recall. Photos: Hznu Facade Dataset, CC BY 4.0, cropped, with outlines added."]
    return "\n".join(lines)


def run(args):
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.results.glob("*.json"))]
    text = args.readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise SystemExit(f"{args.readme} is missing the {START} and {END} markers")
    before, after = text.split(START)[0], text.split(END)[1]
    args.readme.write_text(f"{before}{START}\n{render(records)}\n{END}{after}", encoding="utf-8")
    print(f"Updated {args.readme} with {len(records)} results")
