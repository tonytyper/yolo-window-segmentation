"""Rebuild the results section of the README from results/*.json."""
import json
import re
from pathlib import Path

HEADING = "## Results"


def add_arguments(parser):
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    parser.add_argument("--featured", help="run whose picture is shown (default: best public mAP50-95)")


# Every window is in exactly one of these two groups
POSITIONS = ("fully in view", "cut off by the image edge")


def recall(group):
    return f"{group['found'] / group['windows']:.1%}" if group["windows"] else "n/a"


def render(records, featured=None, picture_exists=lambda path: Path(path).exists()):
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
    if featured:
        matches = [r for r in records if r["run"] == featured]
        if not matches:
            raise SystemExit(f"No results for a run named {featured}")
        best = max(matches, key=lambda r: r["pictures_are_public"])
    else:
        best = max(public or records, key=lambda r: r["map50_95"])

    # Every run scored on the featured test set, featured run first
    runs = [best] + [r for r in records if r["test_set"] == best["test_set"] and r is not best]
    names = " | ".join(f"`{r['run']}`" for r in runs)
    lines += ["", f"**Recall by window type** ({best['test_set']}, mask IoU of at least 0.5)", "",
              f"| Windows | Total | {names} |", "|---|---:|" + "---:|" * len(runs)]
    for group, totals in best["recall_by_group"].items():
        if totals["windows"]:
            cells = " | ".join(recall(r["recall_by_group"].get(group, {"found": 0, "windows": 0})) for r in runs)
            lines.append(f"| {group} | {totals['windows']} | {cells} |")

    found = sum(best["recall_by_group"].get(g, {}).get("found", 0) for g in POSITIONS)
    total = sum(best["recall_by_group"].get(g, {}).get("windows", 0) for g in POSITIONS)
    crops = {r.get("crop") for r in records}
    notes = [f"Images are {crops.pop()} px crops." if len(crops) == 1 and None not in crops else "",
             "Precision and recall are taken at the confidence threshold that maximizes F1.",
             "The recall breakdown matches each prediction to at most one labeled window at mask IoU 0.5 or higher,",
             "with confidence fixed at 0.25"
             + (f" ({found / total:.1%} overall for `{best['run']}` at that threshold)." if total else "."),
             "Window size is mask area as a share of the image."]
    lines += ["", " ".join(n for n in notes if n)]

    loose, combined = best.get("recall_by_size_iou30"), best.get("recall_by_size_and_position")
    sizes = [g for g, t in best["recall_by_group"].items() if g not in POSITIONS and t["windows"]]
    if loose:
        lines += ["", f"**Recall by size at two match thresholds** (`{best['run']}`)", "",
                  "| Windows | Total | IoU 0.5 | IoU 0.3 |", "|---|---:|---:|---:|"]
        for size in sizes:
            group = best["recall_by_group"][size]
            lines.append(f"| {size} | {group['windows']} | {recall(group)} | {recall(loose[size])} |")
    if combined:
        lines += ["", f"**Recall by size and edge clipping** (`{best['run']}`, IoU 0.5)", "",
                  "| Windows | " + " | ".join(POSITIONS) + " |", "|---|" + "---:|" * len(POSITIONS)]
        for size in sizes:
            cells = [combined.get(f"{size}, {p}", {"found": 0, "windows": 0}) for p in POSITIONS]
            cells = [f"{recall(c)} of {c['windows']}" if c["windows"] else "none" for c in cells]
            lines.append(f"| {size} | " + " | ".join(cells) + " |")

    picture = f"docs/images/{best['run']}.jpg"
    if best in public and picture_exists(picture):
        lines += ["", f"![Labels and predictions for {best['run']}]({picture})", "",
                  f"Labels on the left, `{best['run']}` predictions on the right. Rows are the photos with the "
                  "worst, middle and best recall. Photos: Hznu Facade Dataset, CC BY 4.0, cropped, with "
                  "outlines added."]
    return "\n".join(lines)


def replace_section(text, body):
    """Replace everything between the Results heading and the next heading with body."""
    lines = text.split("\n")
    starts = [i for i, line in enumerate(lines) if line.strip() == HEADING]
    if len(starts) != 1:
        raise SystemExit(f"Expected exactly one '{HEADING}' heading in the README, found {len(starts)}")
    start = starts[0] + 1
    end, in_code = len(lines), False
    for i in range(start, len(lines)):
        if lines[i].lstrip().startswith("```"):
            in_code = not in_code
        elif not in_code and re.match(r"#{1,6} ", lines[i]):
            end = i
            break
    tail = ["", *lines[end:]] if end < len(lines) else [""]
    return "\n".join([*lines[:start], "", body, *tail])


def run(args):
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.results.glob("*.json"))]
    text = args.readme.read_text(encoding="utf-8")
    args.readme.write_text(replace_section(text, render(records, args.featured)), encoding="utf-8")
    print(f"Updated {args.readme} with {len(records)} results")
