"""Score a trained model and break its recall down by window size and position."""
import json
import re
from pathlib import Path

import cv2
import numpy as np
import yaml
from shapely.geometry import Polygon
from shapely.ops import unary_union

from .annotations import IMAGE_TYPES, read_image, to_polygons, write_image

# Window area as a share of the image
SIZES = {"small (under 0.5%)": (0, 0.005), "medium (0.5 to 2%)": (0.005, 0.02), "large (over 2%)": (0.02, 2)}
POSITIONS = ("fully in view", "cut off by the image edge")
LOOSE_IOU = 0.3
TRUTH_COLOR, FOUND_COLOR = (80, 200, 80), (240, 130, 30)


def add_arguments(parser):
    parser.add_argument("--run", dest="run_dir", type=Path, required=True, help="training run folder")
    parser.add_argument("--data", type=Path, required=True, help="dataset YAML with a 'title'")
    parser.add_argument("--confidence", type=float, default=0.25, help="threshold for the recall breakdown")
    parser.add_argument("--device", default=None, help="for example 0 or cpu")
    parser.add_argument("--note", default="")
    parser.add_argument("--out", type=Path, default=Path("results"))


def match(truth, found, threshold=0.5):
    """Pair predictions with true windows, best overlap first. Returns matched truth indexes."""
    overlaps = []
    for i, t in enumerate(truth):
        for j, f in enumerate(found):
            shared = t.intersection(f).area
            if shared:
                overlaps.append((shared / (t.area + f.area - shared), i, j))
    matched, used = set(), set()
    for iou, i, j in sorted(overlaps, reverse=True):
        if iou < threshold:
            break
        if i not in matched and j not in used:
            matched.add(i)
            used.add(j)
    return matched


def read_labels(path, width, height):
    """Read a YOLO segmentation label file as pixel polygons."""
    polygons = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            values = np.array(line.split()[1:], dtype=float)
            if len(values) >= 6:
                polygons.append(unary_union(to_polygons(values.reshape(-1, 2) * [width, height])))
    return [p for p in polygons if p.area > 0]


def groups(polygon, width, height):
    """Name the size and position groups a window belongs to."""
    share = polygon.area / (width * height)
    size = next(name for name, (low, high) in SIZES.items() if low <= share < high)
    x1, y1, x2, y2 = polygon.bounds
    cut_off = x1 <= 2 or y1 <= 2 or x2 >= width - 2 or y2 >= height - 2
    return size, "cut off by the image edge" if cut_off else "fully in view"


def draw(image, polygons, color):
    fill = image.copy()
    outlines = [np.array(p.exterior.coords, np.int32) for g in polygons for p in to_parts(g)]
    cv2.fillPoly(fill, outlines, color)
    image = cv2.addWeighted(image, 0.65, fill, 0.35, 0)
    cv2.polylines(image, outlines, True, color, 2)
    return image


def to_parts(geometry):
    return [geometry] if isinstance(geometry, Polygon) else list(geometry.geoms)


def counts_to_json(counts):
    return {group: {"found": hit, "windows": total} for group, (hit, total) in counts.items()}


def run(args):
    from ultralytics import YOLO, __version__

    data = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    settings = yaml.safe_load((args.run_dir / "args.yaml").read_text(encoding="utf-8"))
    title = data.get("title")
    if not title:
        raise SystemExit(f"Add a 'title' to {args.data}, it names this test set in the results")
    model = YOLO(args.run_dir / "weights" / "best.pt")
    options = {"imgsz": settings["imgsz"], "device": args.device, "verbose": False}
    scores = model.val(data=str(args.data), split="test", plots=False, **options)

    image_dir = Path(data["path"]) / data["test"]
    images = sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_TYPES)
    # Recall counts per group: at IoU 0.5, at a looser IoU, and for each size and position pair
    tally = {name: [0, 0] for name in (*SIZES, *POSITIONS)}
    loose = {name: [0, 0] for name in SIZES}
    combined = {f"{size}, {position}": [0, 0] for size in SIZES for position in POSITIONS}
    samples = []
    for path in images:
        image = read_image(path)
        height, width = image.shape[:2]
        # images/x.jpg pairs with labels/x.txt, using the last "images" folder in the path
        parts = list(path.parts)
        parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
        truth = read_labels(Path(*parts).with_suffix(".txt"), width, height)
        result = model.predict(image, conf=args.confidence, **options)[0]
        outlines = result.masks.xy if result.masks is not None else []
        found = [unary_union(to_polygons(o)) for o in outlines if len(o) >= 3]
        found = [f for f in found if f.area > 0]
        matched, matched_loose = match(truth, found), match(truth, found, LOOSE_IOU)
        for i, window in enumerate(truth):
            size, position = groups(window, width, height)
            for counts, hit in ((tally[size], i in matched), (tally[position], i in matched),
                                (loose[size], i in matched_loose), (combined[f"{size}, {position}"], i in matched)):
                counts[0] += hit
                counts[1] += 1
        if truth:
            samples.append((len(matched) / len(truth), path, truth, found))

    name = args.run_dir.name
    record = {
        "run": name,
        "test_set": title,
        "pictures_are_public": bool(data.get("pictures_are_public")),
        "images": len(images),
        "windows": sum(len(s[2]) for s in samples),
        "precision": round(float(scores.seg.mp), 4),
        "recall": round(float(scores.seg.mr), 4),
        "map50": round(float(scores.seg.map50), 4),
        "map50_95": round(float(scores.seg.map), 4),
        "inference_ms": round(float(scores.speed["inference"]), 1),
        "recall_by_group": counts_to_json(tally),
        "recall_by_size_iou30": counts_to_json(loose),
        "recall_by_size_and_position": counts_to_json(combined),
        "training": {"model": Path(settings["model"]).stem, "image_size": settings["imgsz"],
                     "epochs": settings["epochs"], "seed": settings["seed"], "ultralytics": __version__},
        "crop": data.get("crop"),
        "note": args.note,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    target = args.out / f"{name}__{slug}.json"
    target.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"{title}: mask mAP50 {record['map50']:.3f}, mAP50-95 {record['map50_95']:.3f}. Saved {target}")

    if record["pictures_are_public"] and samples:
        # Worst, middle and best photo, so the figure is not cherry-picked
        samples.sort(key=lambda s: (s[0], s[1].name))
        rows = []
        for _, path, truth, found in (samples[0], samples[len(samples) // 2], samples[-1]):
            image = read_image(path)
            size = (600, round(600 * image.shape[0] / image.shape[1]))
            pair = [cv2.resize(draw(image, shapes, color), size, interpolation=cv2.INTER_AREA)
                    for shapes, color in ((truth, TRUTH_COLOR), (found, FOUND_COLOR))]
            gap = np.full((size[1], 12, 3), 255, np.uint8)
            rows += [np.hstack([pair[0], gap, pair[1]]), np.full((12, 1212, 3), 255, np.uint8)]
        figure = Path("docs/images") / f"{name}.jpg"
        figure.parent.mkdir(parents=True, exist_ok=True)
        write_image(figure, np.vstack(rows[:-1]), 88)
        print(f"Saved {figure}")
    else:
        print("This test set is private, so only scores were saved and no pictures")
