"""Cut photos into overlapping crops with YOLO segmentation labels."""
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml
from shapely.geometry import box

from .annotations import find_pairs, load_pair, polygon_parts, to_polygons, write_image

SPLITS = ("train", "val", "test")
# The dataset paper lists these drone photos as having deformed windows.
# It writes the last one as d081, so d0081 is left out too.
DEFORMED = {"d0241", "d0239", "d0224", "d0221", "d0216", "d0113", "d0107", "d081", "d0081"}


def add_arguments(parser):
    parser.add_argument("--source", type=Path, required=True, help="folder with photos and JSON files")
    parser.add_argument("--out", type=Path, default=Path("data/hznu_yolo"))
    parser.add_argument("--label", default="window")
    parser.add_argument("--crop", type=int, default=1600, help="crop size in original pixels")
    parser.add_argument("--save-size", type=int, default=960, help="crops are shrunk to this size")
    parser.add_argument("--overlap", type=float, default=0.2)
    parser.add_argument("--min-visible", type=float, default=0.15,
                        help="drop windows with less than this share inside the crop")
    parser.add_argument("--val", type=float, default=0.15, help="share of photos used to pick the checkpoint")
    parser.add_argument("--test", type=float, default=0.15, help="share of photos used only for final scores")
    parser.add_argument("--keep-empty", type=float, default=0.1, help="share of windowless crops to keep")
    parser.add_argument("--seed", type=int, default=0)


def crop_starts(length, size, step):
    """Crop positions along one axis that cover every pixel."""
    if length <= size:
        return [0]
    return [*range(0, length - size, step), length - size]


def clip_windows(windows, x, y, width, height, min_visible):
    """Clip windows to a crop and return their outlines scaled to 0..1."""
    frame, outlines = box(x, y, x + width, y + height), []
    for window in windows:
        if not window.intersects(frame):
            continue
        for part in polygon_parts(window.intersection(frame)):
            if part.area >= max(min_visible * window.area, 16):
                points = np.array(part.exterior.coords[:-1])
                outlines.append(np.clip((points - [x, y]) / [width, height], 0, 1))
    return outlines


def split_photos(pairs, val, test, rng):
    """Assign whole photos to splits, so crops of one building never cross between them."""
    pairs = list(pairs)
    rng.shuffle(pairs)
    val_count, test_count = (max(1, round(len(pairs) * share)) for share in (val, test))
    if val_count + test_count >= len(pairs):
        raise SystemExit(f"{len(pairs)} photos are too few to split")
    names = ["val"] * val_count + ["test"] * test_count
    names += ["train"] * (len(pairs) - len(names))
    return list(zip(names, pairs))


def run(args):
    if args.out.exists():
        if not (args.out / "data.yaml").exists():
            raise SystemExit(f"{args.out} exists but was not made by this command. Choose another --out.")
        shutil.rmtree(args.out)

    pairs = [p for p in find_pairs(args.source) if p[0].stem.lower() not in DEFORMED]
    rng = random.Random(args.seed)
    photos_by_split = split_photos(pairs, args.val, args.test, rng)

    for split in SPLITS:
        (args.out / "images" / split).mkdir(parents=True)
        (args.out / "labels" / split).mkdir(parents=True)
    # Written first so an interrupted run can be replaced safely
    (args.out / "data.yaml").write_text(yaml.safe_dump({
        "path": args.out.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "window"},
        "title": "HZNU test",
        "crop": args.crop,
        "pictures_are_public": True,
    }, sort_keys=False), encoding="utf-8")

    totals = {split: [0, 0, 0] for split in SPLITS}
    step = max(1, int(args.crop * (1 - args.overlap)))
    for i, (split, (image_path, json_path)) in enumerate(photos_by_split):
        image, shapes, problem = load_pair(image_path, json_path)
        if problem:
            print(f"skipped {image_path.name}: {problem}")
            continue
        windows = [polygon for label, points in shapes
                   if label.lower().startswith(args.label.lower()) for polygon in to_polygons(points)]
        totals[split][0] += 1
        height, width = image.shape[:2]
        crop_w, crop_h = min(args.crop, width), min(args.crop, height)
        for y in crop_starts(height, args.crop, step):
            for x in crop_starts(width, args.crop, step):
                outlines = clip_windows(windows, x, y, crop_w, crop_h, args.min_visible)
                if not outlines and rng.random() >= args.keep_empty:
                    continue
                crop = image[y:y + crop_h, x:x + crop_w]
                scale = min(1, args.save_size / max(crop.shape[:2]))
                if scale < 1:
                    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                name = f"{image_path.stem}_{x}_{y}"
                write_image(args.out / "images" / split / f"{name}.jpg", crop)
                lines = ["0 " + " ".join(f"{v:.6f}" for v in outline.ravel()) for outline in outlines]
                (args.out / "labels" / split / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")
                totals[split][1] += 1
                totals[split][2] += len(lines)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(pairs)} photos done")

    for split, (photos, crops, count) in totals.items():
        print(f"{split}: {photos} photos, {crops} crops, {count} windows")
    if not totals["train"][2]:
        raise SystemExit(f"No '{args.label}' labels found. Run 'inspect' to see the label names.")
    print(f"Wrote {args.out / 'data.yaml'}")
