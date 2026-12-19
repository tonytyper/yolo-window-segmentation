"""Summarize the raw annotations and save outlined previews."""
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .annotations import find_pairs, load_pair, write_image


def add_arguments(parser):
    parser.add_argument("--source", type=Path, required=True, help="folder with photos and JSON files")
    parser.add_argument("--out", type=Path, default=Path("data/preview"))
    parser.add_argument("--label", default="window")
    parser.add_argument("--count", type=int, default=40, help="previews to save")
    parser.add_argument("--seed", type=int, default=0)


def run(args):
    pairs = find_pairs(args.source)
    drone = sum(image.stem.lower().startswith("d") for image, _ in pairs)
    print(f"{len(pairs)} labeled photos: {drone} from a drone, {len(pairs) - drone} from a handheld camera")

    chosen = set(random.Random(args.seed).sample(range(len(pairs)), min(args.count, len(pairs))))
    names, per_image, widths = Counter(), [], []
    args.out.mkdir(parents=True, exist_ok=True)
    for i, (image_path, json_path) in enumerate(pairs):
        image, shapes, problem = load_pair(image_path, json_path)
        if problem:
            print(f"skipped {image_path.name}: {problem}")
            continue
        names.update(label for label, _ in shapes)
        windows = [p for label, p in shapes if label.lower().startswith(args.label.lower())]
        per_image.append(len(windows))
        widths += [np.ptp(w[:, 0]) for w in windows]
        if i in chosen:
            # A different color per window shows whether glass walls are labeled pane by pane
            rng, fill = random.Random(i), image.copy()
            for window in windows:
                color = [rng.randint(60, 255) for _ in range(3)]
                cv2.fillPoly(fill, [window.astype(np.int32)], color)
                cv2.polylines(image, [window.astype(np.int32)], True, color, 6)
            image = cv2.addWeighted(image, 0.6, fill, 0.4, 0)
            scale = 1600 / max(image.shape[:2])
            write_image(args.out / f"{image_path.stem}.jpg", cv2.resize(image, None, fx=scale, fy=scale))

    print("Label names:", dict(names.most_common()))
    if widths:
        low, mid, high = np.percentile(widths, [10, 50, 90])
        print(f"Windows per photo: median {np.median(per_image):.0f}, total {sum(per_image)}")
        print(f"Window width in pixels: 10th percentile {low:.0f}, median {mid:.0f}, 90th percentile {high:.0f}")
        print(f"The median window fills 10% of a {mid / 0.1:.0f} px crop and 20% of a {mid / 0.2:.0f} px crop")
    print(f"Previews saved in {args.out}")
