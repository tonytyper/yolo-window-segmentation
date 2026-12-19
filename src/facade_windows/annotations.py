"""Read and write images, and read LabelMe-style JSON annotations."""
import json
from pathlib import Path

import cv2
import numpy as np
from shapely import make_valid
from shapely.geometry import Polygon

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def read_image(path, flags=cv2.IMREAD_COLOR):
    # imdecode also handles non-ASCII paths on Windows, where imread fails
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)


def write_image(path, image, quality=92):
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise OSError(f"could not encode {path}")
    data.tofile(str(path))


def polygon_parts(geometry):
    """Return the polygons inside any shapely geometry, dropping points and lines."""
    if geometry.geom_type == "Polygon":
        return [] if geometry.is_empty else [geometry]
    return [p for g in getattr(geometry, "geoms", []) for p in polygon_parts(g)]


def to_polygons(points):
    """Build valid polygons from points, repairing outlines that cross themselves."""
    polygon = Polygon(points)
    return polygon_parts(polygon if polygon.is_valid else make_valid(polygon))


def find_pairs(source):
    """Match every JSON file under source to the image with the same name."""
    source = Path(source)
    if not source.is_dir():
        raise SystemExit(f"Folder not found: {source}")
    images = {}
    for path in sorted(source.rglob("*")):
        if path.suffix.lower() in IMAGE_TYPES:
            if path.stem in images:
                raise SystemExit(
                    f"Two images are named {path.stem}:\n  {images[path.stem]}\n  {path}\n"
                    "Use only the 'original' folder. The 'perspective correction' folder holds "
                    "the same buildings again, which would leak them between train and val."
                )
            images[path.stem] = path
    pairs = [(images[j.stem], j) for j in sorted(source.rglob("*.json")) if j.stem in images]
    if not pairs:
        raise SystemExit(f"No image and JSON files with matching names under {source}")
    return pairs


def load_pair(image_path, json_path):
    """Return (image, [(label, Nx2 points)], problem). problem is None when the pair is usable."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "shapes" not in data:
        found = list(data)[:10] if isinstance(data, dict) else type(data).__name__
        raise SystemExit(f"{json_path} is not LabelMe format: expected a 'shapes' list, found {found}")
    shapes = []
    for shape in data["shapes"]:
        points = np.array(shape["points"], dtype=np.float64)
        if shape.get("shape_type") == "rectangle" and len(points) == 2:
            (x1, y1), (x2, y2) = points
            points = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
        if len(points) >= 3:
            shapes.append((str(shape["label"]).strip(), points))

    image = read_image(image_path)
    if image is None:
        return None, [], "image could not be read"
    expected = data.get("imageWidth"), data.get("imageHeight")
    if all(expected) and image.shape[1::-1] != expected:
        # The labels may have been drawn before the photo's rotation tag was applied
        image = read_image(image_path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image.shape[1::-1] != expected:
            return None, [], f"image is {image.shape[1]}x{image.shape[0]}, labels say {expected[0]}x{expected[1]}"
    return image, shapes, None
