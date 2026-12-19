"""Save evenly spaced frames from videos for labeling."""
from pathlib import Path

import cv2
import numpy as np

from .annotations import write_image

VIDEO_TYPES = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def add_arguments(parser):
    parser.add_argument("--source", type=Path, required=True, help="a video or a folder of videos")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-video", type=int, default=25)


def run(args):
    videos = [args.source] if args.source.is_file() else sorted(
        p for p in args.source.rglob("*") if p.suffix.lower() in VIDEO_TYPES)
    if not videos:
        raise SystemExit(f"No videos found in {args.source}")
    args.out.mkdir(parents=True, exist_ok=True)
    for video in videos:
        capture = cv2.VideoCapture(str(video))
        total = max(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
        wanted = set(np.linspace(0, total - 1, min(args.per_video, total)).astype(int).tolist())
        saved = index = 0
        # Reading in order is slower than seeking but always lands on the exact frame
        while capture.grab():
            if index in wanted:
                ok, frame = capture.retrieve()
                if ok:
                    write_image(args.out / f"{video.stem}_{index:06d}.jpg", frame, 95)
                    saved += 1
            index += 1
        capture.release()
        print(f"{video.name}: saved {saved} frames")
