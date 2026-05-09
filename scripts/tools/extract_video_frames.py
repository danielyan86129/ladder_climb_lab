# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Extract evenly spaced diagnostic frames from a video."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def extract_frames(video: Path, output_dir: Path, count: int) -> list[Path]:
    """Extract ``count`` evenly spaced frames from ``video``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        raise RuntimeError(f"Unable to read frames from video: {video}")

    if count <= 1:
        indices = [frame_count - 1]
    else:
        indices = sorted({round(i * (frame_count - 1) / (count - 1)) for i in range(count)})

    written = []
    for index in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if ok:
            path = output_dir / f"frame_{index:04d}.png"
            cv2.imwrite(str(path), frame)
            written.append(path)
    cap.release()
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=5)
    args = parser.parse_args()

    for path in extract_frames(args.video, args.output_dir, args.count):
        print(path)


if __name__ == "__main__":
    main()
