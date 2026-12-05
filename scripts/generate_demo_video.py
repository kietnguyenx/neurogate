"""Generate calibrated hardware-triggered AOI conveyor demo videos from real MVTec AD test images.

Creates clean MP4 test streams under data/synthetic/ matching the factory optical baseline
so users can test the Workbench 'Video' mode (binary WebSocket) without triggering false
Optical Drift Halts.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "synthetic"


def build_conveyor_video(
    dataset: str = "mvtec_ad",
    category: str = "screw",
    max_parts: int = 16,
    hold_seconds: float = 1.5,
    fps: int = 24,
    size: int = 512,
) -> Path:
    test_root = ROOT / "data" / "raw" / dataset / category / "test"
    if not test_root.exists():
        raise FileNotFoundError(f"MVTec test directory not found: {test_root}")

    good_files = sorted((test_root / "good").glob("*.png")) if (test_root / "good").exists() else []
    defect_files: list[Path] = []
    for sub in sorted([d for d in test_root.iterdir() if d.is_dir() and d.name != "good"]):
        defect_files.extend(sorted(sub.glob("*.png")))

    # Interleave good and defect parts realistically
    selected: list[Path] = []
    gi, di = 0, 0
    pattern = ["good", "defect", "good", "defect", "good"]
    for step in range(max_parts):
        want = pattern[step % len(pattern)]
        if want == "good" and gi < len(good_files):
            selected.append(good_files[gi])
            gi += 1
        elif di < len(defect_files):
            selected.append(defect_files[di])
            di += 1
        elif gi < len(good_files):
            selected.append(good_files[gi])
            gi += 1

    if not selected:
        raise RuntimeError(f"No PNG test images found under {test_root}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{dataset}_{category}_conveyor_demo.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (size, size))

    hold_frames = max(1, int(round(hold_seconds * fps)))
    for img_p in selected:
        img = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        frame = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        for _ in range(hold_frames):
            writer.write(frame)

    writer.release()
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate MVTec AOI conveyor demo videos.")
    parser.add_argument("--categories", nargs="+", default=["screw", "metal_nut"], help="MVTec AD categories")
    parser.add_argument("--max-parts", type=int, default=16, help="Number of parts per demo clip")
    parser.add_argument("--hold-seconds", type=float, default=1.5, help="Hold time per triggered part")
    args = parser.parse_args()

    for cat in args.categories:
        out = build_conveyor_video(category=cat, max_parts=args.max_parts, hold_seconds=args.hold_seconds)
        print(f"Generated: {out}")


if __name__ == "__main__":
    main()
