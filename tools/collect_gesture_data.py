"""Collect labeled 21-point hand landmarks from webcam into CSV (no images saved)."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import time

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import numpy as np

from hand_gesture.data import GESTURE_CLASSES, GESTURE_LABELS
from hand_gesture.infer import HandGestureRecognizer


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/hand_gesture/landmarks_webcam.csv"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--samples-per-class", type=int, default=120)
    args = parser.parse_args(argv)

    # Use HandGestureRecognizer's detector helper directly without needing a checkpoint
    rec = object.__new__(HandGestureRecognizer)
    rec._backend = None
    rec._detector = None
    rec._mp = None
    rec._init_detector(HandGestureRecognizer.__init__.__defaults__[-1])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    header = ["label"] + [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]
    write_header = not args.output.is_file() or args.output.stat().st_size == 0

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {args.camera}.")
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    rows = []
    try:
        for label in GESTURE_CLASSES:
            count = 0
            recording = False
            while count < args.samples_per_class:
                ok, bgr = cap.read()
                if not ok:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                pts, bbox = rec.extract_hand(rgb)
                view = cv2.flip(bgr, 1)
                h, w = view.shape[:2]
                if bbox is not None:
                    x, y, bw, bh = bbox
                    mx = w - x - bw
                    cv2.rectangle(view, (mx, y), (mx + bw, y + bh), (0, 220, 120), 2)
                status = f"RECORDING {count}/{args.samples_per_class}" if recording else "Press SPACE to record"
                cv2.putText(view, f"Gesture: {GESTURE_LABELS[label]} ({label})", (20, 38),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                cv2.putText(view, f"{status} | Q to quit", (20, 76),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 230, 180) if recording else (0, 210, 255), 2)
                cv2.imshow("Collect Hand Gestures (COS30082)", view)
                if recording and pts is not None:
                    rows.append([label] + [f"{v:.6f}" for v in pts.reshape(-1)])
                    count += 1
                    time.sleep(0.03)
                key = cv2.waitKey(1) & 0xFF
                if key == ord(" "):
                    recording = not recording
                elif key in (ord("q"), 27):
                    return 0
    finally:
        cap.release()
        cv2.destroyAllWindows()
        rec.close()

    with args.output.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if write_header:
            writer.writerow(header)
        writer.writerows(rows)
    print(f"Saved {len(rows)} landmark samples to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
