"""Landmark feature engineering, CSV loading and synthetic hand-pose generator."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

GESTURE_CLASSES = ("thumbs_up", "peace", "open_palm", "ok", "fist")
GESTURE_ICONS = {
    "thumbs_up": "👍",
    "peace": "✌️",
    "open_palm": "✋",
    "ok": "👌",
    "fist": "✊",
}
GESTURE_LABELS = {
    "thumbs_up": "Thumbs Up",
    "peace": "Peace",
    "open_palm": "Open Palm",
    "ok": "OK",
    "fist": "Fist",
}
CLASS_TO_INDEX = {name: i for i, name in enumerate(GESTURE_CLASSES)}

# 21 * 3 normalized coords + 5 fingertip-to-wrist distances + 5 tip-to-PIP ratios
# + 1 thumb-to-index tip distance (pinch cue for OK) = 74 features
FEATURE_DIM = 74
FINGERTIP_IDS = (4, 8, 12, 16, 20)
MCP_IDS = (2, 5, 9, 13, 17)
PIP_IDS = (3, 6, 10, 14, 18)


def extract_gesture_features(landmarks) -> np.ndarray:
    """Convert 21 hand landmarks (21x2 or 21x3) into a 74-dim invariant feature vector.

    Translation invariance: subtract wrist (landmark 0).
    Scale invariance: divide by maximum 2D distance from wrist.
    Adds 5 fingertip-to-wrist distances, 5 tip/PIP extension ratios and thumb-index pinch distance.
    """
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] != 21 or pts.shape[1] not in (2, 3):
        raise ValueError(f"Expected 21x2 or 21x3 landmarks, got shape {pts.shape}.")
    if pts.shape[1] == 2:
        pts = np.concatenate([pts, np.zeros((21, 1), dtype=np.float32)], axis=1)
    rel = pts - pts[0:1]
    scale = float(np.linalg.norm(rel[:, :2], axis=1).max())
    if not math.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    norm = rel / scale

    tip_dists = np.array([float(np.linalg.norm(norm[t, :2])) for t in FINGERTIP_IDS], dtype=np.float32)
    curl_ratios = np.array([
        float(np.linalg.norm(norm[t, :2])) / (float(np.linalg.norm(norm[p, :2])) + 1e-4)
        for t, p in zip(FINGERTIP_IDS, PIP_IDS)
    ], dtype=np.float32)
    thumb_index_dist = np.array([float(np.linalg.norm(norm[4, :2] - norm[8, :2]))], dtype=np.float32)
    return np.concatenate([norm.reshape(-1), tip_dists, curl_ratios, thumb_index_dist]).astype(np.float32)


def _base_pose(label: str) -> np.ndarray:
    """Canonical 21x3 hand skeleton (image coords: +x right, +y down, wrist at origin)."""
    pts = np.zeros((21, 3), dtype=np.float32)
    # Palm base / MCPs
    pts[0] = [0.0, 0.0, 0.0]
    pts[1] = [-0.18, -0.10, 0.0]
    pts[2] = [-0.30, -0.26, 0.0]
    pts[5] = [-0.22, -0.52, 0.0]
    pts[9] = [-0.04, -0.56, 0.0]
    pts[13] = [0.13, -0.52, 0.0]
    pts[17] = [0.28, -0.44, 0.0]

    def set_finger(mcp_idx, extended: bool, dx: float = 0.0):
        bx, by, _ = pts[mcp_idx]
        if extended:
            pts[mcp_idx + 1] = [bx + dx * 0.35, by - 0.22, 0.0]
            pts[mcp_idx + 2] = [bx + dx * 0.70, by - 0.38, 0.0]
            pts[mcp_idx + 3] = [bx + dx * 1.00, by - 0.52, 0.0]
        else:
            pts[mcp_idx + 1] = [bx + dx * 0.10, by - 0.12, -0.06]
            pts[mcp_idx + 2] = [bx * 0.85, by + 0.06, -0.10]
            pts[mcp_idx + 3] = [bx * 0.72, by + 0.18, -0.08]

    if label == "open_palm":
        pts[3] = [-0.42, -0.40, 0.0]
        pts[4] = [-0.54, -0.52, 0.0]
        set_finger(5, True, dx=-0.10)
        set_finger(9, True, dx=-0.02)
        set_finger(13, True, dx=0.06)
        set_finger(17, True, dx=0.14)
    elif label == "fist":
        pts[3] = [-0.16, -0.34, -0.08]
        pts[4] = [-0.02, -0.30, -0.10]
        set_finger(5, False)
        set_finger(9, False)
        set_finger(13, False)
        set_finger(17, False)
    elif label == "peace":
        pts[3] = [-0.12, -0.34, -0.08]
        pts[4] = [0.04, -0.32, -0.10]
        set_finger(5, True, dx=-0.16)
        set_finger(9, True, dx=0.14)
        set_finger(13, False)
        set_finger(17, False)
    elif label == "ok":
        # Thumb tip (4) and index tip (8) touch in a circle; middle, ring, pinky extended upward
        pts[3] = [-0.30, -0.44, -0.04]
        pts[4] = [-0.20, -0.58, -0.06]
        pts[6] = [-0.26, -0.72, -0.02]
        pts[7] = [-0.24, -0.66, -0.05]
        pts[8] = [-0.19, -0.59, -0.06]
        set_finger(9, True, dx=-0.02)
        set_finger(13, True, dx=0.10)
        set_finger(17, True, dx=0.22)
    elif label == "thumbs_up":
        # Hand rotated sideways (~90 deg) with thumb pointing straight up (-y)
        pts[1] = [0.06, -0.18, 0.0]
        pts[2] = [0.08, -0.40, 0.0]
        pts[3] = [0.07, -0.64, 0.0]
        pts[4] = [0.05, -0.90, 0.0]
        # Curled fingers stacked vertically on the side
        for row, mcp_idx in enumerate((5, 9, 13, 17)):
            y = -0.34 + row * 0.16
            pts[mcp_idx] = [0.28, y, 0.0]
            pts[mcp_idx + 1] = [0.42, y, -0.05]
            pts[mcp_idx + 2] = [0.34, y + 0.02, -0.10]
            pts[mcp_idx + 3] = [0.22, y + 0.02, -0.08]
    else:
        raise ValueError(f"Unknown gesture label: {label!r}")
    return pts


def _augment_landmarks(pts: np.ndarray, rng: np.random.Generator, allow_flip: bool = True) -> np.ndarray:
    out = pts.copy()
    if allow_flip and rng.random() < 0.5:
        out[:, 0] = -out[:, 0]
    angle = float(rng.uniform(-0.38, 0.38))  # +/- ~22 deg
    ca, sa = math.cos(angle), math.sin(angle)
    rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
    out[:, :2] = out[:, :2] @ rot.T
    out[:, 0] *= float(rng.uniform(0.88, 1.12))
    out[:, 1] *= float(rng.uniform(0.88, 1.12))
    out += rng.normal(0.0, 0.025, size=out.shape).astype(np.float32)
    # Random translation and scale in [0.1, 0.9] image space
    out *= float(rng.uniform(0.15, 0.35))
    out[:, 0] += float(rng.uniform(0.25, 0.75))
    out[:, 1] += float(rng.uniform(0.30, 0.75))
    return out


def generate_synthetic_dataset(output_csv: Path, samples_per_class: int = 400, seed: int = 42) -> Path:
    """Create a reproducible synthetic 21-landmark CSV dataset for bootstrapping/testing."""
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    header = ["label"] + [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for label in GESTURE_CLASSES:
            base = _base_pose(label)
            for _ in range(samples_per_class):
                sample = _augment_landmarks(base, rng)
                writer.writerow([label] + [f"{v:.6f}" for v in sample.reshape(-1)])
    return output_csv


def load_landmark_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load raw (N, 21, 3) landmarks and integer class labels from CSV."""
    landmarks, labels = [], []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            label = (row.get("label") or "").strip().lower()
            if label not in CLASS_TO_INDEX:
                continue
            coords = [
                [float(row[f"x{i}"]), float(row[f"y{i}"]), float(row.get(f"z{i}", 0.0))]
                for i in range(21)
            ]
            landmarks.append(coords)
            labels.append(CLASS_TO_INDEX[label])
    if not landmarks:
        raise ValueError(f"No valid gesture landmark rows found in {csv_path}.")
    return np.asarray(landmarks, dtype=np.float32), np.asarray(labels, dtype=np.int64)


class GestureLandmarkDataset(Dataset):
    def __init__(self, landmarks: np.ndarray, labels: np.ndarray, augment: bool = False, seed: int = 42):
        self.landmarks = np.asarray(landmarks, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        pts = self.landmarks[index]
        if self.augment:
            pts = pts.copy()
            if self.rng.random() < 0.5:
                pts[:, 0] = -pts[:, 0]
            angle = float(self.rng.uniform(-0.20, 0.20))
            ca, sa = math.cos(angle), math.sin(angle)
            rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
            pts[:, :2] = (pts[:, :2] - pts[0:1, :2]) @ rot.T + pts[0:1, :2]
            pts += self.rng.normal(0.0, 0.008, size=pts.shape).astype(np.float32)
        features = extract_gesture_features(pts)
        return torch.from_numpy(features), torch.tensor(int(self.labels[index]), dtype=torch.long)
