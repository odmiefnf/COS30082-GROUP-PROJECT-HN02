"""Real-time hand landmark localization (MediaPipe) + PyTorch GestureMLP inference."""
from __future__ import annotations

from pathlib import Path
import urllib.request

import numpy as np
import torch

from .data import (
    FEATURE_DIM,
    GESTURE_CLASSES,
    GESTURE_ICONS,
    GESTURE_LABELS,
    extract_gesture_features,
)
from .model import GestureMLP

DEFAULT_LANDMARKER_MODEL = (
    Path(__file__).resolve().parents[1] / "attendance_app" / "models" / "hand_landmarker.task"
)
LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


def ensure_landmarker_model(path: Path = DEFAULT_LANDMARKER_MODEL) -> Path:
    path = Path(path)
    if path.is_file() and path.stat().st_size > 100_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(LANDMARKER_URL, str(path))
    return path


class HandGestureRecognizer:
    """Detect 21 hand landmarks with MediaPipe and classify gestures with trained GestureMLP."""

    def __init__(
        self,
        checkpoint: str | Path,
        device: str = "cpu",
        confidence_threshold: float = 0.72,
        enable_detector: bool = True,
        landmarker_model: Path = DEFAULT_LANDMARKER_MODEL,
    ) -> None:
        self.checkpoint = Path(checkpoint).resolve()
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"Hand gesture checkpoint not found: {self.checkpoint}")
        self.device = torch.device(
            "cuda" if device == "cuda" or (device == "auto" and torch.cuda.is_available()) else "cpu"
        )
        self.confidence_threshold = float(confidence_threshold)
        payload = torch.load(self.checkpoint, map_location=self.device, weights_only=False)
        self.config = payload.get("config") or {}
        self.classes = tuple(self.config.get("classes") or GESTURE_CLASSES)
        input_dim = int(self.config.get("input_dim", FEATURE_DIM))
        hidden_dims = tuple(self.config.get("hidden_dims") or (128, 64))
        dropout = float(self.config.get("dropout", 0.25))
        self.model = GestureMLP(
            input_dim=input_dim,
            num_classes=len(self.classes),
            hidden_dims=(int(hidden_dims[0]), int(hidden_dims[1])),
            dropout=dropout,
        ).to(self.device)
        self.model.load_state_dict(payload["model_state"], strict=True)
        self.model.eval()

        self._backend = None
        self._detector = None
        self._mp = None
        if enable_detector:
            self._init_detector(landmarker_model)

    def _init_detector(self, landmarker_model: Path) -> None:
        import mediapipe as mp
        self._mp = mp
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._backend = "solutions"
            self._detector = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                model_complexity=0,
                min_detection_confidence=0.6,
                min_tracking_confidence=0.5,
            )
            return
        # MediaPipe >= 0.10.30 Tasks API
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        model_path = ensure_landmarker_model(landmarker_model)
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._backend = "tasks"
        self._detector = mp_vision.HandLandmarker.create_from_options(options)

    def extract_hand(self, rgb: np.ndarray):
        """Return (landmarks_21x3, bbox_xywh) for the primary detected hand, or (None, None)."""
        if self._detector is None:
            return None, None
        h, w = rgb.shape[:2]
        if self._backend == "solutions":
            res = self._detector.process(rgb)
            if not res.multi_hand_landmarks:
                return None, None
            lm_list = res.multi_hand_landmarks[0].landmark
        else:
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            res = self._detector.detect(mp_image)
            if not res.hand_landmarks:
                return None, None
            lm_list = res.hand_landmarks[0]
        pts = np.array([[lm.x, lm.y, lm.z] for lm in lm_list], dtype=np.float32)
        xs = pts[:, 0] * w
        ys = pts[:, 1] * h
        pad = 16
        x0 = max(0, int(xs.min()) - pad)
        y0 = max(0, int(ys.min()) - pad)
        x1 = min(w, int(xs.max()) + pad)
        y1 = min(h, int(ys.max()) + pad)
        bbox = [x0, y0, max(1, x1 - x0), max(1, y1 - y0)]
        return pts, bbox

    def predict_landmarks(self, landmarks) -> dict:
        features = extract_gesture_features(landmarks)
        tensor = torch.from_numpy(features).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            probs = torch.softmax(self.model(tensor), dim=1)[0].cpu().numpy()
        best_idx = int(np.argmax(probs))
        label = self.classes[best_idx]
        confidence = float(probs[best_idx])
        return {
            "label": label,
            "display_label": GESTURE_LABELS.get(label, label.replace("_", " ").title()),
            "icon": GESTURE_ICONS.get(label, "✋"),
            "confidence": confidence,
            "confident": confidence >= self.confidence_threshold,
            "scores": {name: float(probs[i]) for i, name in enumerate(self.classes)},
        }

    def predict_frame(self, rgb: np.ndarray) -> dict | None:
        pts, bbox = self.extract_hand(rgb)
        if pts is None:
            return None
        result = self.predict_landmarks(pts)
        result["bbox"] = bbox
        return result

    def close(self) -> None:
        if self._detector is not None and hasattr(self._detector, "close"):
            try:
                self._detector.close()
            except Exception:
                pass
            self._detector = None
