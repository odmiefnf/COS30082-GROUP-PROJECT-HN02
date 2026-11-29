"""Unit tests for hand gesture feature extraction, GestureMLP and web touchless actions."""
from __future__ import annotations

import argparse
from pathlib import Path
import unittest
from unittest.mock import Mock

import numpy as np

from attendance_app.web import WebController
from hand_gesture.data import FEATURE_DIM, GESTURE_CLASSES, _base_pose, extract_gesture_features
from hand_gesture.infer import HandGestureRecognizer

PROJECT = Path(__file__).resolve().parents[1]
CHECKPOINT = PROJECT / "results/hand_gesture/best_model.pt"


class HandGestureTests(unittest.TestCase):
    def test_feature_extraction_is_translation_and_scale_invariant(self):
        base = _base_pose("thumbs_up")
        shifted_scaled = base * 2.5 + np.array([1.2, -0.7, 0.3], dtype=np.float32)
        f1 = extract_gesture_features(base)
        f2 = extract_gesture_features(shifted_scaled)
        self.assertEqual(f1.shape, (FEATURE_DIM,))
        np.testing.assert_allclose(f1, f2, atol=1e-4)

    def test_trained_checkpoint_classifies_all_four_canonical_poses(self):
        rec = HandGestureRecognizer(CHECKPOINT, device="cpu", enable_detector=False)
        for label in GESTURE_CLASSES:
            pred = rec.predict_landmarks(_base_pose(label))
            self.assertEqual(pred["label"], label)
            self.assertTrue(pred["confident"])
            self.assertGreater(pred["confidence"], 0.9)

    def test_mediapipe_landmarker_loads_and_returns_none_on_blank_frame(self):
        rec = HandGestureRecognizer(CHECKPOINT, device="cpu", enable_detector=True)
        try:
            self.assertIsNone(rec.predict_frame(np.zeros((240, 320, 3), dtype=np.uint8)))
        finally:
            rec.close()

    def test_web_controller_gesture_debounce_cooldown_and_action_mapping(self):
        args = argparse.Namespace(
            preview=True, session="test", camera=0, detector="yunet", device="cpu",
            num_threads=4, liveness_checkpoint=PROJECT / "results/liveness_mobilenetv3_20261120/best_model.pt",
            emotion_checkpoint=PROJECT / "results/emotion_fer_mnv3/best_model.pt",
            identity_config=PROJECT / "results/identity_app_config.json",
            database=PROJECT / "data/attendance/profiles.sqlite3",
        )
        ctrl = WebController(args)
        try:
            mock_rec = Mock()
            ctrl.gesture_recognizer = mock_rec
            ctrl.gesture_available = True
            frame = np.zeros((240, 320, 3), dtype=np.uint8)

            expected = [
                ("thumbs_up", "Thumbs Up", "👍", "open_register"),
                ("peace", "Peace", "✌️", "capture_shot"),
                ("open_palm", "Open Palm", "✋", "request_cancel_register"),
                ("ok", "OK", "👌", "confirm_cancel"),
                ("fist", "Fist", "✊", "dismiss_cancel"),
            ]
            t = 10.0
            for idx, (label, disp, icon, action) in enumerate(expected, 1):
                mock_rec.predict_frame.return_value = {
                    "label": label, "display_label": disp, "icon": icon,
                    "confidence": 0.95, "confident": True, "bbox": [10, 20, 80, 80],
                }
                # First 2 frames must NOT trigger action yet (debounce = 3 frames)
                ctrl._process_gesture(frame, t); t += 0.2
                ctrl._process_gesture(frame, t); t += 0.2
                self.assertEqual(ctrl._gesture_action_seq, idx - 1)
                # 3rd consecutive frame triggers action
                ctrl._process_gesture(frame, t)
                self.assertEqual(ctrl._gesture_action_seq, idx)
                self.assertEqual(ctrl.gesture_action["action"], action)
                # Cooldown blocks immediate re-trigger within 2.0s
                t += 0.2
                for _ in range(3):
                    ctrl._process_gesture(frame, t); t += 0.2
                self.assertEqual(ctrl._gesture_action_seq, idx)
                t += 2.2  # advance past 2.0s cooldown

            # Disabling gestures in settings clears gesture state
            res = ctrl.update_settings({"gesture_enabled": False})
            self.assertFalse(res["gesture_enabled"])
            self.assertEqual(ctrl.snapshot()["gesture_text"], "Off")
        finally:
            ctrl.close()


if __name__ == "__main__":
    unittest.main()
