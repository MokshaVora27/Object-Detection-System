import unittest
from pathlib import Path

import numpy as np
import torch
from streamlit.testing.v1 import AppTest

from detector import ObjectTracker


class FakeBoxes:
    def __init__(self, detections):
        self.xyxy = torch.tensor([item[0] for item in detections], dtype=torch.float32)
        self.cls = torch.tensor([item[1] for item in detections], dtype=torch.float32)
        self.conf = torch.tensor([item[2] for item in detections], dtype=torch.float32)
        ids = [item[3] for item in detections]
        self.id = None if all(item is None for item in ids) else torch.tensor(ids)


class FakeResult:
    names = {0: "person", 1: "car"}

    def __init__(self, detections):
        self.boxes = FakeBoxes(detections)

    def plot(self, line_width=2):
        return np.zeros((24, 24, 3), dtype=np.uint8)


class FakeModel:
    def __init__(self, results):
        self.results = iter(results)

    def track(self, **kwargs):
        return [next(self.results)]


class ObjectTrackerTests(unittest.TestCase):
    def test_counts_each_tracking_id_once_and_tracks_categories(self):
        model = FakeModel(
            [
                FakeResult(
                    [
                        ([1, 2, 8, 9], 0, 0.9, 10),
                        ([2, 3, 9, 10], 1, 0.8, 20),
                    ]
                ),
                FakeResult(
                    [
                        ([2, 2, 9, 9], 0, 0.85, 10),
                        ([3, 3, 10, 10], 1, 0.82, 30),
                    ]
                ),
            ]
        )
        tracker = ObjectTracker(model=model)
        frame = np.zeros((24, 24, 3), dtype=np.uint8)

        first = tracker.update(frame)
        second = tracker.update(frame)

        self.assertEqual(len(first["newly_counted"]), 2)
        self.assertEqual(len(second["newly_counted"]), 1)
        self.assertEqual(second["unique_count"], 3)
        self.assertEqual(second["unique_by_category"], {"car": 2, "person": 1})

    def test_detections_without_track_ids_are_not_unique_objects(self):
        model = FakeModel(
            [FakeResult([([1, 2, 8, 9], 0, 0.9, None)])]
        )
        tracker = ObjectTracker(model=model)

        result = tracker.update(np.zeros((24, 24, 3), dtype=np.uint8))

        self.assertEqual(len(result["detections"]), 1)
        self.assertEqual(result["unique_count"], 0)
        self.assertEqual(result["newly_counted"], [])


class AppNavigationTests(unittest.TestCase):
    def test_landing_cta_opens_image_detection(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path), default_timeout=30).run()

        next(button for button in app.button if button.label == "Start detecting").click().run()

        self.assertEqual(app.radio[0].value, "Image detection")
        self.assertEqual(len(app.exception), 0)


if __name__ == "__main__":
    unittest.main()
