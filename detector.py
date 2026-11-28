import shutil
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import streamlit as st
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "yolo11n.pt"


@st.cache_resource(show_spinner=False)
def load_model() -> YOLO:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists():
        downloaded = YOLO("yolo11n.pt")
        downloaded_path = Path(downloaded.ckpt_path)
        if downloaded_path.resolve() != MODEL_PATH.resolve() and downloaded_path.exists():
            shutil.copy2(downloaded_path, MODEL_PATH)
    return YOLO(str(MODEL_PATH))


def model_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _detection_data(result: Any) -> List[Dict[str, Any]]:
    detections: List[Dict[str, Any]] = []
    boxes = result.boxes
    if boxes is None:
        return detections

    coordinates = boxes.xyxy.cpu().numpy()
    class_ids = boxes.cls.cpu().numpy()
    confidences = boxes.conf.cpu().numpy()
    track_ids = boxes.id
    ids = track_ids.int().cpu().tolist() if track_ids is not None else [None] * len(coordinates)

    for box, class_id, confidence, track_id in zip(
        coordinates, class_ids, confidences, ids
    ):
        detections.append(
            {
                "name": result.names[int(class_id)],
                "confidence": float(confidence),
                "box": [int(value) for value in box],
                "track_id": int(track_id) if track_id is not None else None,
            }
        )
    return detections


def detect(
    image: np.ndarray,
    confidence: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
) -> Dict[str, Any]:
    model = load_model()
    started = perf_counter()
    results = model.predict(
        source=image,
        conf=confidence,
        iou=iou,
        imgsz=imgsz,
        device=model_device(),
        verbose=False,
    )
    result = results[0]
    annotated = result.plot(line_width=2)
    return {
        "annotated": cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
        "detections": _detection_data(result),
        "inference_ms": (perf_counter() - started) * 1000,
    }


class ObjectTracker:
    """Owns an isolated ByteTrack state for one video or webcam session."""

    def __init__(
        self,
        confidence: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 480,
        model: Optional[Any] = None,
    ) -> None:
        self.confidence = confidence
        self.iou = iou
        self.imgsz = imgsz
        if model is None:
            if not MODEL_PATH.exists():
                load_model()
            model = YOLO(str(MODEL_PATH))
        self.model = model
        self.counted_ids = set()
        self._unique_records: List[Dict[str, Any]] = []

    @property
    def unique_records(self) -> List[Dict[str, Any]]:
        return list(self._unique_records)

    def update(self, image: np.ndarray) -> Dict[str, Any]:
        started = perf_counter()
        results = self.model.track(
            source=image,
            conf=self.confidence,
            iou=self.iou,
            imgsz=self.imgsz,
            device=model_device(),
            tracker="bytetrack.yaml",
            persist=True,
            verbose=False,
        )
        result = results[0]
        detections = _detection_data(result)
        newly_counted = []

        for detection in detections:
            track_id = detection["track_id"]
            if track_id is None or track_id in self.counted_ids:
                continue
            self.counted_ids.add(track_id)
            tracked_object = dict(detection)
            self._unique_records.append(tracked_object)
            newly_counted.append(tracked_object)

        annotated = result.plot(line_width=2)
        return {
            "annotated": cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
            "detections": detections,
            "newly_counted": newly_counted,
            "unique_count": len(self.counted_ids),
            "unique_by_category": self.unique_by_category(),
            "inference_ms": (perf_counter() - started) * 1000,
        }

    def unique_by_category(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for detection in self._unique_records:
            name = detection["name"]
            counts[name] = counts.get(name, 0) + 1
        return dict(sorted(counts.items()))
