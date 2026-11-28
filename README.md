# ObjectVision

ObjectVision is a Streamlit computer-vision workspace using the existing YOLO11 Nano weights at `models/yolo11n.pt`. It detects objects in images, tracks objects in video and webcam sessions with Ultralytics ByteTrack, and reports category counts and session analytics.

## Features

- Image detection with original/annotated previews, confidence, bounding boxes, category counts, and PNG export.
- Video processing with ByteTrack IDs, annotated MP4 export, and separate frame-detection and unique-object totals.
- Browser webcam detection with start/stop controls, live counts, inference time, FPS, and per-session tracking.
- Filterable object-count records and CSV export.
- Session dashboard, activity history, category distribution, and performance summaries.

## Setup on Windows

Python 3.10 or newer is recommended. From the project directory, create and activate a virtual environment, then install dependencies:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The YOLO11 Nano checkpoint is already provided at `models/yolo11n.pt`. If it is missing, Ultralytics will attempt to download the matching `yolo11n.pt` checkpoint when the model is first loaded.

## Launch

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit. Webcam access requires browser permission; use localhost during development, or HTTPS when hosting the app remotely.

## Tests

```powershell
python -m unittest discover -s tests -v
```

## Counting definitions

- **Image instances:** Each detected box in a processed image is counted once.
- **Frame detections:** The sum of detections across all processed video or webcam frames. One physical object can contribute many frame detections.
- **Unique tracked objects:** The number of distinct ByteTrack IDs observed during one video or webcam session. Each ID is counted only once within that session.

Tracking IDs may be reassigned after occlusion or scene changes. Unique tracked counts are per-session tracker estimates, not persistent identity across separate runs. Analytics are stored in the active Streamlit session and can be cleared from the Analytics page.

## Project structure

- `app.py` — Streamlit interface, media workflows, session history, counting, and analytics.
- `detector.py` — YOLO inference and isolated ByteTrack session implementation.
- `models/yolo11n.pt` — Existing YOLO11 Nano weights.
- `outputs/` — Generated annotated video files and the pre-change source backup.
