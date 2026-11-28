from collections import Counter
from datetime import datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any, Dict, List
from uuid import uuid4

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image
from streamlit_webrtc import VideoProcessorBase

from detector import ObjectTracker, detect, load_model, model_device

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SUPPORTED_IMAGE_TYPES = ("jpg", "jpeg", "png", "bmp", "webp")
SUPPORTED_VIDEO_TYPES = ("mp4", "avi", "mov", "mkv", "webm")
NAV_ITEMS = (
    "Landing",
    "Dashboard",
    "Image detection",
    "Video detection",
    "Live webcam",
    "Object counting",
    "Analytics",
    "About",
)
TRACKING_MODES = {"Video", "Webcam"}

st.set_page_config(
    page_title="ObjectVision | Computer vision",
    page_icon=":material/center_focus_strong:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root { color-scheme: dark; }
    html, body, [class*="css"] {
        font-family: Inter, "Segoe UI", sans-serif;
    }
    .stApp { background: #101311; color: #eef1ed; }
    [data-testid="stHeader"] { background: rgba(16, 19, 17, .92); }
    [data-testid="stSidebar"] {
        background: #151916;
        border-right: 1px solid #29302b;
    }
    [data-testid="stSidebar"] * { color: #e8ece8; }
    .block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 4rem; }
    h1, h2, h3, h4 { color: #f3f5f2; letter-spacing: -.025em; }
    .stMarkdown p, .stMarkdown li { color: #c1c9c2; }
    [data-testid="stMetric"] {
        background: #171c19;
        border: 1px solid #2a322c;
        border-radius: 12px;
        padding: 18px 20px;
    }
    [data-testid="stMetricLabel"] { color: #a7b0a9; }
    [data-testid="stMetricValue"] { color: #f3f5f2; }
    [data-testid="stMetricDelta"] { color: #93c9a5; }
    [data-testid="stFileUploader"] {
        background: #171c19;
        border: 1px dashed #49564a;
        border-radius: 12px;
        padding: 10px;
    }
    div.stButton > button, div.stDownloadButton > button {
        border-radius: 8px;
        border-color: #3b473e;
        transition: border-color .16s ease, background-color .16s ease;
    }
    div.stButton > button:hover, div.stDownloadButton > button:hover {
        border-color: #8bc69a;
        color: #c8f0d0;
    }
    div.stButton > button[kind="primary"] {
        background: #83b98f;
        border-color: #83b98f;
        color: #101711;
        font-weight: 650;
    }
    [data-testid="stAlert"] { border-radius: 10px; }
    .ov-eyebrow {
        color: #9dc9a5; font-size: 12px; font-weight: 700;
        letter-spacing: .14em; text-transform: uppercase;
    }
    .ov-title {
        color: #f4f6f3; font-size: clamp(2rem, 4vw, 3.2rem);
        line-height: 1.08; font-weight: 720; letter-spacing: -.045em;
        margin: .25rem 0 .65rem;
    }
    .ov-subtitle { color: #aeb8b0; font-size: 1.02rem; margin-bottom: 1.5rem; }
    .ov-hero {
        background: #171c19; border: 1px solid #2d352f; border-radius: 18px;
        padding: clamp(1.5rem, 5vw, 4.5rem); margin: .6rem 0 1.4rem;
    }
    .ov-hero h1 {
        max-width: 760px; font-size: clamp(2.7rem, 7vw, 5.6rem);
        line-height: .99; letter-spacing: -.06em; margin: .8rem 0 1rem;
    }
    .ov-hero p { color: #b7c0b9; max-width: 640px; font-size: 1.08rem; line-height: 1.7; }
    .ov-card {
        height: 100%; background: #171c19; border: 1px solid #2a322c;
        border-radius: 12px; padding: 20px;
    }
    .ov-card-title { color: #f0f3ef; font-size: 1rem; font-weight: 650; margin-bottom: 8px; }
    .ov-card-copy { color: #aeb8b0; font-size: .92rem; line-height: 1.6; }
    .ov-footer { color: #818b83; font-size: .85rem; padding-top: 2rem; }
    hr { border-color: #29312b; }
    @media (max-width: 720px) {
        .block-container { padding: 1.1rem 1rem 2.5rem; }
        .ov-hero { padding: 1.5rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def initialize_state() -> None:
    defaults = {
        "history": [],
        "object_records": [],
        "image_result": None,
        "video_result": None,
        "webcam_active": False,
        "webcam_key": f"objectvision-webcam-{uuid4().hex}",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def read_uploaded_image(content: bytes) -> np.ndarray:
    return np.array(Image.open(BytesIO(content)).convert("RGB"))


def encode_image_png(image: np.ndarray) -> bytes:
    success, encoded = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if not success:
        raise RuntimeError("Could not encode the annotated image.")
    return encoded.tobytes()


def category_counts(records: List[Dict[str, Any]]) -> Dict[str, int]:
    return dict(sorted(Counter(item["name"] for item in records).items()))


def detections_table(detections: List[Dict[str, Any]]) -> pd.DataFrame:
    columns = ["Object", "Confidence", "Tracking ID", "Bounding box"]
    if not detections:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(
        [
            {
                "Object": item["name"],
                "Confidence": round(item["confidence"] * 100, 1),
                "Tracking ID": item.get("track_id"),
                "Bounding box": ", ".join(str(value) for value in item["box"]),
            }
            for item in detections
        ],
        columns=columns,
    )


def record_session(
    source: str,
    mode: str,
    *,
    image_instances: int = 0,
    frame_detections: int = 0,
    unique_records: List[Dict[str, Any]] | None = None,
    image_records: List[Dict[str, Any]] | None = None,
    inference_ms: float = 0.0,
    fps: float = 0.0,
) -> None:
    unique_records = unique_records or []
    image_records = image_records or []
    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
    counted_records = []

    for item in image_records:
        counted_records.append(
            {
                "timestamp": timestamp,
                "source": source,
                "mode": mode,
                "object_type": "Image instance",
                "name": item["name"],
                "confidence": item["confidence"],
                "track_id": None,
                "box": ", ".join(str(value) for value in item["box"]),
            }
        )
    for item in unique_records:
        counted_records.append(
            {
                "timestamp": timestamp,
                "source": source,
                "mode": mode,
                "object_type": "Unique tracked object",
                "name": item["name"],
                "confidence": item["confidence"],
                "track_id": item["track_id"],
                "box": ", ".join(str(value) for value in item["box"]),
            }
        )

    st.session_state.object_records.extend(counted_records)
    st.session_state.history.append(
        {
            "timestamp": timestamp,
            "source": source,
            "mode": mode,
            "image_instances": image_instances,
            "frame_detections": frame_detections,
            "unique_objects": len(unique_records),
            "counted_objects": image_instances + len(unique_records),
            "inference_ms": inference_ms,
            "fps": fps,
        }
    )


def prepare_video_writer(
    output_path: str,
    frame_width: int,
    frame_height: int,
    fps: float,
) -> cv2.VideoWriter:
    fps = max(1.0, min(float(fps), 60.0))
    for codec in ("mp4v", "avc1", "XVID"):
        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*codec),
            fps,
            (frame_width, frame_height),
        )
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError("This system could not create a supported video writer.")


def process_video(
    content: bytes,
    source_name: str,
    confidence: float,
    iou: float,
    progress,
    status,
) -> Dict[str, Any]:
    file_id = uuid4().hex
    suffix = Path(source_name).suffix.lower()
    input_path = OUTPUT_DIR / f"input_{file_id}{suffix}"
    output_path = OUTPUT_DIR / f"objectvision_{file_id}.mp4"
    input_path.write_bytes(content)
    capture = None
    writer = None

    try:
        capture = cv2.VideoCapture(str(input_path))
        if not capture.isOpened():
            raise ValueError("The uploaded video could not be opened.")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            fps = 24.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        expected_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if width <= 0 or height <= 0:
            raise ValueError("The uploaded video has invalid frame dimensions.")

        writer = prepare_video_writer(str(output_path), width, height, fps)
        tracker = ObjectTracker(confidence=confidence, iou=iou, imgsz=480)
        frame_number = 0
        frame_detections = 0
        inference_times = []

        while True:
            success, frame = capture.read()
            if not success:
                break
            frame_number += 1
            result = tracker.update(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frame_detections += len(result["detections"])
            inference_times.append(result["inference_ms"])
            writer.write(cv2.cvtColor(result["annotated"], cv2.COLOR_RGB2BGR))

            if expected_frames > 0:
                progress.progress(min(frame_number / expected_frames, 1.0))
            status.text(
                f"Frame {frame_number:,} · {len(result['detections'])} detections "
                f"· {result['unique_count']} unique objects"
            )

        if frame_number == 0:
            raise ValueError("No readable frames were found in the uploaded video.")
        writer.release()
        writer = None
        return {
            "output_path": str(output_path),
            "frames": frame_number,
            "frame_detections": frame_detections,
            "unique_records": tracker.unique_records,
            "categories": tracker.unique_by_category(),
            "inference_ms": float(np.mean(inference_times)) if inference_times else 0.0,
            "fps": fps,
        }
    except (OSError, RuntimeError, ValueError, cv2.error):
        if output_path.exists():
            output_path.unlink()
        raise
    finally:
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.release()
        if input_path.exists():
            input_path.unlink()


class WebcamDetectionProcessor(VideoProcessorBase):
    def __init__(self, confidence: float, iou: float) -> None:
        self.tracker = ObjectTracker(confidence=confidence, iou=iou, imgsz=480)
        self._lock = Lock()
        self._tracker_lock = Lock()
        self._last_frame_time = None
        self._fps = 0.0
        self._frame_count = 0
        self._frame_detections = 0
        self._inference_ms = 0.0
        self._latest_detections = []

    def recv(self, frame):
        import av

        image_bgr = frame.to_ndarray(format="bgr24")
        with self._tracker_lock:
            result = self.tracker.update(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        annotated = cv2.cvtColor(result["annotated"], cv2.COLOR_RGB2BGR)

        now = perf_counter()
        with self._lock:
            if self._last_frame_time is not None:
                instant_fps = 1.0 / max(now - self._last_frame_time, 1e-6)
                self._fps = instant_fps if not self._fps else self._fps * 0.8 + instant_fps * 0.2
            self._last_frame_time = now
            self._frame_count += 1
            self._frame_detections += len(result["detections"])
            self._inference_ms = result["inference_ms"]
            self._latest_detections = result["detections"]
            fps = self._fps
            object_count = len(self._latest_detections)

        overlay = f"{fps:.1f} FPS  |  {object_count} in frame  |  {result['unique_count']} unique"
        cv2.rectangle(annotated, (10, 10), (480, 45), (24, 34, 30), -1)
        cv2.putText(
            annotated,
            overlay,
            (20, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (140, 220, 160),
            2,
            cv2.LINE_AA,
        )
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    def get_stats(self) -> Dict[str, Any]:
        with self._tracker_lock:
            unique_objects = len(self.tracker.counted_ids)
            categories = self.tracker.unique_by_category()
            records = self.tracker.unique_records
            with self._lock:
                return {
                    "fps": self._fps,
                    "frames": self._frame_count,
                    "frame_detections": self._frame_detections,
                    "inference_ms": self._inference_ms,
                    "objects": len(self._latest_detections),
                    "unique_objects": unique_objects,
                    "categories": categories,
                    "detections": list(self._latest_detections),
                    "records": records,
                }


def page_title(eyebrow: str, heading: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="ov-eyebrow">{eyebrow}</div>'
        f'<div class="ov-title">{heading}</div>'
        f'<div class="ov-subtitle">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def navigate_to(page_name: str) -> None:
    st.session_state.navigation = page_name


def metric_row(items: List[tuple]) -> None:
    with st.container(horizontal=True):
        for label, value, help_text in items:
            st.metric(label, value, help=help_text, border=True)


def chart_layout(fig) -> None:
    fig.update_layout(
        plot_bgcolor="#171c19",
        paper_bgcolor="#171c19",
        font_color="#dce3dc",
        xaxis_gridcolor="#2a322c",
        yaxis_gridcolor="#2a322c",
        margin=dict(l=20, r=20, t=30, b=20),
        colorway=["#8bc69a", "#70a985", "#5a8769", "#a9c8a9"],
    )


initialize_state()

with st.sidebar:
    st.markdown("## :material/center_focus_strong: ObjectVision")
    st.caption("Computer vision workspace")
    page = st.radio(
        "Navigation",
        NAV_ITEMS,
        label_visibility="collapsed",
        key="navigation",
    )
    st.divider()
    st.markdown("**Inference settings**")
    confidence = st.slider("Confidence threshold", 0.10, 0.80, 0.25, 0.05)
    iou = st.slider("IoU threshold", 0.20, 0.90, 0.45, 0.05)
    st.caption(f"YOLO11 Nano · {model_device().upper()}")


if page == "Landing":
    st.markdown(
        """
        <section class="ov-hero">
            <div class="ov-eyebrow">ObjectVision · Computer vision workspace</div>
            <h1>See More.<br>Detect Smarter.</h1>
            <p>Turn images and video into clear, actionable object counts. Run YOLO11 Nano
            detection, follow unique objects with ByteTrack, and explore every session in one
            focused workspace.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    st.button(
        "Start detecting",
        type="primary",
        icon=":material/arrow_forward:",
        on_click=navigate_to,
        args=("Image detection",),
    )

    st.markdown("### One workspace, three ways to inspect")
    feature_columns = st.columns(3)
    features = [
        ("Image detection", "Inspect a still image, review confidence scores, and export an annotated result."),
        ("Video tracking", "Process clips frame by frame and count each ByteTrack ID once."),
        ("Live camera", "Run real-time detection in your browser with per-frame and unique counts."),
    ]
    for column, (heading, description) in zip(feature_columns, features):
        with column:
            st.markdown(
                f'<div class="ov-card"><div class="ov-card-title">{heading}</div>'
                f'<div class="ov-card-copy">{description}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("### Built on a practical vision stack")
    st.caption("YOLO11 Nano · Ultralytics · ByteTrack · PyTorch · OpenCV · Streamlit")
    st.markdown(
        '<div class="ov-footer">ObjectVision · Local inference with your existing YOLO11 model</div>',
        unsafe_allow_html=True,
    )

elif page == "Dashboard":
    page_title("Workspace", "Detection dashboard", "A live summary of the work in this browser session.")
    history = st.session_state.history
    records = st.session_state.object_records
    total_counted = sum(item["counted_objects"] for item in history)
    unique_total = sum(item["unique_objects"] for item in history)
    image_total = sum(item["image_instances"] for item in history)
    class_totals = category_counts(records)
    most_common = max(class_totals, key=class_totals.get) if class_totals else "—"
    current_mode = history[-1]["mode"] if history else "No detection yet"

    metric_row(
        [
            ("Objects counted", f"{total_counted:,}", "Image instances plus unique video/webcam tracks"),
            ("Unique tracked", f"{unique_total:,}", "Unique ByteTrack IDs recorded in this session"),
            ("Image instances", f"{image_total:,}", "Detected instances from image runs"),
            ("Most common category", most_common, "Based on counted image instances and unique tracks"),
        ]
    )

    left, right = st.columns([1.35, 1])
    with left:
        st.subheader("Recent activity")
        if history:
            recent = pd.DataFrame(history[-8:][::-1])
            recent = recent[
                [
                    "timestamp",
                    "source",
                    "mode",
                    "image_instances",
                    "frame_detections",
                    "unique_objects",
                ]
            ].rename(
                columns={
                    "timestamp": "Time",
                    "source": "Input",
                    "mode": "Mode",
                    "image_instances": "Image instances",
                    "frame_detections": "Frame detections",
                    "unique_objects": "Unique objects",
                }
            )
            st.dataframe(recent, width="stretch", hide_index=True, alt="Recent detection activity")
        else:
            st.info("No activity yet. Start an image, video, or webcam session to populate this dashboard.")
    with right:
        st.subheader("Session at a glance")
        st.markdown(
            f'<div class="ov-card"><div class="ov-card-title">Latest detection mode</div>'
            f'<div class="ov-card-copy">{current_mode}</div><br>'
            f'<div class="ov-card-title">Detection model</div>'
            f'<div class="ov-card-copy">YOLO11 Nano · {model_device().upper()}</div><br>'
            f'<div class="ov-card-title">Tracked sessions</div>'
            f'<div class="ov-card-copy">ByteTrack IDs are counted once per video or webcam session.</div></div>',
            unsafe_allow_html=True,
        )

    if records:
        st.subheader("Counted categories")
        category_df = pd.DataFrame(
            [{"Category": name, "Count": count} for name, count in class_totals.items()]
        )
        st.bar_chart(category_df, x="Category", y="Count", color="#8bc69a", alt="Counted objects by category")

elif page == "Image detection":
    page_title("Detection mode", "Image detection", "Run YOLO11 on a still image and inspect every instance.")
    uploaded = st.file_uploader("Choose an image", type=list(SUPPORTED_IMAGE_TYPES), key="image_upload")

    if uploaded is None:
        st.info("Choose a JPG, JPEG, PNG, BMP, or WebP image to begin.")
    else:
        content = uploaded.getvalue()
        image_fingerprint = sha256(content).hexdigest()
        if st.button("Run image detection", type="primary", icon=":material/search:"):
            try:
                image = read_uploaded_image(content)
                with st.spinner("Running YOLO11 Nano..."):
                    result = detect(image, confidence, iou)
                detections = result["detections"]
                st.session_state.image_result = {
                    "fingerprint": image_fingerprint,
                    "image": image,
                    "annotated": result["annotated"],
                    "detections": detections,
                    "inference_ms": result["inference_ms"],
                }
                record_session(
                    uploaded.name,
                    "Image",
                    image_instances=len(detections),
                    image_records=detections,
                    inference_ms=result["inference_ms"],
                )
            except (OSError, RuntimeError, ValueError, cv2.error) as exc:
                st.error(f"Image detection could not be completed: {exc}")

        result = st.session_state.image_result
        if result and result["fingerprint"] == image_fingerprint:
            original_col, result_col = st.columns(2)
            with original_col:
                st.markdown("**Original image**")
                st.image(result["image"], width="stretch", alt="Uploaded original image")
            with result_col:
                st.markdown("**YOLO11 detection result**")
                st.image(result["annotated"], width="stretch", alt="Image annotated with detected objects")

            detections = result["detections"]
            summary_counts = category_counts(detections)
            metric_row(
                [
                    ("Image instances", len(detections), "Each detected box is counted once for this image"),
                    ("Categories", len(summary_counts), "Distinct object classes in the image"),
                    ("Inference time", f"{result['inference_ms']:.1f} ms", "Model prediction duration"),
                ]
            )
            st.download_button(
                "Download annotated image",
                data=encode_image_png(result["annotated"]),
                file_name=f"objectvision_{Path(uploaded.name).stem}.png",
                mime="image/png",
                icon=":material/download:",
            )
            if detections:
                st.subheader("Detected instances")
                st.dataframe(
                    detections_table(detections),
                    width="stretch",
                    hide_index=True,
                    alt="Detected image instances, confidence, and bounding boxes",
                )
                st.dataframe(
                    pd.DataFrame(
                        [{"Category": name, "Count": count} for name, count in summary_counts.items()]
                    ),
                    width="stretch",
                    hide_index=True,
                    alt="Image detections grouped by category",
                )
            else:
                st.info("No objects met the selected confidence threshold.")

elif page == "Video detection":
    page_title("Detection mode", "Video detection", "Track objects across frames and count each persistent ID once.")
    st.caption("Frame detections are repeated observations. They are reported separately from unique tracked objects.")
    uploaded = st.file_uploader("Choose a video", type=list(SUPPORTED_VIDEO_TYPES), key="video_upload")

    if uploaded is None:
        st.info("Choose an MP4, AVI, MOV, MKV, or WebM video to begin.")
    else:
        content = uploaded.getvalue()
        video_fingerprint = sha256(content).hexdigest()
        if st.button("Process video", type="primary", icon=":material/movie:"):
            progress = st.progress(0)
            status = st.empty()
            try:
                with st.spinner("Loading ByteTrack and processing frames..."):
                    video_result = process_video(content, uploaded.name, confidence, iou, progress, status)
                st.session_state.video_result = {
                    "fingerprint": video_fingerprint,
                    **video_result,
                }
                record_session(
                    uploaded.name,
                    "Video",
                    frame_detections=video_result["frame_detections"],
                    unique_records=video_result["unique_records"],
                    inference_ms=video_result["inference_ms"],
                    fps=video_result["fps"],
                )
                st.success("Video processing completed.")
            except (OSError, RuntimeError, ValueError, cv2.error) as exc:
                st.error(f"Video processing could not be completed: {exc}")

        result = st.session_state.video_result
        if result and result["fingerprint"] == video_fingerprint:
            metric_row(
                [
                    ("Frames processed", f"{result['frames']:,}", "Frames written to the annotated video"),
                    ("Frame detections", f"{result['frame_detections']:,}", "Detection instances across every frame"),
                    ("Unique objects", f"{len(result['unique_records']):,}", "Distinct ByteTrack IDs counted once"),
                    ("Average inference", f"{result['inference_ms']:.1f} ms", f"Source video: {result['fps']:.1f} FPS"),
                ]
            )
            st.video(
                result["output_path"],
                format="video/mp4",
                alt="Video annotated with YOLO detections and ByteTrack IDs",
            )
            output_path = Path(result["output_path"])
            if output_path.is_file():
                st.download_button(
                    "Download processed video",
                    data=output_path.read_bytes(),
                    file_name=output_path.name,
                    mime="video/mp4",
                    icon=":material/download:",
                )
            if result["categories"]:
                st.subheader("Unique objects by category")
                st.dataframe(
                    pd.DataFrame(
                        [{"Category": name, "Unique objects": count}
                         for name, count in result["categories"].items()]
                    ),
                    width="stretch",
                    hide_index=True,
                    alt="Video unique tracked objects by category",
                )
            else:
                st.info("No tracked objects met the selected confidence threshold.")

elif page == "Live webcam":
    page_title("Detection mode", "Live webcam", "Browser-based real-time detection with per-frame and unique counts.")
    st.caption("Camera access is requested by your browser. The app needs localhost or HTTPS for camera permissions.")

    from streamlit_webrtc import WebRtcMode, webrtc_streamer

    try:
        ctx = webrtc_streamer(
            key=st.session_state.webcam_key,
            mode=WebRtcMode.SENDRECV,
            rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
            media_stream_constraints={"video": True, "audio": False},
            desired_playing_state=st.session_state.webcam_active,
            media_toggle_controls=False,
            video_processor_factory=lambda: WebcamDetectionProcessor(confidence, iou),
            async_processing=True,
        )
    except (AttributeError, OSError, RuntimeError, ValueError) as exc:
        st.error(f"Could not initialize webcam streaming: {exc}")
        st.info("Check camera permission and open the app on localhost or HTTPS.")
    else:
        @st.fragment(run_every="1s")
        def show_webcam_stats():
            processor = ctx.video_processor
            stats = processor.get_stats() if processor is not None else {
                "fps": 0.0,
                "frames": 0,
                "frame_detections": 0,
                "inference_ms": 0.0,
                "objects": 0,
                "unique_objects": 0,
                "categories": {},
                "detections": [],
                "records": [],
            }
            metric_row(
                [
                    ("Live FPS", f"{stats['fps']:.1f}", "Smoothed frame rate"),
                    ("Objects in frame", stats["objects"], "Current frame detections"),
                    ("Unique tracked", stats["unique_objects"], "ByteTrack IDs seen in this camera session"),
                    ("Inference time", f"{stats['inference_ms']:.1f} ms", "Latest model inference"),
                ]
            )
            st.caption(
                f"{stats['frames']:,} frames · {stats['frame_detections']:,} total frame detections"
            )
            if ctx.state.playing and stats["frames"] > 0:
                st.success("Camera connected. Tracking is running.")
            elif st.session_state.webcam_active:
                st.warning("Waiting for camera permission or incoming frames. Allow camera access and retry if needed.")
            else:
                st.info("Select Start camera to begin.")

        show_webcam_stats()
        start_col, stop_col, _ = st.columns([1, 1, 4])
        if start_col.button(
            "Start camera",
            type="primary",
            disabled=st.session_state.webcam_active,
            icon=":material/videocam:",
        ):
            try:
                with st.spinner("Loading YOLO11 Nano and ByteTrack..."):
                    load_model()
                st.session_state.webcam_key = f"objectvision-webcam-{uuid4().hex}"
                st.session_state.webcam_active = True
                st.rerun()
            except (OSError, RuntimeError, ValueError) as exc:
                st.error(f"Could not load the YOLO model: {exc}")

        if stop_col.button(
            "Stop camera",
            disabled=not st.session_state.webcam_active,
            icon=":material/stop:",
        ):
            processor = ctx.video_processor
            if processor is not None:
                stats = processor.get_stats()
                if stats["frames"]:
                    record_session(
                        "Live webcam",
                        "Webcam",
                        frame_detections=stats["frame_detections"],
                        unique_records=stats["records"],
                        inference_ms=stats["inference_ms"],
                        fps=stats["fps"],
                    )
            st.session_state.webcam_active = False
            st.rerun()

elif page == "Object counting":
    page_title("Counting", "Object counts", "Filter counted instances and export image or tracked-object records.")
    records = st.session_state.object_records
    if not records:
        st.info("Run image, video, or webcam detection to create count records.")
    else:
        categories = sorted({item["name"] for item in records})
        filter_col, category_col = st.columns(2)
        with filter_col:
            selected_modes = st.multiselect(
                "Detection mode",
                ["Image", "Video", "Webcam"],
                default=["Image", "Video", "Webcam"],
            )
        with category_col:
            selected_categories = st.multiselect(
                "Categories",
                categories,
                default=categories,
            )
        filtered = [
            item for item in records
            if item["mode"] in selected_modes and item["name"] in selected_categories
        ]
        filtered_history = [
            item for item in st.session_state.history
            if item["mode"] in selected_modes
        ]
        image_count = sum(item["object_type"] == "Image instance" for item in filtered)
        unique_count = sum(item["object_type"] == "Unique tracked object" for item in filtered)
        frame_detections = sum(item["frame_detections"] for item in filtered_history)
        metric_row(
            [
                ("Image instances", image_count, "Each instance in each processed image counted once"),
                ("Unique tracked objects", unique_count, "Distinct IDs across each video/webcam session"),
                ("Frame detections", f"{frame_detections:,}", "Repeated observations, not unique objects"),
            ]
        )
        csv_data = pd.DataFrame(filtered).to_csv(index=False).encode("utf-8")
        st.download_button(
            "Export filtered counts as CSV",
            data=csv_data,
            file_name="objectvision_counts.csv",
            mime="text/csv",
            icon=":material/download:",
        )
        if filtered:
            st.dataframe(
                pd.DataFrame(filtered),
                width="stretch",
                hide_index=True,
                alt="Filtered image instances and unique tracked-object counts",
            )
            counts_df = pd.DataFrame(
                [{"Category": name, "Count": count} for name, count in category_counts(filtered).items()]
            )
            st.bar_chart(counts_df, x="Category", y="Count", color="#8bc69a", alt="Filtered count by category")
        else:
            st.info("No count records match the selected filters. Adjust the filters to see results.")

elif page == "Analytics":
    page_title("Workspace", "Detection analytics", "Session history, class distribution, and measured model performance.")
    history = st.session_state.history
    records = st.session_state.object_records
    if not history:
        st.info("Run image, video, or webcam detection to populate analytics.")
    else:
        total_frame_detections = sum(item["frame_detections"] for item in history)
        total_counted = sum(item["counted_objects"] for item in history)
        tracked_sessions = [item for item in history if item["mode"] in TRACKING_MODES]
        measured_fps = [item["fps"] for item in tracked_sessions if item["fps"] > 0]
        measured_inference = [item["inference_ms"] for item in history if item["inference_ms"] > 0]
        metric_row(
            [
                ("Detection sessions", len(history), "Completed image, video, and webcam runs"),
                ("Counted objects", f"{total_counted:,}", "Image instances plus unique tracked objects"),
                ("Frame detections", f"{total_frame_detections:,}", "Repeated video/webcam frame observations"),
                ("Mean inference", f"{np.mean(measured_inference):.1f} ms" if measured_inference else "—", "Recorded model inference time"),
            ]
        )

        chart_col, distribution_col = st.columns(2)
        with chart_col:
            st.subheader("Session activity")
            activity = pd.DataFrame(history).reset_index(drop=True)
            activity["Run"] = np.arange(1, len(activity) + 1)
            activity = activity.rename(
                columns={
                    "frame_detections": "Frame detections",
                    "counted_objects": "Counted objects",
                }
            )
            fig = px.bar(
                activity,
                x="Run",
                y=["Frame detections", "Counted objects"],
                barmode="group",
                hover_data=["source", "mode", "timestamp"],
            )
            chart_layout(fig)
            st.plotly_chart(fig, width="stretch", alt="Frame detections and counted objects by session")
        with distribution_col:
            st.subheader("Category distribution")
            if records:
                distribution = pd.DataFrame(
                    [{"Category": name, "Count": count}
                     for name, count in category_counts(records).items()]
                )
                fig = px.pie(distribution, names="Category", values="Count", hole=0.62)
                chart_layout(fig)
                st.plotly_chart(fig, width="stretch", alt="Distribution of counted objects by category")
            else:
                st.caption("No object instances have been recorded yet.")

        st.subheader("Most frequently counted")
        counts = category_counts(records)
        if counts:
            most_common = max(counts, key=counts.get)
            st.markdown(f"**{most_common}** · {counts[most_common]:,} counted instances")
        if measured_fps:
            st.caption(f"Average tracking FPS: {np.mean(measured_fps):.1f}")

        st.subheader("Detection history")
        history_df = pd.DataFrame(history).rename(
            columns={
                "timestamp": "Time",
                "source": "Input",
                "mode": "Mode",
                "image_instances": "Image instances",
                "frame_detections": "Frame detections",
                "unique_objects": "Unique tracked objects",
                "counted_objects": "Counted objects",
                "inference_ms": "Inference (ms)",
                "fps": "FPS",
            }
        )
        st.dataframe(history_df, width="stretch", hide_index=True, alt="Detection and tracking session history")
        if st.button("Clear session history", icon=":material/delete:"):
            st.session_state.history = []
            st.session_state.object_records = []
            st.session_state.image_result = None
            st.session_state.video_result = None
            st.rerun()

elif page == "About":
    page_title("About", "Computer vision, made measurable", "What ObjectVision detects, tracks, and counts.")
    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.subheader("What ObjectVision does")
            st.write(
                "ObjectVision runs the existing YOLO11 Nano model against uploaded images, "
                "video clips, and browser webcam frames. Predictions include bounding boxes, "
                "class labels, and confidence scores."
        )
        with st.container(border=True):
            st.subheader("Detection and tracking")
            st.write(
                "Detection identifies objects independently in each frame. Tracking associates "
                "detections over time. Consequently, frame detections can repeat the same object; "
                "they are never presented as a unique-object total."
            )
    with col2:
        with st.container(border=True):
            st.subheader("How ByteTrack helps")
            st.write(
                "ByteTrack associates candidate detections between adjacent frames and assigns "
                "track IDs. ObjectVision keeps a set of IDs for each video or webcam session and "
                "increments unique counts only when an ID is first seen."
            )
        with st.container(border=True):
            st.subheader("Technology")
            st.write(
                "Python · Streamlit · Ultralytics YOLO11 Nano · ByteTrack · PyTorch · OpenCV · "
                "NumPy · Pandas · Plotly · Streamlit-WebRTC"
            )

    st.subheader("Model and usage notes")
    st.markdown(
        """
        - The bundled `models/yolo11n.pt` weights are used for inference; no custom training is claimed.
        - Image counts represent detections in one image. Video and webcam unique counts represent
          tracker IDs within that single session.
        - Tracking IDs can change after long occlusions or scene cuts, and the same physical object
          can therefore receive a new ID. Counts are tracker-based estimates, not global identity.
        - Webcam access depends on browser permission and a working WebRTC connection. Use localhost
          or HTTPS outside a local development environment.
        - Analytics are held in the current Streamlit browser session and are cleared with the
          **Clear session history** action.
        """
    )
    st.markdown(
        '<div class="ov-footer">ObjectVision · Built for practical object detection and counting</div>',
        unsafe_allow_html=True,
    )
