"""Decode video frames and find the midpoint between the eyes."""

import csv
from dataclasses import dataclass
from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .observations import FPS, OBSERVATIONS


@dataclass(frozen=True)
class Frame:
    timestamp: float
    x: float | None
    y: float | None


def frame_stride(source_rate, target_rate):
    if source_rate == target_rate:
        return 1
    if source_rate == 60 and target_rate == 30:
        return 2
    raise ValueError(f"Unsupported frame-rate conversion: {source_rate} to {target_rate}.")


def aligned_video_frames(video, fps, frame_count):
    """Yield the image at each annotation tick without writing or resampling a video."""
    import cv2

    if not video.is_file():
        raise FileNotFoundError(video)
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames", "-show_streams",
        "-show_entries", "stream=avg_frame_rate:stream_side_data=rotation:frame=best_effort_timestamp_time",
        "-of", "json", str(video),
    ]))
    stream = probe["streams"][0]
    if any(item.get("rotation", 0) != 0 for item in stream.get("side_data_list", [])):
        raise ValueError("The pilot tracker requires an upright video.")
    timestamps = [float(frame["best_effort_timestamp_time"]) for frame in probe["frames"]]
    source_rate = Fraction(stream["avg_frame_rate"])
    stride = frame_stride(source_rate, fps)
    if len(range(0, len(timestamps), stride)) != frame_count:
        raise ValueError(f"Video does not cover the expected {frame_count} frames at {fps:g} fps.")
    for index, timestamp in enumerate(timestamps):
        if not math.isclose(timestamp, index / float(source_rate), abs_tol=0.001):
            raise ValueError(f"Decoded frame {index + 1} does not match the source timeline.")
    capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    if not capture.isOpened():
        raise ValueError("OpenCV could not open the pilot recording.")
    try:
        for index, timestamp in enumerate(timestamps):
            if not capture.grab():
                raise ValueError(f"OpenCV stopped at source frame {index + 1}.")
            if index % stride == 0:
                ok, image = capture.retrieve()
                if not ok:
                    raise ValueError(f"Could not read source frame {index + 1}.")
                yield timestamp, image
        if capture.grab():
            raise ValueError("OpenCV decoded more frames than the source timeline contains.")
    finally:
        capture.release()


def load_cascades(cv2):
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml")
    if face_cascade.empty() or eye_cascade.empty():
        raise ValueError("OpenCV could not load its bundled face and eye detectors.")
    return face_cascade, eye_cascade


def track_video(video, fps, frame_count, allow_missing=False):
    import cv2

    face_cascade, eye_cascade = load_cascades(cv2)
    cv2.setNumThreads(2)
    frames = []
    for timestamp, image in aligned_video_frames(video, fps, frame_count):
        x, y = eye_midpoint(cv2, image, face_cascade, eye_cascade)
        frames.append(Frame(timestamp, x, y))
        if len(frames) % 1000 == 0:
            print(f"Processed {len(frames)} of {frame_count} frames", flush=True)
    if not allow_missing and not any(frame.x is not None for frame in frames):
        raise ValueError("No frames contained landmarks for both eyes.")
    return frames


def eye_centers(cv2, image, face_cascade, eye_cascade):
    """Return the selected left and right box centers in image coordinates."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    half_size = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    faces = face_cascade.detectMultiScale(half_size, scaleFactor=1.15, minNeighbors=5, minSize=(45, 45))
    if len(faces) != 1:
        return None
    x, y, width, height = (int(value) * 2 for value in faces[0])
    top, bottom = y + round(0.12 * height), y + round(0.60 * height)
    left, right = x + round(0.06 * width), x + round(0.94 * width)
    region = gray[top:bottom, left:right]
    minimum = max(12, round(0.12 * width))
    boxes, _, scores = eye_cascade.detectMultiScale3(
        region, scaleFactor=1.1, minNeighbors=3, minSize=(minimum, minimum), outputRejectLevels=True,
    )
    centers = [(left + ex + ew / 2, top + ey + eh / 2, score) for (ex, ey, ew, eh), score in zip(boxes, scores)]
    center_x = x + width / 2
    pairs = [
        (a, b) for a in centers for b in centers
        if a[0] < center_x < b[0]
        and 0.22 * width <= b[0] - a[0] <= 0.76 * width
        and abs(b[1] - a[1]) <= 0.16 * height
    ]
    if not pairs:
        return None
    a, b = max(pairs, key=lambda pair: pair[0][2] + pair[1][2])
    return a[:2], b[:2]


def eye_midpoint(cv2, image, face_cascade, eye_cascade):
    centers = eye_centers(cv2, image, face_cascade, eye_cascade)
    if centers is None:
        return None, None
    a, b = centers
    # OpenCV images start at the top left. Use positive y for upward motion in the plot.
    return (a[0] + b[0]) / 2, image.shape[0] - (a[1] + b[1]) / 2


def save_track(path, frames, labels):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", "time_s", "midpoint_x_px", "midpoint_y_px", "label"])
        for number, frame in enumerate(frames, start=1):
            writer.writerow([number, f"{frame.timestamp:.9f}", frame.x, frame.y, labels.get(number)])


def eye_track(video):
    # Normalize frame rate and image size so the pixel cutoff is comparable across clips.
    filters = "setpts=PTS-STARTPTS,fps=20,scale=640:480:force_original_aspect_ratio=decrease,pad=640:480:(ow-iw)/2:(oh-ih)/2,setsar=1"
    with TemporaryDirectory(prefix="prompted-gesture-") as directory:
        normalized = Path(directory) / "clip.mp4"
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(video), "-map", "0:v:0", "-vf", filters,
            "-an", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(normalized),
        ], check=True)
        count = int(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames",
            "-of", "default=noprint_wrappers=1:nokey=1", str(normalized),
        ]))
        if count <= OBSERVATIONS:
            return []
        return track_video(normalized, FPS, count, allow_missing=True)
