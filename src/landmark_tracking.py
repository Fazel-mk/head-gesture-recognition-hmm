"""Track between-eyes motion with YuNet face landmarks and sparse optical flow.

The original tracker detects the eye midpoint independently in every frame, so small
detection errors look like head motion. Here YuNet supplies the face scale and the region
around the eyes, and the motion between consecutive frames is measured with pyramidal
Lucas-Kanade flow of corner points in that region (eyes, brows and nose bridge), in the
spirit of the between-eyes tracking of Kawato and Ohya that Tan and Rong cite.
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from .dataset import RESULTS, load_labels
from .feature_extraction import aligned_video_frames

PROJECT_ROOT = Path(__file__).resolve().parents[1]
YUNET_MODEL = PROJECT_ROOT / "models/face_detection_yunet_2023mar.onnx"
FLOW_DIR = RESULTS / "features_flow"
COLUMNS = ("frame", "time_s", "det_x", "det_y", "iod_px", "flow_dx", "flow_dy", "flow_points", "label")

DETECT_MAX_SIDE = 640      # YuNet input is downscaled to at most this many pixels.
MIN_SCORE = 0.6
HOLD_FRAMES = 15           # Reuse the last face region for up to 0.5 s at 30 Hz.
MIN_POINTS = 8
MAX_BACK_ERROR = 0.5       # Forward-backward consistency in pixels.
LK = dict(winSize=(15, 15), maxLevel=2)


def create_detector(cv2):
    if not YUNET_MODEL.is_file():
        raise FileNotFoundError(f"Missing YuNet model at {YUNET_MODEL}")
    return cv2.FaceDetectorYN.create(str(YUNET_MODEL), "", (320, 320), MIN_SCORE)


def detect_eyes(cv2, detector, image):
    """Return (right_eye, left_eye) in image pixels for the most confident face."""
    import numpy as np

    height, width = image.shape[:2]
    scale = min(1.0, DETECT_MAX_SIDE / max(height, width))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
    detector.setInputSize((small.shape[1], small.shape[0]))
    _, faces = detector.detect(small)
    if faces is None or not len(faces):
        return None
    face = faces[np.argmax(faces[:, -1])]
    return face[4:6] / scale, face[6:8] / scale


def region_mask(shape, eyes):
    """Eyes, brows and nose bridge, excluding the irises so gaze shifts do not count as motion."""
    import cv2
    import numpy as np

    first, second = eyes
    middle = (first + second) / 2
    distance = float(np.linalg.norm(first - second))
    mask = np.zeros(shape, np.uint8)
    x0, x1 = int(middle[0] - distance), int(middle[0] + distance)
    y0, y1 = int(middle[1] - 0.8 * distance), int(middle[1] + 0.6 * distance)
    mask[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = 255
    for eye in eyes:
        cv2.circle(mask, (int(eye[0]), int(eye[1])), int(0.22 * distance), 0, -1)
    return mask


def flow_step(cv2, previous, current, mask):
    """Median displacement of forward-backward consistent corners, with y pointing up."""
    import numpy as np

    points = cv2.goodFeaturesToTrack(previous, 80, 0.01, 3, mask=mask)
    if points is None or len(points) < MIN_POINTS:
        return None
    forward, ok, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None, **LK)
    back, back_ok, _ = cv2.calcOpticalFlowPyrLK(current, previous, forward, None, **LK)
    error = np.linalg.norm((points - back).reshape(-1, 2), axis=1)
    keep = (ok.ravel() == 1) & (back_ok.ravel() == 1) & (error < MAX_BACK_ERROR)
    if keep.sum() < MIN_POINTS:
        return None
    dx, dy = np.median((forward - points).reshape(-1, 2)[keep], axis=0)
    return float(dx), float(-dy), int(keep.sum())


def track_frames(frames):
    """Yield one measurement per (timestamp, image) pair on the annotation timeline."""
    import cv2
    import numpy as np

    detector = create_detector(cv2)
    previous, eyes, age = None, None, None
    for timestamp, image in frames:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height = gray.shape[0]
        flow = None
        if previous is not None and eyes is not None and age <= HOLD_FRAMES:
            flow = flow_step(cv2, previous, gray, region_mask(gray.shape, eyes))
        detected = detect_eyes(cv2, detector, image)
        if detected is not None:
            eyes, age = detected, 0
        elif eyes is not None:
            # Carry the last region along with the measured motion while the detector recovers.
            shift = np.array([flow[0], -flow[1]]) if flow else np.zeros(2)
            eyes, age = tuple(eye + shift for eye in eyes), age + 1
        det_x = det_y = iod = None
        if detected is not None:
            middle = (detected[0] + detected[1]) / 2
            det_x, det_y = float(middle[0]), float(height - middle[1])
            iod = float(np.linalg.norm(detected[0] - detected[1]))
        yield timestamp, det_x, det_y, iod, flow
        previous = gray


def extract(root, recording):
    import cv2

    cv2.setNumThreads(1)
    name = recording["name"]
    path = FLOW_DIR / recording["cohort"] / f"{name}.csv"
    if path.is_file():
        return name, "existing"
    path.parent.mkdir(parents=True, exist_ok=True)
    fps, count, _, labels = load_labels(root, name)
    frames = aligned_video_frames(recording["path"], fps, count)
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        with staged.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(COLUMNS)
            written = 0
            for number, (timestamp, x, y, iod, flow) in enumerate(track_frames(frames), start=1):
                dx, dy, points = flow if flow else ("", "", 0)
                writer.writerow((number, f"{timestamp:.6f}", fmt(x), fmt(y), fmt(iod), fmt(dx), fmt(dy),
                                 points, labels.get(number, "")))
                written += 1
        if written != count:
            raise ValueError(f"{name}: wrote {written} of {count} frames")
        staged.replace(path)
    return name, "extracted"


def fmt(value):
    return "" if value is None or value == "" else f"{value:.4f}"


def read_flow_track(path):
    """Return per-frame columns as lists; missing values are None."""
    columns = {key: [] for key in COLUMNS}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            for key in COLUMNS:
                value = row[key]
                if key in ("frame", "flow_points"):
                    value = int(value)
                elif key not in ("label",):
                    value = float(value) if value != "" else None
                    if value is not None and not math.isfinite(value):
                        raise ValueError(f"Non-finite {key} in {path}")
                columns[key].append(value)
    return columns


def run_tracking(root, workers=1, cohorts=("train", "validation", "test")):
    from .exploration import verified_recordings

    recordings, _ = verified_recordings(root)
    selected = [row for row in recordings if row["cohort"] in cohorts]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(extract, root, row) for row in selected]
        for i, job in enumerate(as_completed(jobs), 1):
            name, status = job.result()
            print(f"{i}/{len(jobs)} {name}: {status}", flush=True)
