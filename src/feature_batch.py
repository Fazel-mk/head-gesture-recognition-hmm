"""Extract the existing OpenCV midpoint feature on the project's 20 Hz sampling grid."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from .dataset import RESULTS, load_labels, read_cached_track, track_path
from .exploration import verified_recordings
from .feature_extraction import aligned_video_frames, eye_midpoint, load_cascades
from .observations import TRACK_COLUMNS, at_twenty_fps


FEATURE_DIR = RESULTS / "features_20hz"


def measured_rows(video, fps, count, wanted):
    import cv2

    face, eyes = load_cascades(cv2)
    for number, (timestamp, image) in enumerate(aligned_video_frames(video, fps, count), 1):
        if number in wanted:
            x, y = eye_midpoint(cv2, image, face, eyes)
            yield number, timestamp, x, y


def check_feature_file(path, numbers, fps, labels, width, height):
    valid = 0
    with path.open(newline="") as handle:
        rows = csv.DictReader(handle)
        if tuple(rows.fieldnames or ()) != TRACK_COLUMNS:
            raise ValueError(f"Unexpected columns in {path}")
        for number, row in zip(numbers, rows, strict=True):
            if (int(row["frame"]) != number or row["label"] != labels.get(number, "")
                    or not math.isclose(float(row["time_s"]), (number - 1) / fps, abs_tol=0.001)):
                raise ValueError(f"Misaligned feature row in {path}, frame {number}")
            x, y = row["midpoint_x_px"], row["midpoint_y_px"]
            if x == y == "":
                continue
            if not x or not y or not (0 <= float(x) < width and 0 <= float(y) <= height):
                raise ValueError(f"Invalid midpoint in {path}, frame {number}")
            valid += 1
    return valid


def extract_recording(root, recording):
    import cv2

    cv2.setNumThreads(1)
    name = recording["name"]
    path = FEATURE_DIR / recording["cohort"] / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    fps, count, _, labels = load_labels(root, name)
    numbers = at_twenty_fps(range(1, count + 1))
    video = recording["path"]
    capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    if width <= 0 or height <= 0:
        raise ValueError(f"Could not read image dimensions for {name}")
    if path.exists():
        valid = check_feature_file(path, numbers, fps, labels, width, height)
        return name, "verified existing", valid, len(numbers)
    if track_path(name).is_file():
        track = read_cached_track(name, fps, count, labels)
        points = ((p.frame, (p.frame - 1) / fps, p.x, p.y) for p in at_twenty_fps(track))
        source = "sampled pilot cache"
    else:
        points = measured_rows(video, fps, count, set(numbers))
        source = "extracted"
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        with staged.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(TRACK_COLUMNS)
            for frame, timestamp, x, y in points:
                writer.writerow((frame, f"{timestamp:.9f}", x, y, labels.get(frame)))
        valid = check_feature_file(staged, numbers, fps, labels, width, height)
        staged.replace(path)
    return name, source, valid, len(numbers)


def run_features(root, group, workers):
    if workers < 1:
        raise ValueError("Workers must be positive.")
    groups = ("train", "validation") if group == "development" else ("test",)
    recordings, _ = verified_recordings(root)
    selected = [row for row in recordings if row["cohort"] in groups]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(extract_recording, root, row) for row in selected]
        for i, job in enumerate(as_completed(jobs), 1):
            name, source, valid, total = job.result()
            print(f"{i}/{len(jobs)} {name}: {source}, {valid}/{total} valid", flush=True)
