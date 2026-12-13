"""Read local CCDb labels, cached eye tracks, and prompted clip manifests."""

import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path

from .feature_extraction import save_track, track_video
from .hmm_model import GESTURES
from .observations import Sample


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"
RECORDING = "P1_P2_1402_C1"
CCDB_GESTURES = ("Nod", "Shake", "Tilt", "Turn", "Up_down", "Waggle")
FIELDS = ("participant", "split", "gesture", "video", "gesture_center_s")


def experiment_recordings(name):
    config = json.loads((PROJECT_ROOT / "configs/experiments.json").read_text(encoding="utf-8"))
    return config[name]


def video_index(root):
    """Prefer CCDb+ when the same recording also appears in the original release."""
    videos = {}
    for release in ("CCDb+", "CCDb-original"):
        by_id = {}
        for path in sorted((root / "data/CCDb" / release).rglob("*.mp4")):
            key = path.stem.replace("-", "_")
            if key in by_id:
                raise ValueError(f"Duplicate recording ID in {release}: {path.stem}")
            by_id[key] = path
        for key, path in by_id.items():
            videos.setdefault(key, path)
    return videos


@dataclass(frozen=True)
class Event:
    gesture: str
    first: int
    last: int


def load_labels(root, recording=RECORDING):
    hg = root / "CCDb-HG"
    metadata = json.loads((hg / "videos_metadata.json").read_text(encoding="utf-8"))
    video = next(item for item in metadata["videos"] if item["name"] == recording)
    fps = video["fps"]
    first, last, total = video["min_frame"], video["max_frame"], video["num_frames"]
    if fps != 30 or not 1 <= first <= last <= total:
        raise ValueError("Expected a 30 fps pilot with annotation bounds inside the video.")

    stem = hg / "annotations" / recording
    event_data = json.loads(stem.with_name(stem.name + "_annotation_event.json").read_text(encoding="utf-8"))
    if set(event_data) != set(CCDB_GESTURES):
        raise ValueError(f"Expected all six CCDb-HG gesture classes in the event file for {recording}.")
    events = [
        Event(gesture, int(item["frame_start"]), int(item["frame_end"]))
        for gesture in CCDB_GESTURES
        for item in event_data[gesture]
    ]
    expected = dict.fromkeys(range(first, last + 1), "background")
    for event in events:
        if not first <= event.first <= event.last <= last:
            raise ValueError(f"Event falls outside annotation coverage: {event}")
        for number in range(event.first, event.last + 1):
            if expected[number] != "background":
                raise ValueError(f"Pilot events overlap at frame {number}.")
            expected[number] = event.gesture

    matrix_path = stem.with_name(stem.name + "_annotation_matrix.csv")
    with matrix_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle, delimiter=";")
        if rows.fieldnames != ["frame", *CCDB_GESTURES]:
            raise ValueError("Unexpected CCDb-HG frame label columns.")
        seen = 0
        for number, row in enumerate(rows, start=first):
            active = [gesture for gesture in CCDB_GESTURES if float(row[gesture]) == 1]
            target = expected.get(number)
            if (float(row["frame"]) != number or target is None
                    or any(float(row[g]) not in (0, 1) for g in CCDB_GESTURES)
                    or active != ([] if target == "background" else [target])):
                raise ValueError(f"Event and matrix labels disagree at frame {number}.")
            seen += 1
    if seen != len(expected):
        raise ValueError("The annotation matrix does not cover the full labelled range.")
    return fps, total, events, expected


def track_path(recording):
    filename = "pilot_eye_midpoint.csv" if recording == RECORDING else f"{recording}_eye_midpoint.csv"
    return RESULTS / filename


def load_track(root, recording, fps, count, labels):
    cache_path = track_path(recording)
    if not cache_path.is_file():
        video = video_index(root).get(recording.replace("-", "_"))
        if video is None:
            raise ValueError(f"No verified video for {recording}.")
        frames = track_video(video, fps, count)
        save_track(cache_path, frames, labels)

    return read_cached_track(recording, fps, count, labels)


def read_cached_track(recording, fps, count, labels):
    track = []
    with track_path(recording).open(encoding="utf-8", newline="") as file:
        for index, row in enumerate(csv.DictReader(file), start=1):
            if int(row["frame"]) != index or row["label"] != labels.get(index, ""):
                raise ValueError(f"Cached track and annotations disagree for {recording}, frame {index}.")
            if not math.isclose(float(row["time_s"]), (index - 1) / fps, abs_tol=0.001):
                raise ValueError(f"Cached timestamp differs from the annotation timeline at frame {index}.")
            x = float(row["midpoint_x_px"]) if row["midpoint_x_px"] else None
            y = float(row["midpoint_y_px"]) if row["midpoint_y_px"] else None
            if (x is None) != (y is None) or (x is not None and not (math.isfinite(x) and math.isfinite(y))):
                raise ValueError(f"Invalid cached midpoint for {recording}, frame {index}.")
            track.append(Sample(index, x, y))
    if len(track) != count:
        raise ValueError(f"Cached track has the wrong frame count for {recording}.")
    return track


@dataclass(frozen=True)
class Trial:
    participant: str
    gesture: str
    video: Path
    center: float | None = None


def load_trials(manifest):
    splits = {"train": [], "validation": [], "test": []}
    participant_splits = {}
    paths = set()
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        if not set(FIELDS) <= set(rows.fieldnames or ()):
            raise ValueError(f"Expected manifest columns: {', '.join(FIELDS)}")
        for row in rows:
            participant, split, gesture, video, center = [(row[k] or "").strip() for k in FIELDS]
            if not participant or not video or split not in splits:
                raise ValueError(f"Invalid participant, split, or video on line {rows.line_num}.")
            if gesture not in GESTURES and not (gesture == "Background" and split == "validation"):
                raise ValueError("Use Nod or Shake, with Background allowed in validation only.")
            if participant_splits.setdefault(participant, split) != split:
                raise ValueError(f"Participant {participant} appears in more than one split.")
            path = (manifest.parent / video).resolve()
            if path in paths or not path.is_file():
                raise ValueError(f"Video is missing or listed more than once: {path}")
            paths.add(path)
            seconds = float(center) if split == "train" and center else None
            if split == "train" and (seconds is None or not math.isfinite(seconds) or seconds < 0):
                raise ValueError(f"Training clip {path.name} needs a gesture center in seconds.")
            splits[split].append(Trial(participant, gesture, path, seconds))

    for split, trials in splits.items():
        required = {*GESTURES, "Background"} if split == "validation" else set(GESTURES)
        if {trial.gesture for trial in trials} != required:
            raise ValueError(f"{split} must contain {', '.join(sorted(required))} clips.")
    return splits
