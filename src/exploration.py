"""Report CCDb-HG coverage and cohort statistics without running the tracker."""

from collections import Counter
from fractions import Fraction
from itertools import groupby
import json
from statistics import median, quantiles
import subprocess

from .dataset import CCDB_GESTURES, experiment_recordings, load_labels, read_cached_track, track_path, video_index
from .feature_extraction import frame_stride
from .hmm_model import GESTURES, PAPER_MODELS
from .observations import OBSERVATIONS, at_twenty_fps, labelled_windows


def conversation_split(session, subject, cohorts):
    people = session.replace("-", "_").split("_")[:2]
    if len(set(people)) != 2 or subject not in people:
        raise ValueError(f"Unexpected participants for {session}: {subject}")
    groups = []
    for person in people:
        matches = [name for name, members in cohorts.items() if person in members]
        if len(matches) != 1:
            raise ValueError(f"{person} must belong to exactly one cohort.")
        groups.append(matches[0])
    return groups[0] if groups[0] == groups[1] else "cross_cohort"


def verified_recordings(root):
    hg = root / "CCDb-HG"
    metadata = json.loads((hg / "videos_metadata.json").read_text())["videos"]
    double_rate = set(json.loads((hg / "videos_wrong_fps.json").read_text()))
    cohorts = experiment_recordings("ccdb_verified_participants")
    paths = video_index(root)
    recordings = []
    excluded = {"unconfirmed": [], "unavailable": []}
    seen = set()
    for row in metadata:
        name = row["name"]
        key = name.replace("-", "_")
        if key in seen:
            raise ValueError(f"Duplicate CCDb-HG recording: {name}")
        seen.add(key)
        if key not in paths:
            first, second, rest = key.split("_", 2)
            reason = "unconfirmed" if f"{second}_{first}_{rest}" in paths else "unavailable"
            excluded[reason].append(name)
            continue
        path = paths[key]
        probe = subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=avg_frame_rate,nb_frames,duration,start_time", "-of", "json", str(path),
        ])
        stream = json.loads(probe)["streams"][0]
        rate = Fraction(stream["avg_frame_rate"])
        stride = frame_stride(rate, row["fps"])
        ticks = len(range(0, int(stream["nb_frames"]), stride))
        if (row["fps"] != 30 or (stride == 2) != (name in double_rate)
                or ticks != row["num_frames"] or abs(float(stream["start_time"])) > 0.001):
            raise ValueError(f"Source timeline differs from CCDb-HG metadata for {name}.")
        split = conversation_split(row["session"], row["subject"], cohorts)
        recordings.append({**row, "path": path, "source_fps": int(rate),
                           "seconds": float(stream["duration"]), "cohort": split})
    return recordings, excluded


def print_statistics(title, rows):
    durations = [r["seconds"] for r in rows]
    subjects = {r["subject"] for r in rows}
    people = {p for r in rows for p in r["session"].replace("-", "_").split("_")[:2]}
    print(f"\n{title}: {len(rows)} recordings, {len(subjects)} tracked participants, "
          f"{len(people)} participants in either role, {len({r['session'] for r in rows})} sessions")
    print("Native fps:", dict(sorted(Counter(r["source_fps"] for r in rows).items())))
    print(f"Recording seconds (min / median / max / total): {min(durations):.2f} / "
          f"{median(durations):.2f} / {max(durations):.2f} / {sum(durations):.2f}")
    frames = Counter()
    for row in rows:
        frames.update(row["frames"])
    print("Label       events   frames    event seconds (min / Q1 / median / Q3 / max)")
    for label in CCDB_GESTURES:
        lengths = [n / 30 for row in rows for n in row["lengths"][label]]
        if lengths:
            quartiles = quantiles(lengths, n=4, method="inclusive") if len(lengths) > 1 else lengths * 3
            distribution = " / ".join(f"{v:.2f}" for v in [min(lengths), *quartiles, max(lengths)])
            print(f"{label:10} {len(lengths):7} {frames[label]:8}    {distribution}")
        else:
            print(f"{label:10}       0        0")
    print(f"Background: {sum(r['background_runs'] for r in rows)} runs, {frames['background']} frames")
    print(f"Unannotated: {sum(r['num_frames'] for r in rows) - sum(frames.values())} frames")


def cached_event_counts(row, events, labels):
    counts = {g: Counter() for g in GESTURES}
    targets = [e for e in events if e.gesture in GESTURES]
    for event in targets:
        counts[event.gesture]["events"] += 1
    if not track_path(row["name"]).is_file():
        return counts
    track = read_cached_track(row["name"], row["fps"], row["num_frames"], labels)
    samples = at_twenty_fps(track)
    windows = labelled_windows(samples, targets, labels)
    for event in targets:
        gesture, _, _, symbols, issue = next(windows)
        tally = counts[gesture]
        tally["cached"] += 1
        valid = [p.x is not None and p.y is not None for p in samples if event.first <= p.frame <= event.last]
        tally["any_valid"] += any(valid)
        tally["enough_valid"] += sum(valid) >= OBSERVATIONS + 1
        tally["contiguous"] += any(sum(1 for _ in run) >= OBSERVATIONS + 1 for ok, run in groupby(valid) if ok)
        if issue:
            tally[issue] += 1
        else:
            tally["complete"] += 1
            tally["compatible"] += all(symbol in PAPER_MODELS[gesture].states for symbol in symbols)
    return counts


def run_exploration(root, list_recordings=False):
    rows, excluded = verified_recordings(root)
    pilot = experiment_recordings("ccdb_comparison")
    pilot_names = {n for names in pilot.values() for n in names}
    baseline_names = set(experiment_recordings("ccdb_baseline"))
    baseline = {"train": [], "test": []}
    for reason, names in excluded.items():
        print(f"{reason} ({len(names)}):", ", ".join(sorted(names)))
    for row in rows:
        _, _, events, labels = load_labels(root, row["name"])
        row["lengths"] = {g: [] for g in CCDB_GESTURES}
        for event in events:
            row["lengths"][event.gesture].append(event.last - event.first + 1)
        row["frames"] = Counter(labels.values())
        row["background_runs"] = sum(k == "background" for k, _ in groupby(labels.values()))
        if row["name"] in pilot_names or row["name"] in baseline_names:
            row["loss"] = cached_event_counts(row, events, labels)
        if row["name"] in baseline_names:
            baseline[row["split"]].append(row["name"])
        if list_recordings:
            print(row["cohort"], row["name"], row["source_fps"], row["path"].relative_to(root), sep="\t")

    if not (pilot_names | baseline_names).issubset({r["name"] for r in rows}):
        raise ValueError("Some configured pilot videos are missing.")
    print_statistics("Eight-recording pilot", [r for r in rows if r["name"] in pilot_names])
    print_statistics("All verified", rows)
    for split in ("train", "validation", "test", "cross_cohort"):
        group = [r for r in rows if r["cohort"] == split]
        if group:
            print_statistics(split, group)

    print("\nCached event audit (one centered window candidate per event)")
    stages = ("events", "cached", "any_valid", "enough_valid", "contiguous", "complete",
              "compatible", "short_event", "tracking_gap")
    print("Experiment split gesture", *stages)
    for experiment, groups in [("baseline", baseline), ("pilot", pilot)]:
        for split, names in groups.items():
            for gesture in GESTURES:
                total = Counter()
                for row in rows:
                    if row["name"] in names:
                        total.update(row["loss"][gesture])
                print(experiment, split, gesture, *(total[k] for k in stages))
