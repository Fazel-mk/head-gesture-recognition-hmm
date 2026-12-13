"""Summarize local midpoint availability and plot the reviewed pilot trajectories."""

import csv
from itertools import groupby
import math
from pathlib import Path
from statistics import median
import sys

import numpy as np

from .dataset import RESULTS, experiment_recordings, load_labels, read_cached_track, video_index
from .exploration import verified_recordings
from .feature_batch import FEATURE_DIR
from .feature_extraction import eye_centers, load_cascades
from .observations import FPS, OBSERVATIONS, Sample, at_twenty_fps
from .pilot_diagnostic import eye_region_motion


REVIEW = RESULTS / "tracking_validation"
CLASSES = ("All", "Nod", "Shake", "background")


def measurements(samples, labels, gesture):
    # None excludes samples of other classes and breaks any run at that boundary.
    valid = [p.x is not None if gesture == "All" or labels.get(p.frame) == gesture else None
             for p in samples]
    runs = {True: [], False: []}
    for present, group in groupby(valid):
        if present is not None:
            runs[present].append(sum(1 for _ in group))
    jumps = [math.hypot(b.x-a.x, b.y-a.y) for i, (a, b) in enumerate(zip(samples, samples[1:]))
             if valid[i] and valid[i+1]]
    return runs[True], runs[False], jumps


def stats(good, gaps, jumps):
    seen = sum(good)
    total = seen + sum(gaps)
    return dict(positions=total, valid=seen, valid_pct=round(100*seen/total, 2) if total else "",
                gap_runs=len(gaps), missing_s=sum(gaps)/FPS,
                gap_median_s=median(gaps)/FPS if gaps else 0, gap_max_s=max(gaps, default=0)/FPS,
                longest_valid_run=max(good, default=0), runs_at_least_17=sum(n > OBSERVATIONS for n in good),
                adjacent_valid_pairs=len(jumps), step_p99_px=round(float(np.percentile(jumps, 99)), 2) if jumps else "",
                step_max_px=round(max(jumps), 2) if jumps else "", steps_ge_15_px=sum(d >= 15 for d in jumps))


def pilot_samples(root, name):
    fps, n, _, labels = load_labels(root, name)
    return at_twenty_fps(read_cached_track(name, fps, n, labels)), labels


def expanded_samples(group, name):
    samples, labels = [], {}
    with (FEATURE_DIR / group / f"{name}.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            frame = int(row["frame"])
            x, y = row["midpoint_x_px"], row["midpoint_y_px"]
            samples.append(Sample(frame, float(x) if x else None, float(y) if y else None))
            if row["label"]:
                labels[frame] = row["label"]
    return samples, labels


def coverage_report(root, groups, output):
    rows = []
    for group, names in groups.items():
        pooled = {g: ([], [], []) for g in CLASSES}
        for name in names:
            samples, labels = pilot_samples(root, name) if group == "pilot" else expanded_samples(group, name)
            for gesture in CLASSES:
                values = measurements(samples, labels, gesture)
                rows.append(dict(group=group, recording=name, label=gesture, **stats(*values)))
                for combined, individual in zip(pooled[gesture], values):
                    combined.extend(individual)
        for gesture in CLASSES:
            rows.append(dict(group=group, recording="TOTAL", label=gesture, **stats(*pooled[gesture])))
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def check_largest_steps(root, names):
    """Compare the largest adjacent step in each pilot recording with nearby image motion."""
    import cv2

    paths = video_index(root)
    face, eyes = load_cascades(cv2)
    with (REVIEW / "largest_steps.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("recording", "first_frame", "last_frame", "dx", "dy", "flow_dx", "flow_dy", "corners"))
        for name in names:
            samples, _ = pilot_samples(root, name)
            pairs = ((a, b) for a, b in zip(samples, samples[1:]) if a.x is not None and b.x is not None)
            a, b = max(pairs, key=lambda pair: math.hypot(pair[1].x-pair[0].x, pair[1].y-pair[0].y))
            capture = cv2.VideoCapture(str(paths[name]), cv2.CAP_FFMPEG)
            images = []
            try:
                for p in (a, b):
                    capture.set(cv2.CAP_PROP_POS_FRAMES, p.frame-1)  # Pilot sources are all 30 fps.
                    ok, image = capture.read()
                    if not ok:
                        raise ValueError(f"Could not read {name} frame {p.frame}")
                    images.append(image)
            finally:
                capture.release()
            centers = eye_centers(cv2, images[0], face, eyes)
            motion = eye_region_motion(cv2, images, centers) if centers is not None else None
            writer.writerow((name, a.frame, b.frame, b.x-a.x, b.y-a.y, *(motion or ("", "", 0))))


def pilot_figure(root):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    examples = [
        ("Tracked nod", "P6_P3_1602_C1", 8378, 8413),
        ("Tracked shake", "P5_P4_1003_C1", 7555, 7582),
        ("Missing eye positions", "P6_P3_1602_C1", 2074, 2100),
        ("Valid run before the centered window", "P6_P3_1602_C1", 597, 702),
        ("Localization jitter during a nod", "P1_P2_1402_C1", 1620, 1737),
    ]
    fig, axes = plt.subplots(len(examples), 1, figsize=(9, 11), layout="constrained")
    for ax, (title, name, first, last) in zip(axes, examples):
        samples, _ = pilot_samples(root, name)
        points = [p for p in samples if first-12 <= p.frame <= last+12]
        time = [(p.frame-first)/30 for p in points]
        for attr, color, label in [("x", "#176788", "Horizontal"), ("y", "#ba5427", "Vertical, up positive")]:
            values = np.array([getattr(p, attr) for p in points], dtype=float)
            ax.plot(time, values-np.nanmedian(values), ".-", ms=3, lw=1.3, color=color, label=label)
        ax.axvspan(0, (last-first+1)/30, color="#dce4ec", alpha=.5, zorder=-1)
        for boundary in (0, (last-first+1)/30):
            ax.axvline(boundary, lw=.8, color="#566678", ls="--")
        missing = [t for t, p in zip(time, points) if p.x is None]
        ax.plot(missing, [.04]*len(missing), "|", color="#a22d48", transform=ax.get_xaxis_transform(),
                label="Missing midpoint")
        if first == 597:
            for a, b, level, linecolor, text in [(603, 627, .88, "#28724f", "17 valid positions"),
                                                 (637, 661, .74, "#865a31", "centered window")]:
                ax.plot([(a-first)/30, (b-first)/30], [level, level], lw=3, color=linecolor,
                        transform=ax.get_xaxis_transform())
                ax.text((b-first)/30+.04, level, text, color=linecolor, va="center", fontsize=8,
                        transform=ax.get_xaxis_transform())
        if first == 1620:
            ax.axvspan((1680-first)/30, (1681-first)/30, color="#8659a7", alpha=.65)
            ax.text((1681-first)/30+.06, .92, "Reviewed frame pair", color="#694286", fontsize=8,
                    transform=ax.get_xaxis_transform())
        ax.set_title(f"{title}  ·  {name}  ·  frames {first}–{last}", loc="left", fontsize=10)
        ax.set_ylabel("Offset (px)")
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(loc="lower right", ncols=3, fontsize=8)
    axes[-1].set_xlabel("Seconds from annotation onset")
    fig.suptitle("Pilot eye-midpoint trajectories at 20 Hz", fontsize=15)
    fig.savefig(REVIEW / "pilot_trajectories.png", dpi=150)
    plt.close(fig)


def report(root):
    REVIEW.mkdir(exist_ok=True)
    pilot = experiment_recordings("ccdb_comparison")
    pilot_names = [n for names in pilot.values() for n in names]
    coverage_report(root, {"pilot": pilot_names}, REVIEW / "pilot_coverage.csv")
    groups = {}
    recordings, _ = verified_recordings(root)
    for group in ("train", "validation", "test"):
        groups[group] = [r["name"] for r in recordings if r["cohort"] == group]
    coverage_report(root, groups, REVIEW / "cohort_coverage.csv")
    check_largest_steps(root, pilot_names)
    pilot_figure(root)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m src.tracking_quality DATASET_ROOT")
    report(Path(sys.argv[1]).resolve())
