"""Run the CCDb pilot, baseline, and follow-up checks."""

from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import median

from .dataset import RECORDING, RESULTS, experiment_recordings, load_labels, load_track
from .detector import scan
from .evaluation import LABELS, OUTCOMES, choose_threshold, evaluate, summarize
from .feature_extraction import save_track, track_video
from .hmm_model import GESTURES, fit_model
from .observations import OBSERVATIONS, SYMBOLS, at_twenty_fps, encode_track, labelled_windows, smooth_midpoints


VIDEO_PATH = Path("data/CCDb/CCDb+/P1-4/P1_P2_1402") / f"{RECORDING}.mp4"
COLORS = {"Nod": "#347c5c", "Shake": "#ab4c2e"}
REVIEW_STARTS = {"Nod": 1620, "Shake": 4823}
WINDOWS_PATH = RESULTS / "hmm_windows.csv"
BASELINE_RECORDINGS = experiment_recordings("ccdb_baseline")
COMPARISON_RECORDINGS = experiment_recordings("ccdb_comparison")


def event_times(event, fps):
    # The start of the inclusive first frame and the end of the inclusive last frame.
    return (event.first - 1) / fps, event.last / fps


def save_plot(path, frames, fps, events, labels, review):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch

    axis_colors = {"x": "#1d4671", "y": "#694684"}
    fig = plt.figure(figsize=(12.8, 8), layout="constrained", facecolor="white")
    grid = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.5])
    horizontal = fig.add_subplot(grid[0, :])
    vertical = fig.add_subplot(grid[1, :], sharex=horizontal)
    fig.suptitle(f"Eye midpoint motion · {RECORDING}", fontsize=16, fontweight="bold")
    time = [frame.timestamp for frame in frames]
    gaps = "#9ca3af"

    for ax, coordinate, direction in [(horizontal, "x", "Horizontal"), (vertical, "y", "Vertical")]:
        ax.plot(time, [getattr(frame, coordinate) for frame in frames], color=axis_colors[coordinate], lw=0.7)
        ax.set_ylabel(f"{direction} (px)")
        if min(labels) > 1:
            ax.axvspan(0, (min(labels) - 1) / fps, color=gaps, alpha=0.25, lw=0)
        if max(labels) < len(frames):
            ax.axvspan(max(labels) / fps, len(frames) / fps, color=gaps, alpha=0.25, lw=0)
        for event in events:
            if event.gesture in COLORS:
                ax.axvspan(*event_times(event, fps), color=COLORS[event.gesture], alpha=0.26, lw=0)
        ax.grid(axis="y", alpha=0.22)
    horizontal.set_xlim(0, len(frames) / fps)
    horizontal.tick_params(labelbottom=False)
    horizontal.legend(handles=[
        *[Patch(facecolor=color, alpha=0.38, label=gesture) for gesture, color in COLORS.items()],
        Patch(facecolor=gaps, alpha=0.25, label="Unlabelled"),
    ], loc="upper right", ncols=3, framealpha=0.95)
    vertical.set_xlabel("Video time (s)")

    pad_frames = int(fps)
    for column, event in enumerate(review):
        start, end = event_times(event, fps)
        low = max(0, event.first - 1 - pad_frames)
        high = min(len(frames), event.last + pad_frames)
        clip = frames[low:high]
        ax = fig.add_subplot(grid[2, column])
        for coordinate, label in [("x", "Horizontal"), ("y", "Vertical")]:
            values = [getattr(frame, coordinate) for frame in clip]
            valid = [value for value in values if value is not None]
            if valid:
                baseline = median(valid)
                centered = [value - baseline if value is not None else None for value in values]
                ax.plot(time[low:high], centered, label=label, color=axis_colors[coordinate], lw=1.35)
        ax.axvspan(start, end, color=COLORS[event.gesture], alpha=0.26, lw=0)
        ax.set_xlim(time[low], high / fps)
        ax.set_title(f"{event.gesture} check · {start:.2f}–{end:.2f} s", loc="left", fontweight="bold")
        ax.set_xlabel("Video time (s)")
        ax.set_ylabel("Offset from window median (px)")
        ax.grid(alpha=0.22)
        ax.legend(loc="best", framealpha=0.95)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def run_pilot(root):
    fps, count, events, labels = load_labels(root)
    frames = track_video(root / VIDEO_PATH, fps, count)
    review = [next(e for e in events if e.gesture == g and e.first == n) for g, n in REVIEW_STARTS.items()]

    local_output = RESULTS
    local_output.mkdir(exist_ok=True)
    save_plot(local_output / "pilot_motion.png", frames, fps, events, labels, review)
    save_track(local_output / "pilot_eye_midpoint.csv", frames, labels)
    tracked = sum(frame.x is not None for frame in frames)
    print(f"{RECORDING}: {len(frames)} decoded frames, eye midpoint available for {tracked} ({tracked / count:.1%}).")
    print(f"Saved the local motion plot and frame table to {local_output}.")
    for event in review:
        start, end = event_times(event, fps)
        print(f"{event.gesture}: {start:.3f} to {end:.3f} s (frames {event.first}–{event.last}, inclusive).")


def encode_pilot(stationary_px):
    output = RESULTS / "pilot_motion_symbols.csv"
    counts = encode_track(RESULTS / "pilot_eye_midpoint.csv", output, stationary_px)
    print(f"Saved {sum(counts.values())} rows to {output} (stationary threshold: {stationary_px:g} px).")
    print(", ".join(f"{symbol}: {counts[symbol]}" for symbol in SYMBOLS) + f", no observation: {counts['']}")


def prepare_baseline_data(root):
    metadata_path = root / "CCDb-HG/videos_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    by_name = {video["name"]: video for video in metadata["videos"]}
    videos = [by_name[name] for name in BASELINE_RECORDINGS]
    for key in ("subject", "session"):
        train = {video[key] for video in videos if video["split"] == "train"}
        test = {video[key] for video in videos if video["split"] == "test"}
        if train & test or not train or not test:
            raise ValueError(f"Training and evaluation must have separate {key} values.")

    RESULTS.mkdir(exist_ok=True)
    rows = []
    for video in videos:
        name = video["name"]
        print(f"Preparing {name} ({video['split']}, {video['subject']})", flush=True)
        fps, count, events, labels = load_labels(root, name)
        samples = at_twenty_fps(load_track(root, name, fps, count, labels))
        for window in labelled_windows(samples, events, labels):
            rows.append((name, video["subject"], video["split"], *window))

    with WINDOWS_PATH.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["recording", "subject", "split", "label", "first_frame", "last_frame", "symbols", "issue"])
        writer.writerows(rows)
    issues = Counter(row[-1] or "ready" for row in rows)
    print(f"Saved {len(rows)} windows to {WINDOWS_PATH}")
    print(", ".join(f"{key}: {count}" for key, count in sorted(issues.items())))


def run_baseline(root=None):
    if root is not None:
        prepare_baseline_data(root)
    with WINDOWS_PATH.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        if not row["issue"] and (len(row["symbols"]) != OBSERVATIONS or set(row["symbols"]) - set(SYMBOLS)):
            raise ValueError("A ready window must contain 16 symbols from L, R, U, D, S.")
    train = [row for row in rows if row["split"] == "train"]
    test = [row for row in rows if row["split"] == "test"]
    if not train or not test or {row["subject"] for row in train} & {row["subject"] for row in test}:
        raise ValueError("Training and evaluation require different participants.")

    models, summary = {}, {}
    for gesture in GESTURES:
        model, counts = fit_model(gesture, train)
        models[gesture] = model
        summary[gesture] = {"states": model.states, "initial": model.initial, "transitions": model.transitions, **counts}
        print(f"{gesture}: {counts['training_windows']} training windows used, "
              f"{counts['off_axis_training_windows']} excluded for off-axis motion.")

    threshold = choose_threshold(models, train)
    tallies, predictions = evaluate(models, test, threshold)
    model_path = RESULTS / "hmm_models.json"
    model_path.write_text(json.dumps({"log_threshold": threshold, "models": summary}, indent=2) + "\n", encoding="utf-8")
    output = RESULTS / "hmm_predictions.csv"
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)

    print(f"Training-only log-likelihood threshold: {threshold:.3f}")
    print("Held-out windows (rows are actual labels)")
    print(f"{'Label':12}" + "".join(f"{outcome:>13}" for outcome in OUTCOMES))
    for label in LABELS:
        print(f"{label:12}" + "".join(f"{tallies[label, outcome]:13}" for outcome in OUTCOMES))
    print(f"Saved model parameters to {model_path} and predictions to {output}")


def collect_windows(root):
    metadata = json.loads((root / "CCDb-HG/videos_metadata.json").read_text(encoding="utf-8"))
    videos = {row["name"]: row for row in metadata["videos"]}
    for key in ("subject", "session"):
        seen = set()
        for names in COMPARISON_RECORDINGS.values():
            values = {videos[name][key] for name in names}
            if seen & values:
                raise ValueError(f"A {key} appears in more than one experiment split.")
            seen.update(values)

    windows = {kind: {split: [] for split in COMPARISON_RECORDINGS} for kind in ("raw", "median")}
    for split, names in COMPARISON_RECORDINGS.items():
        for name in names:
            subject = videos[name]["subject"]
            print(f"Preparing {name} ({split}, {subject})", flush=True)
            fps, count, events, labels = load_labels(root, name)
            samples = at_twenty_fps(load_track(root, name, fps, count, labels))
            for kind, track in (("raw", samples), ("median", smooth_midpoints(samples))):
                for label, first, last, symbols, issue in labelled_windows(track, events, labels):
                    windows[kind][split].append({
                        "recording": name, "subject": subject, "split": split, "label": label,
                        "first_frame": first, "last_frame": last, "symbols": symbols, "issue": issue,
                    })
    return windows


def run_comparison(root):
    RESULTS.mkdir(exist_ok=True)
    windows = collect_windows(root)
    results = []
    all_predictions = []
    for kind, splits in windows.items():
        models, training = {}, {}
        for gesture in GESTURES:
            models[gesture], training[gesture] = fit_model(gesture, splits["train"])
        for gate in (False, True):
            name = f"{kind}_reject_stationary" if gate else kind
            calibrated = choose_threshold(models, splits["validation"], reject_stationary=gate)
            # Also report an endpoint with no cutoff to show what the HMM and gate alone do.
            for cutoff, threshold in (("validation", calibrated), ("none", -math.inf)):
                tallies, predictions = evaluate(models, splits["test"], threshold, reject_stationary=gate)
                result = summarize(name, cutoff, threshold, training, tallies, predictions)
                results.append(result)
                all_predictions.extend({"variant": name, "cutoff": cutoff, **row} for row in predictions)
                correct = result["nod_correct"] + result["shake_correct"]
                complete = result["nod_complete"] + result["shake_complete"]
                print(f"{name} (cutoff: {cutoff}): {correct}/{complete} complete gestures correct, "
                      f"{result['background_false_alarms']}/{result['background_complete']} background false alarms")

    for filename, rows in (("hmm_variant_summary.csv", results), ("hmm_variant_predictions.csv", all_predictions)):
        path = RESULTS / filename
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {path}")


def run_sliding_check(root):
    raw = collect_windows(root)["raw"]
    models = {g: fit_model(g, raw["train"])[0] for g in GESTURES}
    threshold = choose_threshold(models, raw["validation"], reject_stationary=True)
    _, centered = evaluate(models, raw["test"], threshold, reject_stationary=True)

    outcomes = []
    background = Counter()
    for recording in COMPARISON_RECORDINGS["test"]:
        fps, count, events, labels = load_labels(root, recording)
        samples = at_twenty_fps(load_track(root, recording, fps, count, labels))
        target_events = [event for event in events if event.gesture in GESTURES]
        event_by_frame = {frame: event for event in target_events for frame in range(event.first, event.last + 1)}
        complete = Counter()
        recognized = Counter()

        for first, middle, last, prediction in scan(samples, models, threshold):
            event = event_by_frame.get(middle)
            if event is not None:
                complete[event] += 1
                recognized[event] += prediction == event.gesture
            elif all(labels.get(frame) == "background" for frame in range(first, last + 1)):
                background["complete"] += 1
                background["false_alarms"] += prediction in GESTURES

        original = [row for row in centered if row["recording"] == recording and row["label"] in GESTURES]
        for event, row in zip(target_events, original, strict=True):
            if row["label"] != event.gesture or not event.first <= row["first_frame"] <= row["last_frame"] <= event.last:
                raise ValueError(f"Centered window does not match its annotation in {recording}.")
            outcomes.append({
                "recording": recording, "gesture": event.gesture, "start_frame": event.first, "end_frame": event.last,
                "centered_complete": int(not row["issue"]), "centered_correct": int(row["prediction"] == event.gesture),
                "sliding_complete_windows": complete[event], "sliding_correct_windows": recognized[event],
            })

    output = RESULTS / "sliding_window_events.csv"
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(outcomes[0]))
        writer.writeheader()
        writer.writerows(outcomes)
    for label in (*GESTURES, "All"):
        group = [row for row in outcomes if label == "All" or row["gesture"] == label]
        old = sum(row["centered_complete"] for row in group), sum(row["centered_correct"] for row in group)
        new = sum(bool(row["sliding_complete_windows"]) for row in group), sum(bool(row["sliding_correct_windows"]) for row in group)
        print(f"{label} ({len(group)} events): centered {old[0]} covered, {old[1]} hit; "
              f"sliding {new[0]} covered, {new[1]} hit")
    print(f"Sliding background false alarms: {background['false_alarms']}/{background['complete']} complete windows")
    print(f"Saved per-event results to {output}")
