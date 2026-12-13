"""Run the prompted-gesture reproduction experiment."""

from collections import Counter
import csv

from .dataset import RESULTS, load_trials
from .detector import clip_score, decide
from .evaluation import threshold_from_scores
from .feature_extraction import eye_track
from .hmm_model import GESTURES, fit_model
from .observations import FPS, OBSERVATIONS, window_symbols


MIDDLE = OBSERVATIONS // 2


def training_row(trial, frames):
    middle = round(trial.center * FPS)
    if middle < MIDDLE or middle + MIDDLE >= len(frames):
        return {"label": trial.gesture, "symbols": "", "issue": "center_too_close_to_clip_edge"}
    symbols, issue = window_symbols(frames[middle - MIDDLE:middle + MIDDLE + 1])
    return {"label": trial.gesture, "symbols": symbols, "issue": issue}


def run_prompted(manifest):
    trials = load_trials(manifest)
    training = [training_row(trial, eye_track(trial.video)) for trial in trials["train"]]
    models = {}
    for gesture in GESTURES:
        models[gesture], fit = fit_model(gesture, training)
        total = sum(row["label"] == gesture for row in training)
        print(f"{gesture}: used {fit['training_windows']} of {total} training clips", flush=True)

    validation = [(trial.gesture, clip_score(eye_track(trial.video), models)) for trial in trials["validation"]]
    threshold = threshold_from_scores(validation)
    print(f"Validation log-likelihood cutoff: {threshold:.3f}", flush=True)

    results = []
    for trial in trials["test"]:
        comparison = clip_score(eye_track(trial.video), models)
        prediction, reason = decide(comparison, threshold)
        results.append({
            "participant": trial.participant, "video": trial.video.name, "expected": trial.gesture,
            "prediction": prediction, "reason": reason, "nod_log_likelihood": comparison[0],
            "shake_log_likelihood": comparison[1],
        })

    RESULTS.mkdir(exist_ok=True)
    output = RESULTS / "prompted_test_results.csv"
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    by_gesture = Counter(row["expected"] for row in results)
    correct = Counter(row["expected"] for row in results if row["expected"] == row["prediction"])
    for gesture in GESTURES:
        print(f"{gesture}: {correct[gesture]}/{by_gesture[gesture]} correct")
    hits = sum(correct.values())
    print(f"Overall: {hits}/{len(results)} = {hits / len(results):.1%}. Saved {output}")
