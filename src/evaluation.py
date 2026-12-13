"""Choose rejection cutoffs and compare predictions with annotations."""

from collections import Counter

from .detector import compare, decide
from .hmm_model import GESTURES


LABELS = (*GESTURES, "Background")
OUTCOMES = (*GESTURES, "Reject", "Unavailable")


def choose_threshold(models, calibration, reject_stationary=False):
    scored = [(row["label"], compare(models, row["symbols"], reject_stationary))
              for row in calibration if not row["issue"]]
    return threshold_from_scores(scored)


def threshold_from_scores(scored):
    # Give each of the three labels equal weight, including Background.
    totals = Counter(label for label, _ in scored)
    if any(not totals[label] for label in LABELS):
        raise ValueError("Threshold selection needs all three labels in the calibration windows.")
    scores = sorted({max(comparison[:2]) for _, comparison in scored if not comparison[3]})
    if not scores:
        raise ValueError("Calibration windows have no unique finite model scores.")

    def balanced_recall(threshold):
        correct = Counter()
        for label, comparison in scored:
            expected = "Reject" if label == "Background" else label
            if decide(comparison, threshold)[0] == expected:
                correct[label] += 1
        return sum(correct[label] / totals[label] for label in LABELS) / len(LABELS)

    # The final candidate also allows rejecting all windows. Pick the stricter cutoff in a tie.
    thresholds = [*scores, scores[-1] + 1.0]
    return max(thresholds, key=lambda threshold: (balanced_recall(threshold), threshold))


def evaluate(models, rows, threshold, reject_stationary=False):
    tallies = Counter()
    results = []
    for row in rows:
        if row["issue"]:
            prediction, reason = "Unavailable", row["issue"]
            nod, shake = "", ""
        else:
            comparison = compare(models, row["symbols"], reject_stationary)
            nod, shake = comparison[:2]
            prediction, reason = decide(comparison, threshold)
        tallies[row["label"], prediction] += 1
        results.append({**row, "nod_log_likelihood": nod, "shake_log_likelihood": shake,
                        "prediction": prediction, "reason": reason})
    return tallies, results


def summarize(name, cutoff, threshold, training, tallies, predictions):
    summary = {"variant": name, "cutoff": cutoff, "log_threshold": threshold}
    for label in GESTURES:
        total = sum(tallies[label, outcome] for outcome in OUTCOMES)
        prefix = label.lower()
        summary[f"{prefix}_training_windows"] = training[label]["training_windows"]
        summary[f"{prefix}_correct"] = tallies[label, label]
        summary[f"{prefix}_complete"] = total - tallies[label, "Unavailable"]
        summary[f"{prefix}_total"] = total
    summary["gesture_zero_likelihood"] = sum(
        row["label"] in GESTURES and row["reason"] == "zero_likelihood" for row in predictions
    )
    summary["background_false_alarms"] = sum(tallies["Background", g] for g in GESTURES)
    summary["background_complete"] = sum(tallies["Background", g] for g in (*GESTURES, "Reject"))
    return summary
