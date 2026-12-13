"""Compare gesture likelihoods and score windows in a recording."""

import math

from .observations import OBSERVATIONS, window_symbols


STEP = 4  # Four positions at 20 fps give a prediction every 0.2 seconds.


def compare(models, symbols, reject_stationary=False):
    nod = models["Nod"].log_likelihood(symbols)
    shake = models["Shake"].log_likelihood(symbols)
    if reject_stationary and symbols == "S" * OBSERVATIONS:
        return nod, shake, "Reject", "stationary_only"
    if nod == shake:
        reason = "zero_likelihood" if nod == -math.inf else "tie"
        return nod, shake, "Reject", reason
    return nod, shake, "Nod" if nod > shake else "Shake", ""


def decide(comparison, threshold):
    nod, shake, winner, reason = comparison
    if not reason and max(nod, shake) < threshold:
        return "Reject", "below_threshold"
    return winner, reason


def scan(samples, models, threshold):
    """Score the recording without looking at gesture labels."""
    for start in range(0, len(samples) - OBSERVATIONS, STEP):
        window = samples[start:start + OBSERVATIONS + 1]
        symbols, issue = window_symbols(window)
        if issue:
            continue
        scores = compare(models, symbols, reject_stationary=True)
        prediction, _ = decide(scores, threshold)
        yield window[0].frame, window[OBSERVATIONS // 2].frame, window[-1].frame, prediction


def clip_score(frames, models):
    best = (-math.inf, -math.inf, "Unavailable", "no_complete_window")
    for start in range(0, len(frames) - OBSERVATIONS, STEP):
        symbols, issue = window_symbols(frames[start:start + OBSERVATIONS + 1])
        if issue:
            continue
        candidate = compare(models, symbols)
        if best[2] == "Unavailable" or max(candidate[:2]) > max(best[:2]):
            best = candidate
    return best
