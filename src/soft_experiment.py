"""Compare eye trackers and HMM variants on CCDb-HG under one window protocol.

Every variant uses the same 20 Hz grid, 16-step (0.8 s) windows, the participant cohorts of
configs/experiments.json, and the same evaluation windows: one every 0.2 s, labelled by the
annotation at the window centre. Nod and Shake are the target classes; background and the
other CCDb-HG gestures (Tilt, Turn, Up/down, Waggle) form "None". A window with too many
missing displacements produces no detection, which counts as None. Each variant chooses its
cutoffs and decision rule on the validation cohort only. The test cohort is scored with --test.

Observations are Tan and Rong's five symbols (L, R, U, D, S). The amplitude variant splits
each direction into a small and a large symbol, giving nine.
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import csv
import hashlib
import json
import os

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .dataset import RESULTS
from .feature_batch import FEATURE_DIR
from .hmm_model import PAPER_MODELS
from .landmark_tracking import FLOW_DIR, read_flow_track
from .soft_hmm import MISSING, DiscreteHMM


OUT = RESULTS / "soft_hmm"
SYMBOLS = "LRUDS"
LARGE_NAMES = ("L+", "R+", "U+", "D+")      # Symbols 5-8: the same directions above the large cutoff.
CLASSES = ("Nod", "Shake", "None")
NONE = 2
TICK_HZ, SOURCE_HZ, STEPS = 20, 30, 16
TRAIN_STRIDE, BACKGROUND_STRIDE, EVAL_STRIDE = 2, 8, 4
TAUS = (0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04)   # Stationary cutoff, inter-ocular distances per step.
LARGES = (0.02, 0.03, 0.05)                              # Small/large cutoff for the amplitude symbols.
BACKGROUND_STATES = (3, 5)
SMOOTHING_WIDTHS = (1, 3, 5)                             # Windows averaged, centred: none, ±0.2 s, ±0.4 s.
GAPS = 4                                                 # Missing displacements tolerated per window.

# Each numbered row adds one change to the row before it. The unnumbered rows isolate one
# change: the new tracker with the paper's model, and smoothing without amplitude symbols.
_BEST = dict(tracker="flow", model="soft", rule="background", gaps=GAPS)
VARIANTS = [
    dict(name="1 paper baseline", tracker="haar", model="strict", rule="threshold", gaps=0),
    dict(name="2 + gap marginalization", tracker="haar", model="strict", rule="threshold", gaps=GAPS),
    dict(name="3 + Baum-Welch emissions", tracker="haar", model="soft", rule="threshold", gaps=GAPS),
    dict(name="4 + background HMM", tracker="haar", model="soft", rule="background", gaps=GAPS),
    dict(name="5 + YuNet eye landmarks", tracker="yunet", model="soft", rule="background", gaps=GAPS),
    dict(name="6 + optical-flow tracking", **_BEST),
    dict(name="7 + amplitude symbols", amplitude=True, **_BEST),
    dict(name="8 + temporal smoothing", amplitude=True, smoothing=True, **_BEST),
    dict(name="flow tracker, paper model", tracker="flow", model="strict", rule="threshold", gaps=0),
    dict(name="6 + smoothing only", smoothing=True, **_BEST),
]


# ----------------------------------------------------------------------------- features

def resample(times, x, y, segment, tick_times):
    """Linear interpolation onto the tick grid, never across a break in the track."""
    right = np.clip(np.searchsorted(times, tick_times, side="right"), 1, len(times) - 1)
    left = right - 1
    weight = np.clip((tick_times - times[left]) / (times[right] - times[left]), 0, 1)
    exact = weight == 0
    with np.errstate(invalid="ignore"):
        xs = np.where(exact, x[left], x[left] * (1 - weight) + x[right] * weight)
        ys = np.where(exact, y[left], y[left] * (1 - weight) + y[right] * weight)
    ok = np.isfinite(xs) & np.isfinite(ys) & (exact | (segment[left] == segment[right]))
    return xs, ys, ok, segment[left]


def steps(times, x, y, segment, tick_times, scale):
    xs, ys, ok, seg = resample(times, x, y, segment, tick_times)
    valid = ok[:-1] & ok[1:] & (seg[:-1] == seg[1:])
    return np.where(valid, np.diff(xs) / scale, np.nan), np.where(valid, np.diff(ys) / scale, np.nan)


def load_recording(cohort, path):
    track = read_flow_track(path)
    count = len(track["frame"])
    times = np.arange(count) / SOURCE_HZ
    ticks = np.arange((count - 1) * TICK_HZ // SOURCE_HZ + 1)
    tick_times = ticks / TICK_HZ
    labels = np.array(track["label"], dtype=object)[ticks * SOURCE_HZ // TICK_HZ]
    classes = np.select([labels == "Nod", labels == "Shake", labels == ""], [0, 1, -1], NONE)
    scale = float(np.median([v for v in track["iod_px"] if v is not None]))

    as_array = lambda key: np.array([np.nan if v is None else v for v in track[key]])
    # Optical flow: integrate per-frame motion; a failed flow step starts a new segment.
    dx, dy = as_array("flow_dx"), as_array("flow_dy")
    linked = np.isfinite(dx)
    flow_segment = np.cumsum(~linked)
    flow_x, flow_y = np.cumsum(np.where(linked, dx, 0)), np.cumsum(np.where(linked, dy, 0))
    # Detections: every valid frame is a position; a missing frame breaks the segment.
    det_x, det_y = as_array("det_x"), as_array("det_y")
    det_segment = np.cumsum(~np.isfinite(det_x))
    haar_frames, haar_x, haar_y = read_haar(cohort, path.stem)
    haar_segment = np.cumsum(~np.isfinite(haar_x))

    return dict(name=path.stem, cohort=cohort, classes=classes, scale=scale, steps={
        "flow": steps(times, flow_x, flow_y, flow_segment, tick_times, scale),
        "yunet": steps(times, det_x, det_y, det_segment, tick_times, scale),
        "haar": steps((haar_frames - 1) / SOURCE_HZ, haar_x, haar_y, haar_segment, tick_times, scale),
    })


def read_haar(cohort, name):
    frames, xs, ys = [], [], []
    with (FEATURE_DIR / cohort / f"{name}.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            frames.append(int(row["frame"]))
            xs.append(float(row["midpoint_x_px"]) if row["midpoint_x_px"] else np.nan)
            ys.append(float(row["midpoint_y_px"]) if row["midpoint_y_px"] else np.nan)
    return np.array(frames), np.array(xs), np.array(ys)


def symbolize(dx, dy, tau, large=None):
    """Tan and Rong's rule: stationary if both changes are small, else the dominant axis.

    With ``large``, a dominant change above that cutoff maps to the large symbol (index + 5).
    """
    out = np.full(dx.shape, MISSING)
    ok = np.isfinite(dx) & np.isfinite(dy)
    ax, ay = np.abs(np.nan_to_num(dx)), np.abs(np.nan_to_num(dy))
    size = np.maximum(ax, ay)
    moving = ok & (size > tau)
    horizontal = ax >= ay
    direction = np.where(horizontal, np.where(dx > 0, 1, 0), np.where(dy > 0, 2, 3))
    if large is not None:
        direction = direction + np.where(size > large, len(SYMBOLS), 0)
    out[ok] = SYMBOLS.index("S")
    out[moving] = direction[moving]
    return out


def alphabet(large):
    return [*SYMBOLS, *(LARGE_NAMES if large is not None else ())]


# ------------------------------------------------------------------------------ windows

RECORDINGS = {}


def recordings(cohort):
    if cohort not in RECORDINGS:
        paths = sorted((FLOW_DIR / cohort).glob("*.csv"))
        if not paths:
            raise ValueError(f"No optical-flow tracks in {FLOW_DIR / cohort}. Run `python -m src track` first.")
        RECORDINGS[cohort] = [load_recording(cohort, path) for path in paths]
    return RECORDINGS[cohort]


def all_windows(recording, tracker, tau, large):
    symbols = symbolize(*recording["steps"][tracker], tau, large)
    observations = sliding_window_view(symbols, STEPS)
    ticks = sliding_window_view(recording["classes"], STEPS + 1)
    return observations, ticks, ticks[:, STEPS // 2]


@lru_cache(maxsize=None)
def training_windows(tracker, tau, large, gaps):
    out = {c: [] for c in range(3)}
    for recording in recordings("train"):
        observations, ticks, centre = all_windows(recording, tracker, tau, large)
        index = np.arange(len(observations))
        usable = (observations == MISSING).sum(axis=1) <= gaps
        for gesture in (0, 1):
            share = (ticks == gesture).mean(axis=1)
            keep = usable & (centre == gesture) & (share >= 0.5) & (index % TRAIN_STRIDE == 0)
            out[gesture].append(observations[keep])
        # Every tick in a negative training example must have a known non-target label.
        quiet = (ticks == NONE).all(axis=1)
        keep = usable & quiet & (index % BACKGROUND_STRIDE == 0)
        out[NONE].append(observations[keep])
    return {c: np.concatenate(v) for c, v in out.items()}


@lru_cache(maxsize=None)
def evaluation_windows(cohort, tracker, tau, large):
    parts = []
    for number, recording in enumerate(recordings(cohort)):
        observations, _, centre = all_windows(recording, tracker, tau, large)
        starts = np.arange(0, len(observations), EVAL_STRIDE)
        starts = starts[centre[starts] >= 0]
        parts.append((observations[starts], centre[starts], np.full(len(starts), number), starts))
    observations, truth, recording, start = (np.concatenate(p) for p in zip(*parts))
    return dict(observations=observations, truth=truth, recording=recording, start=start,
                missing=(observations == MISSING).sum(axis=1))


# ------------------------------------------------------------------------------- models

def gesture_model(gesture, kind, symbols=len(SYMBOLS)):
    paper = PAPER_MODELS[gesture]
    index = [SYMBOLS.index(s) for s in paper.states]
    if kind == "strict":
        return DiscreteHMM(paper.initial, paper.transitions, np.eye(len(SYMBOLS))[index])
    emissions = np.full((3, symbols), 0.2 / (symbols - 1 - (symbols > len(SYMBOLS))))
    if symbols > len(SYMBOLS):
        # Each direction state starts with its small and large symbol equally likely.
        for state, symbol in enumerate(index):
            large = symbol + len(SYMBOLS) if symbol != SYMBOLS.index("S") else None
            emissions[state, symbol] = 0.8 if large is None else 0.4
            if large is not None:
                emissions[state, large] = 0.4
        emissions /= emissions.sum(axis=1, keepdims=True)
    else:
        emissions[range(3), index] = 0.8
        emissions /= emissions.sum(axis=1, keepdims=True)
    return DiscreteHMM(paper.initial, paper.transitions, emissions)


def background_model(states, data, symbols, restarts=3):
    best = None
    for seed in range(restarts):
        rng = np.random.default_rng(seed)
        transitions = np.full((states, states), 0.3 / (states - 1))
        np.fill_diagonal(transitions, 0.7)
        model = DiscreteHMM(np.full(states, 1 / states), transitions,
                            rng.dirichlet(np.full(symbols, 2.0), states)).fit(data)
        if best is None or model.history[-1][0] > best.history[-1][0]:
            best = model
    return best


@lru_cache(maxsize=None)
def train_models(tracker, tau, large, gaps, kind, background_states):
    data = training_windows(tracker, tau, large, gaps)
    symbols = len(alphabet(large))
    models = {}
    for number, gesture in enumerate(("Nod", "Shake")):
        model = gesture_model(gesture, kind, symbols)
        if kind == "strict":
            model.fit(data[number], pseudo_count=0.0, fix_emissions=True)
        else:
            model.fit(data[number], pseudo_count=1.0)
        models[gesture] = model
    if background_states:
        models["None"] = background_model(background_states, data[NONE], symbols)
    counts = {name: len(data[i]) for i, name in enumerate(CLASSES)}
    counts.update({f"{g}_used": models[g].history[-1][1] for g in ("Nod", "Shake")})
    return models, counts


def scores(models, observations):
    return np.stack([models[c].log_likelihood(observations) if c in models
                     else np.full(len(observations), -np.inf) for c in CLASSES])


def smooth(score, windows, width):
    """Average each class score over ``width`` neighbouring windows of the same recording.

    Neighbours are consecutive evaluation windows 0.2 s apart; the average never crosses a
    recording boundary. The centred average needs (width // 2) * 0.2 s of look-ahead.
    """
    if width == 1:
        return score
    if not np.isfinite(score).all():
        raise ValueError("Smoothing needs finite scores from every model.")
    recording, start = windows["recording"], windows["start"]
    follows = np.r_[False, (recording[1:] == recording[:-1]) & (start[1:] - start[:-1] == EVAL_STRIDE)]
    index = np.arange(len(start))
    first = np.maximum.accumulate(np.where(~follows, index, 0))
    ends = np.r_[~follows[1:], True]
    last = np.minimum.accumulate(np.where(ends, index, len(index))[::-1])[::-1]
    low, high = np.maximum(index - width // 2, first), np.minimum(index + width // 2, last)
    total = np.concatenate([np.zeros((score.shape[0], 1)), np.cumsum(score, axis=1)], axis=1)
    return (total[:, high + 1] - total[:, low]) / (high - low + 1)


def predict(score, available, rule, params):
    nod, shake, background = score
    if rule == "threshold":
        best = np.maximum(nod, shake)
        winner = np.where(nod > shake, 0, 1)
        detected = np.isfinite(best) & (nod != shake) & (best >= params["threshold"])
        prediction = np.where(detected, winner, NONE)
    else:
        prediction = np.argmax(np.stack([nod + params["nod_bias"], shake + params["shake_bias"], background]), axis=0)
    return np.where(available, prediction, NONE)


# ----------------------------------------------------------------------------- metrics

def confusion(truth, prediction):
    return np.bincount(truth * 3 + prediction, minlength=9).reshape(3, 3)


def per_class(matrix):
    tp = np.diag(matrix).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.nan_to_num(tp / matrix.sum(axis=0))
        recall = np.nan_to_num(tp / matrix.sum(axis=1))
        f1 = np.nan_to_num(2 * precision * recall / (precision + recall))
    return precision, recall, f1


def macro_f1(truth, prediction):
    return per_class(confusion(truth, prediction))[2].mean()


def tune(rule, score, available, truth):
    if rule == "threshold":
        best = np.maximum(score[0], score[1])
        finite = best[available & np.isfinite(best)]
        grid = np.unique(np.quantile(finite, np.linspace(0, 1, 401))) if len(finite) else np.array([])
        candidates = [{"threshold": t} for t in [-np.inf, *grid, np.inf]]
        return max(candidates, key=lambda p: macro_f1(truth, predict(score, available, rule, p)))

    def search(nods, shakes):
        options = [{"nod_bias": n, "shake_bias": s} for n in nods for s in shakes]
        return max(options, key=lambda p: macro_f1(truth, predict(score, available, rule, p)))

    coarse = search(np.arange(-20, 20.5, 1.0), np.arange(-20, 20.5, 1.0))
    fine = lambda centre: centre + np.arange(-1.0, 1.01, 0.1)
    return search(fine(coarse["nod_bias"]), fine(coarse["shake_bias"]))


def runs(mask, recording, start):
    """Count runs of consecutive True windows (adjacent starts in the same recording)."""
    follows = np.r_[False, (recording[1:] == recording[:-1]) & (start[1:] - start[:-1] == EVAL_STRIDE)]
    return int((mask & ~(np.r_[False, mask[:-1]] & follows)).sum())


def event_metrics(windows, prediction):
    """Treat each run of windows centred in the same gesture as one event; vote over its windows."""
    truth, recording, start = windows["truth"], windows["recording"], windows["start"]
    follows = np.r_[False, (recording[1:] == recording[:-1]) & (start[1:] - start[:-1] == EVAL_STRIDE)
                    & (truth[1:] == truth[:-1])]
    event_id = np.cumsum(~follows)
    totals, correct = Counter(), Counter()
    confusions = Counter()
    for event in np.unique(event_id[truth != NONE]):
        members = event_id == event
        gesture = int(truth[members][0])
        votes = Counter(int(p) for p in prediction[members] if p != NONE)
        guess = votes.most_common(1)[0][0] if votes else NONE
        totals[gesture] += 1
        correct[gesture] += guess == gesture
        confusions[gesture, guess] += 1
    none = truth == NONE
    false_alarms = runs(none & (prediction != NONE), recording, start)
    minutes = none.sum() * EVAL_STRIDE / TICK_HZ / 60
    return dict(
        nod_events=totals[0], shake_events=totals[1],
        nod_event_recall=correct[0] / max(totals[0], 1), shake_event_recall=correct[1] / max(totals[1], 1),
        event_accuracy=(correct[0] + correct[1]) / max(totals[0] + totals[1], 1),
        nod_called_shake=confusions[0, 1], shake_called_nod=confusions[1, 0],
        false_alarms_per_minute=false_alarms / minutes,
    )


def evaluate(models, variant, config, cohort):
    windows = evaluation_windows(cohort, variant["tracker"], config["tau"], config["large"])
    available = windows["missing"] <= variant["gaps"]
    score = smooth(scores(models, windows["observations"]), windows, config["width"])
    prediction = predict(score, available, variant["rule"], config["params"])
    matrix = confusion(windows["truth"], prediction)
    precision, recall, f1 = per_class(matrix)
    result = dict(cohort=cohort, windows=len(prediction), coverage=available.mean())
    for i, name in enumerate(CLASSES):
        result.update({f"{name}_precision": precision[i], f"{name}_recall": recall[i], f"{name}_f1": f1[i]})
    result["macro_f1"] = f1.mean()
    result.update(event_metrics(windows, prediction))
    return result, matrix


# ------------------------------------------------------------------------------ runner

def configurations(variant):
    larges = LARGES if variant.get("amplitude") else (None,)
    states = BACKGROUND_STATES if variant["rule"] == "background" else (0,)
    return [dict(tau=tau, large=large, background_states=n)
            for tau in TAUS for large in larges if large is None or large > tau for n in states]


def score_configuration(variant, config):
    """Train on the training cohort and tune the decision on validation for one setting."""
    models, counts = train_models(variant["tracker"], config["tau"], config["large"], variant["gaps"],
                                  variant["model"], config["background_states"])
    windows = evaluation_windows("validation", variant["tracker"], config["tau"], config["large"])
    available = windows["missing"] <= variant["gaps"]
    raw = scores(models, windows["observations"])
    best = None
    for width in (SMOOTHING_WIDTHS if variant.get("smoothing") else (1,)):
        score = smooth(raw, windows, width)
        params = tune(variant["rule"], score, available, windows["truth"])
        value = macro_f1(windows["truth"], predict(score, available, variant["rule"], params))
        if best is None or value > best["validation_macro_f1"]:
            best = dict(config, width=width, params={k: float(v) for k, v in params.items()},
                        validation_macro_f1=value, models=models, counts=counts)
    return best


def select(variant, pool):
    """Grid search on validation over every setting of the variant, in parallel."""
    results = pool.map(score_configuration, *zip(*[(variant, c) for c in configurations(variant)]))
    return max(results, key=lambda r: r["validation_macro_f1"])


def describe(model, large):
    return {"symbols": alphabet(large), "initial": model.initial.round(4).tolist(),
            "transitions": model.transitions.round(4).tolist(), "emissions": model.emissions.round(4).tolist()}


def run_soft(test=False):
    OUT.mkdir(parents=True, exist_ok=True)
    cohorts = ["validation", "test"] if test else ["validation"]
    rows, chosen = [], {}
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1)) as pool:
        for variant in VARIANTS:
            best = select(variant, pool)
            setting = {k: best[k] for k in ("tau", "large", "background_states", "width")}
            chosen[variant["name"]] = dict(variant, **setting, params=best["params"],
                                           validation_macro_f1=best["validation_macro_f1"],
                                           training_windows=best["counts"],
                                           models={k: describe(m, best["large"]) for k, m in best["models"].items()})
            for cohort in cohorts:
                result, matrix = evaluate(best["models"], variant, best, cohort)
                rows.append(dict(variant=variant["name"], **setting, **best["params"], **result))
                chosen[variant["name"]][f"{cohort}_confusion"] = matrix.tolist()
            print(f"selected {variant['name']}: " + ", ".join(f"{k}={v}" for k, v in setting.items())
                  + f", validation macro-F1={best['validation_macro_f1']:.3f}", flush=True)

    fields = list(dict.fromkeys(k for row in rows for k in row))
    suffix = "_with_test" if test else ""
    with (OUT / f"summary{suffix}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (OUT / f"selected_models{suffix}.json").write_text(json.dumps(chosen, indent=1, default=float) + "\n")

    for cohort in cohorts:
        print(f"\n{cohort.upper()}  (window F1 per class; events: recall by majority vote; FA = false alarms)")
        print(f"{'variant':28}{'cover':>6}{'Nod F1':>8}{'Shk F1':>8}{'None F1':>8}{'macroF1':>8}"
              f"{'NodEvt':>8}{'ShkEvt':>8}{'EvtAcc':>8}{'FA/min':>8}")
        for row in rows:
            if row["cohort"] == cohort:
                print(f"{row['variant']:28}{row['coverage']:6.0%}{row['Nod_f1']:8.3f}{row['Shake_f1']:8.3f}"
                      f"{row['None_f1']:8.3f}{row['macro_f1']:8.3f}{row['nod_event_recall']:8.0%}"
                      f"{row['shake_event_recall']:8.0%}{row['event_accuracy']:8.0%}"
                      f"{row['false_alarms_per_minute']:8.2f}")
    print(f"\nSaved {OUT}")


# ------------------------------------------------------------------ saved models

SAVED_EVALUATION = OUT / "corrected_evaluation.json"


def saved_model(parameters):
    """Rebuild an archived HMM. Its probability rows were saved to four decimals, so renormalize them."""
    rows = {key: np.asarray(parameters[key], float) for key in ("initial", "transitions", "emissions")}
    return DiscreteHMM(**{key: value / value.sum(axis=-1, keepdims=True) for key, value in rows.items()})


def run_saved_evaluation():
    """Score the archived models with their frozen settings. No training, tuning, or file writes."""
    reference = json.loads(SAVED_EVALUATION.read_text())
    sources = reference["sources"]
    files = {}
    for name, digest in (("gesture_models", "gesture_file_sha256"), ("non_gesture_models", "non_gesture_file_sha256")):
        path = OUT / sources[name]
        if hashlib.sha256(path.read_bytes()).hexdigest() != sources[digest]:
            raise ValueError(f"{path} is not the archived file used for {SAVED_EVALUATION.name}. "
                             "Rerunning `soft` overwrites it; restore the archived copy.")
        files[name] = json.loads(path.read_text())

    print(f"{'variant':28}{'cohort':>11}{'acc':>7}{'allNone':>8}{'macroF1':>8}{'NodP':>6}{'NodR':>6}"
          f"{'ShkP':>6}{'ShkR':>6}{'NodEvt':>9}{'ShkEvt':>9}{'FA/min':>7}  confusion")
    mismatches = []
    for name, saved in reference["corrected"].items():
        variant = next(v for v in VARIANTS if v["name"] == name)
        chosen = files["gesture_models"][name]
        background = files["non_gesture_models"]["variants"][name]
        frozen = {key: chosen[key] for key in ("tau", "large", "width", "params")}
        if any(background[key] != value for key, value in frozen.items()):
            raise ValueError(f"The archived gesture and background settings differ for {name}.")
        models = {gesture: saved_model(chosen["models"][gesture]) for gesture in ("Nod", "Shake")}
        models["None"] = saved_model(background["models"]["None"])
        for cohort, expected in saved["cohorts"].items():
            result, matrix = evaluate(models, variant, frozen, cohort)
            same = matrix.tolist() == expected["window_confusion"]
            if not same:
                mismatches.append(f"{name} / {cohort}")
            events = ["{}/{}".format(round(result[f"{g}_event_recall"] * result[f"{g}_events"]), result[f"{g}_events"])
                      for g in ("nod", "shake")]
            print(f"{name:28}{cohort:>11}{np.trace(matrix) / matrix.sum():7.3f}{matrix[NONE].sum() / matrix.sum():8.3f}"
                  f"{result['macro_f1']:8.3f}{result['Nod_precision']:6.2f}{result['Nod_recall']:6.2f}"
                  f"{result['Shake_precision']:6.2f}{result['Shake_recall']:6.2f}{events[0]:>9}{events[1]:>9}"
                  f"{result['false_alarms_per_minute']:7.2f}  {'matches' if same else 'DIFFERS'}")
    if mismatches:
        raise ValueError(f"Confusion matrices differ from {SAVED_EVALUATION.name}: {', '.join(mismatches)}")
    count = sum(len(saved["cohorts"]) for saved in reference["corrected"].values())
    print(f"\nAll {count} confusion matrices match {SAVED_EVALUATION.name}. No files were written.")
    print("allNone is the accuracy of predicting None for every window.")
