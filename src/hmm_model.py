"""Train and score the strict three-state Nod and Shake HMMs."""

from collections import Counter
from dataclasses import dataclass
import math


GESTURES = ("Nod", "Shake")


@dataclass(frozen=True)
class HMM:
    states: str
    initial: tuple
    transitions: tuple

    def log_likelihood(self, observations):
        if not observations or any(symbol not in self.states for symbol in observations):
            return -math.inf

        # A fixed emission of 1 or 0 makes each possible observation identify its state.
        # The forward sum therefore has just one path with any chance of contributing.
        path = [self.states.index(symbol) for symbol in observations]
        probabilities = [self.initial[path[0]]]
        for previous, current in zip(path, path[1:]):
            probabilities.append(self.transitions[previous][current])
        if 0 in probabilities:
            return -math.inf
        return sum(math.log(probability) for probability in probabilities)


# Sec. 3.3 prints the vertical and horizontal emission matrices under opposite headings.
# Preserve the states described in Sec. 3.2 and keep the stationary state in the middle.
PAPER_INITIAL = (0.4, 0.2, 0.4)
PAPER_MODELS = {
    "Nod": HMM("USD", PAPER_INITIAL, ((0.7, 0.2, 0.1), (0.4, 0.2, 0.4), (0.1, 0.2, 0.7))),
    "Shake": HMM("LSR", PAPER_INITIAL, ((0.6, 0.2, 0.2), (0.4, 0.2, 0.4), (0.2, 0.2, 0.6))),
}


def fit_model(gesture, train):
    paper = PAPER_MODELS[gesture]
    initial = Counter()
    transitions = Counter()
    used = 0
    unsupported = 0
    for row in train:
        if row["label"] != gesture or row["issue"]:
            continue
        symbols = row["symbols"]
        if any(symbol not in paper.states for symbol in symbols):
            unsupported += 1
            continue
        initial[symbols[0]] += 1
        transitions.update(zip(symbols, symbols[1:]))
        used += 1
    if not used:
        raise ValueError(f"No training windows are compatible with the strict {gesture} emissions.")

    # With these emissions the state path is known, so counts give the same update
    # as Baum–Welch. An unobserved transition row has no data, so use its paper values.
    fitted_rows = []
    fallback = []
    for state, paper_row in zip(paper.states, paper.transitions):
        counts = [transitions[state, following] for following in paper.states]
        total = sum(counts)
        if total:
            fitted_rows.append(tuple(count / total for count in counts))
        else:
            fitted_rows.append(paper_row)
            fallback.append(state)
    model = HMM(paper.states, tuple(initial[state] / used for state in paper.states), tuple(fitted_rows))
    return model, {"training_windows": used, "off_axis_training_windows": unsupported, "paper_fallback_states": fallback}
