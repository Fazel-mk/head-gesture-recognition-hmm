"""Discrete HMMs with scaled forward-backward and Baum-Welch training (Rabiner, 1989).

Observations are integer symbol indices of shape (sequences, time). The value -1 marks a
missing observation (no tracked displacement); its emission probability is 1 in every
state, which marginalizes it out of both the likelihood and the re-estimation.
"""

from dataclasses import dataclass, field

import numpy as np


MISSING = -1


def _normalize(counts, previous):
    """Rows with no expected counts (an unvisited state) keep their previous values."""
    total = counts.sum(axis=-1, keepdims=True)
    return np.where(total > 0, counts / np.where(total > 0, total, 1), previous)


def _emission_lookup(emissions, observations):
    """b[n, t, i] = P(o_nt | state i), with 1 for missing observations."""
    padded = np.hstack([emissions, np.ones((emissions.shape[0], 1))])
    index = np.where(observations == MISSING, emissions.shape[1], observations)
    return padded.T[index]


@dataclass
class DiscreteHMM:
    initial: np.ndarray       # (N,)
    transitions: np.ndarray   # (N, N), rows sum to one
    emissions: np.ndarray     # (N, M), rows sum to one
    history: list = field(default_factory=list)

    def __post_init__(self):
        self.initial = np.asarray(self.initial, float)
        self.transitions = np.asarray(self.transitions, float)
        self.emissions = np.asarray(self.emissions, float)
        n, m = self.emissions.shape
        if self.initial.shape != (n,) or self.transitions.shape != (n, n):
            raise ValueError("Inconsistent HMM parameter shapes.")
        for name, value in (("initial", self.initial), ("transitions", self.transitions),
                            ("emissions", self.emissions)):
            if np.any(value < 0) or not np.allclose(value.sum(axis=-1), 1):
                raise ValueError(f"{name} must contain probability distributions.")

    def _forward(self, b):
        """Scaled forward pass. Returns normalized alphas, scale factors, and log-likelihoods."""
        sequences, steps, states = b.shape
        alpha = np.empty((sequences, steps, states))
        scale = np.empty((sequences, steps))
        current = self.initial * b[:, 0]
        for t in range(steps):
            if t:
                current = (alpha[:, t - 1] @ self.transitions) * b[:, t]
            scale[:, t] = current.sum(axis=1)
            positive = scale[:, t, None] > 0
            # An impossible prefix stays impossible: keep zeros instead of 0/0.
            alpha[:, t] = np.where(positive, current / np.where(positive, scale[:, t, None], 1), 0)
        with np.errstate(divide="ignore"):
            log_likelihood = np.log(scale).sum(axis=1)
        return alpha, scale, log_likelihood

    def log_likelihood(self, observations):
        observations = np.atleast_2d(np.asarray(observations, int))
        return self._forward(_emission_lookup(self.emissions, observations))[2]

    def fit(self, observations, iterations=100, tolerance=1e-5, pseudo_count=1.0, fix_emissions=False):
        """Baum-Welch with Dirichlet pseudo-counts (MAP estimate).

        With ``fix_emissions`` only the start and transition probabilities are updated,
        which is the modified procedure of Tan and Rong (Sec. 3.3). Sequences that have zero
        probability under the current model cannot inform the update and are skipped.
        """
        observations = np.atleast_2d(np.asarray(observations, int))
        states, symbols = self.emissions.shape
        observed = observations != MISSING
        previous = -np.inf
        self.history = []
        for _ in range(iterations):
            b = _emission_lookup(self.emissions, observations)
            alpha, scale, log_likelihood = self._forward(b)
            usable = np.isfinite(log_likelihood)
            if not usable.any():
                raise ValueError("No training sequence has non-zero probability under the model.")
            alpha, scale, b = alpha[usable], scale[usable], b[usable]
            total = float(log_likelihood[usable].sum())
            self.history.append((total, int(usable.sum())))

            # Scaled backward pass; gamma = alpha * beta is already normalized per step.
            beta = np.ones_like(alpha)
            for t in range(alpha.shape[1] - 2, -1, -1):
                beta[:, t] = ((b[:, t + 1] * beta[:, t + 1]) @ self.transitions.T) / scale[:, t + 1, None]
            gamma = alpha * beta
            xi = np.einsum("nti,ij,ntj->ij", alpha[:, :-1], self.transitions,
                           b[:, 1:] * beta[:, 1:] / scale[:, 1:, None])

            self.initial = _normalize(gamma[:, 0].sum(axis=0) + pseudo_count, self.initial)
            self.transitions = _normalize(xi + pseudo_count, self.transitions)
            if not fix_emissions:
                counts = np.full((states, symbols), pseudo_count)
                mask = observed[usable]
                for k in range(symbols):
                    counts[:, k] += gamma[(observations[usable] == k) & mask].sum(axis=0)
                self.emissions = _normalize(counts, self.emissions)
            if abs(total - previous) <= tolerance * abs(total):
                break
            previous = total
        return self
