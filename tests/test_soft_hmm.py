from itertools import product
import math
import unittest

import numpy as np

from src.soft_hmm import MISSING, DiscreteHMM


def brute_force(model, sequence):
    total = 0.0
    for path in product(range(len(model.initial)), repeat=len(sequence)):
        p = model.initial[path[0]]
        for t, (state, symbol) in enumerate(zip(path, sequence)):
            if t:
                p *= model.transitions[path[t - 1], state]
            if symbol != MISSING:
                p *= model.emissions[state, symbol]
        total += p
    return math.log(total) if total else -math.inf


def random_model(rng, states=3, symbols=5):
    return DiscreteHMM(rng.dirichlet(np.ones(states)), rng.dirichlet(np.ones(states), states),
                       rng.dirichlet(np.ones(symbols), states))


def sample(model, rng, count, length):
    out = np.empty((count, length), int)
    for n in range(count):
        state = rng.choice(len(model.initial), p=model.initial)
        for t in range(length):
            if t:
                state = rng.choice(len(model.initial), p=model.transitions[state])
            out[n, t] = rng.choice(model.emissions.shape[1], p=model.emissions[state])
    return out


class SoftHMMTests(unittest.TestCase):
    def test_forward_matches_enumeration_with_missing_symbols(self):
        rng = np.random.default_rng(0)
        model = random_model(rng)
        sequences = [[0, 4, 4, 2, 1, 3], [MISSING, 4, MISSING, 2, 2, MISSING], [MISSING] * 6]
        got = model.log_likelihood(sequences)
        for value, sequence in zip(got, sequences):
            self.assertAlmostEqual(value, brute_force(model, sequence), places=9)
        self.assertAlmostEqual(got[2], 0.0)

    def test_zero_probability_and_strict_emissions(self):
        strict = DiscreteHMM([0.4, 0.2, 0.4], [[0.7, 0.2, 0.1], [0.4, 0.2, 0.4], [0.1, 0.2, 0.7]],
                             np.eye(5)[[2, 4, 3]])  # Up, Stationary, Down
        self.assertEqual(strict.log_likelihood([[0] + [4] * 15])[0], -math.inf)
        self.assertAlmostEqual(strict.log_likelihood([[2, 4, 3]])[0], math.log(0.4 * 0.2 * 0.4))

    def test_baum_welch_never_decreases_likelihood_and_recovers_parameters(self):
        rng = np.random.default_rng(1)
        truth = DiscreteHMM([0.6, 0.4], [[0.9, 0.1], [0.2, 0.8]], [[0.7, 0.2, 0.1], [0.05, 0.15, 0.8]])
        data = sample(truth, rng, 400, 16)
        data[rng.random(data.shape) < 0.1] = MISSING
        model = DiscreteHMM([0.5, 0.5], [[0.6, 0.4], [0.4, 0.6]], [[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]])
        model.fit(data, iterations=200, pseudo_count=0.0, tolerance=1e-9)
        totals = [total for total, _ in model.history]
        self.assertTrue(all(b >= a - 1e-6 for a, b in zip(totals, totals[1:])))
        np.testing.assert_allclose(model.transitions, truth.transitions, atol=0.06)
        np.testing.assert_allclose(model.emissions, truth.emissions, atol=0.06)

    def test_fixed_emissions_reduce_to_transition_counts(self):
        strict = DiscreteHMM([0.4, 0.2, 0.4], np.full((3, 3), 1 / 3), np.eye(5)[[2, 4, 3]])
        data = [[2, 2, 4, 3], [4, 3, 3, 3], [0, 4, 4, 4]]  # The last sequence is off-axis.
        strict.fit(data, iterations=5, pseudo_count=0.0, fix_emissions=True)
        np.testing.assert_allclose(strict.initial, [0.5, 0.5, 0.0])
        np.testing.assert_allclose(strict.transitions[0], [0.5, 0.5, 0.0])
        np.testing.assert_allclose(strict.transitions[2], [0.0, 0.0, 1.0])
        np.testing.assert_array_equal(strict.emissions, np.eye(5)[[2, 4, 3]])
        self.assertEqual(strict.history[0][1], 2)


if __name__ == "__main__":
    unittest.main()
