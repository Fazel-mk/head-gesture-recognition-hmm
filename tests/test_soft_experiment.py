import unittest
from unittest.mock import patch

import numpy as np

from src.soft_experiment import (EVAL_STRIDE, NONE, SYMBOLS, alphabet, event_metrics, gesture_model, predict,
                                 resample, smooth, steps, symbolize, training_windows)
from src.soft_hmm import MISSING


class SoftExperimentTests(unittest.TestCase):
    def test_background_windows_stay_within_annotation_coverage(self):
        labels = np.full(33, NONE)
        labels[[0, -1]] = -1
        dx = np.zeros(32)
        dx[8] = 0.1
        recording = {"classes": labels, "steps": {"flow": (dx, np.zeros(32))}}
        training_windows.cache_clear()
        self.addCleanup(training_windows.cache_clear)
        with patch("src.soft_experiment.recordings", return_value=[recording]):
            windows = training_windows("flow", 0.01, None, 0)
        # Starts 0 and 16 touch unknown labels; start 8 is fully annotated.
        np.testing.assert_array_equal(windows[NONE], [[SYMBOLS.index("R")] + [SYMBOLS.index("S")] * 15])

    def test_symbols_follow_the_dominant_axis_and_keep_gaps(self):
        dx = np.array([0.001, 0.05, -0.05, 0.01, -0.01, 0.03, np.nan])
        dy = np.array([-0.002, 0.01, 0.0, 0.04, -0.04, 0.03, 0.0])
        got = "".join("?" if s == MISSING else SYMBOLS[s] for s in symbolize(dx, dy, 0.02))
        self.assertEqual(got, "SRLUDR?")  # An exact tie uses the horizontal axis.

    def test_amplitude_symbols_split_each_direction(self):
        dx = np.array([0.001, 0.03, -0.08, 0.0, 0.0])
        dy = np.array([0.0, 0.0, 0.0, 0.03, -0.08])
        names = alphabet(0.05)
        got = [names[s] for s in symbolize(dx, dy, 0.02, large=0.05)]
        self.assertEqual(got, ["S", "R", "L+", "U", "D+"])
        model = gesture_model("Nod", "soft", len(names))
        np.testing.assert_allclose(model.emissions.sum(axis=1), 1)
        up = model.emissions[0]
        self.assertAlmostEqual(up[names.index("U")], up[names.index("U+")])
        self.assertEqual(names[model.emissions[1].argmax()], "S")

    def test_smoothing_stays_inside_each_recording(self):
        score = np.array([[0.0, 3.0, 6.0, 9.0], [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
        windows = dict(recording=np.array([0, 0, 1, 1]), start=np.array([0, 4, 0, 4]))
        smoothed = smooth(score, windows, 3)
        np.testing.assert_allclose(smoothed[0], [1.5, 1.5, 7.5, 7.5])
        np.testing.assert_array_equal(smooth(score, windows, 1), score)
        gap = dict(recording=np.zeros(4, int), start=np.array([0, 4, 12, 16]))  # One window missing.
        np.testing.assert_allclose(smooth(score, gap, 3)[0], [1.5, 1.5, 7.5, 7.5])

    def test_resampling_never_bridges_a_track_break(self):
        times = np.arange(6) / 30
        x = np.array([0.0, 1.0, 2.0, 10.0, 11.0, 12.0])
        segment = np.array([0, 0, 0, 1, 1, 1])
        xs, _, ok, _ = resample(times, x, x, segment, np.array([0.0, 0.05, 0.08, 0.15]))
        np.testing.assert_array_equal(ok, [True, True, False, True])
        np.testing.assert_allclose(xs[[0, 1, 3]], [0.0, 1.5, 11.5])
        # A tick that falls exactly on a frame is valid, but the step into it crosses the break.
        dx, _ = steps(times, x, x, segment, np.arange(4) / 20, scale=2.0)
        np.testing.assert_allclose(dx, [0.75, np.nan, 0.75])

    def test_paper_models_put_each_direction_in_its_own_state(self):
        nod = gesture_model("Nod", "strict")
        self.assertEqual([SYMBOLS[i] for i in nod.emissions.argmax(axis=1)], list("USD"))
        soft = gesture_model("Shake", "soft")
        self.assertEqual([SYMBOLS[i] for i in soft.emissions.argmax(axis=1)], list("LSR"))
        self.assertTrue((soft.emissions > 0).all())

    def test_decision_rules_and_unavailable_windows(self):
        # Rows are the Nod, Shake and background models; columns are windows.
        score = np.array([[-10.0, -30.0, -5.0], [-12.0, -20.0, -50.0], [-9.0, -25.0, -11.0]])
        available = np.array([True, True, False])
        self.assertEqual(predict(score, available, "threshold", {"threshold": -15}).tolist(), [0, NONE, NONE])
        params = {"nod_bias": 0.0, "shake_bias": 0.0}
        self.assertEqual(predict(score, available, "background", params).tolist(), [NONE, 1, NONE])

    def test_events_vote_and_false_alarms_merge_adjacent_windows(self):
        truth = np.array([0, 0, 0, NONE, NONE, NONE, 1, 1])
        prediction = np.array([0, 1, 0, 0, 0, NONE, NONE, NONE])
        start = np.arange(8) * EVAL_STRIDE
        result = event_metrics(dict(truth=truth, recording=np.zeros(8, int), start=start), prediction)
        self.assertEqual((result["nod_events"], result["shake_events"]), (1, 1))
        self.assertEqual((result["nod_event_recall"], result["shake_event_recall"]), (1.0, 0.0))
        minutes = 3 * EVAL_STRIDE / 20 / 60
        self.assertAlmostEqual(result["false_alarms_per_minute"], 1 / minutes)


if __name__ == "__main__":
    unittest.main()
