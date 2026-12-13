import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.dataset import FIELDS, load_trials
from src.detector import clip_score, decide, scan
from src.evaluation import evaluate
from src.feature_extraction import Frame, save_track
from src.hmm_model import PAPER_MODELS, fit_model
from src.observations import Sample, encode_track


class PipelineTests(unittest.TestCase):
    def test_track_and_encoder_preserve_missing_frames(self):
        frames = [Frame(0, 100, 100), Frame(1 / 30, 100, 103), Frame(2 / 30, None, None),
                  Frame(3 / 30, 110, 110), Frame(4 / 30, 106, 110)]
        with TemporaryDirectory() as directory:
            track = Path(directory) / "track.csv"
            observations = Path(directory) / "symbols.csv"
            save_track(track, frames, {2: "Nod"})
            encode_track(track, observations, stationary_px=2)
            with observations.open(newline="") as file:
                rows = list(csv.DictReader(file))
        self.assertEqual([row["symbol"] for row in rows], ["", "U", "", "", "L"])
        self.assertEqual(rows[1]["label"], "Nod")

    def test_strict_model_rejects_off_axis_motion_and_reports_missing_windows(self):
        rows = [
            {"label": "Nod", "symbols": "U" * 8 + "D" * 8, "issue": ""},
            {"label": "Nod", "symbols": "L" * 16, "issue": ""},
        ]
        nod, counts = fit_model("Nod", rows)
        self.assertEqual(counts["training_windows"], 1)
        self.assertEqual(counts["off_axis_training_windows"], 1)
        models = {**PAPER_MODELS, "Nod": nod}
        tallies, results = evaluate(models, [rows[0], {"label": "Nod", "symbols": "UDLR" * 4, "issue": ""},
                                            {"label": "Shake", "symbols": "", "issue": "tracking_gap"}], -100)
        self.assertEqual(tallies["Nod", "Nod"], 1)
        self.assertEqual(tallies["Shake", "Unavailable"], 1)
        self.assertEqual(results[1]["reason"], "zero_likelihood")

    def test_window_scan_and_prompted_scoring_use_the_same_motion(self):
        positions = [100 + 4 * (index if index <= 8 else 16 - index) for index in range(17)]
        samples = [Sample(1 + index, 100, y) for index, y in enumerate(positions)]
        self.assertEqual(list(scan(samples, PAPER_MODELS, -100)), [(1, 9, 17, "Nod")])
        self.assertEqual(decide(clip_score(samples, PAPER_MODELS), -100), ("Nod", ""))
        samples[8] = Sample(9, None, None)
        self.assertEqual(list(scan(samples, PAPER_MODELS, -100)), [])
        self.assertEqual(clip_score(samples, PAPER_MODELS)[2], "Unavailable")

    def test_prompted_manifest_rejects_participant_overlap(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "trials.csv"
            (root / "training.mp4").touch()
            (root / "test.mp4").touch()
            with manifest.open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(FIELDS)
                writer.writerow(["A", "train", "Nod", "training.mp4", "0.7"])
                writer.writerow(["A", "test", "Nod", "test.mp4", ""])
            with self.assertRaisesRegex(ValueError, "appears in more than one split"):
                load_trials(manifest)
