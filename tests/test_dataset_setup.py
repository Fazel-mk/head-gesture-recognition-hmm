import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.dataset import CCDB_GESTURES, load_labels, video_index
from src.exploration import conversation_split, verified_recordings
from src.feature_extraction import aligned_video_frames
from src.observations import Sample, at_twenty_fps, labelled_windows


class DatasetSetupTests(unittest.TestCase):
    def test_release_preference_preserves_camera_and_participant_order(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for release, name in [("CCDb-original", "P1-P2-part1-C1"),
                                  ("CCDb+", "P1_P2_part1_C1"), ("CCDb-original", "P1-P2-part1-C2")]:
                folder = root / "data/CCDb" / release
                folder.mkdir(parents=True, exist_ok=True)
                (folder / (name + ".mp4")).touch()
            videos = video_index(root)
            self.assertEqual(len(videos), 2)
            self.assertEqual(videos["P1_P2_part1_C1"].parent.name, "CCDb+")
            self.assertEqual(videos["P1_P2_part1_C2"].parent.name, "CCDb-original")
            self.assertNotIn("P2_P1_part1_C1", videos)

    def test_splits_use_both_people_across_parts_and_views(self):
        groups = {"train": ["P1", "P2"], "validation": ["P3"]}
        self.assertEqual(conversation_split("P1_P2_1502", "P2", groups), "train")
        for part, subject in [("part1", "P1"), ("part2", "P3")]:
            self.assertEqual(conversation_split(f"P1-P3-{part}", subject, groups), "cross_cohort")
        with self.assertRaises(ValueError):
            conversation_split("P1_P3_1502", "P3", {"train": ["P1", "P3"], "test": ["P1"]})

    def test_unknown_and_other_gesture_frames_cannot_make_background(self):
        samples = at_twenty_fps([Sample(f, 1, 1) for f in range(1, 26)])
        labels = dict.fromkeys(range(1, 26), "background")
        self.assertEqual(len(list(labelled_windows(samples, [], labels))), 1)
        labels[2] = "Turn"  # This frame is between two sampled positions.
        self.assertEqual(list(labelled_windows(samples, [], labels)), [])
        del labels[2]
        self.assertEqual(list(labelled_windows(samples, [], labels)), [])

    def test_missing_annotation_class_is_an_error(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            hg = root / "CCDb-HG"
            (hg / "annotations").mkdir(parents=True)
            video = {"name": "example", "fps": 30, "min_frame": 1, "max_frame": 2, "num_frames": 2}
            (hg / "videos_metadata.json").write_text(json.dumps({"videos": [video]}))
            partial = {g: [] for g in CCDB_GESTURES if g != "Shake"}
            (hg / "annotations/example_annotation_event.json").write_text(json.dumps(partial))
            with self.assertRaisesRegex(ValueError, "six CCDb-HG gesture classes"):
                load_labels(root, "example")


@unittest.skipUnless(os.environ.get("CCDB_ROOT"), "Set CCDB_ROOT to test the local CCDb release.")
class LocalDatasetTests(unittest.TestCase):
    def test_cohort_coverage_and_separation(self):
        root = Path(os.environ["CCDB_ROOT"])
        rows, excluded = verified_recordings(root)
        self.assertEqual((len(rows), len(excluded["unconfirmed"]), len(excluded["unavailable"])), (97, 8, 10))
        self.assertEqual(len({r["path"] for r in rows}), len(rows))
        groups = {}
        for row in rows:
            if row["cohort"] != "cross_cohort":
                people = row["session"].replace("-", "_").split("_")[:2]
                for person in people:
                    self.assertEqual(groups.setdefault(person, row["cohort"]), row["cohort"])
        self.assertEqual(len(groups), 22)

    def test_real_video_boundaries_and_sampling(self):
        import cv2
        import numpy as np

        root = Path(os.environ["CCDB_ROOT"])
        paths = video_index(root)
        for name, stride, first, last in [("P1_P2_1402_C1", 1, 1620, 1737),
                                         ("P20-P21-part1-C2", 2, 76, 106)]:
            with self.subTest(recording=name):
                fps, size, events, labels = load_labels(root, name)
                self.assertIn(("Nod", first, last), [(e.gesture, e.first, e.last) for e in events])
                self.assertEqual([labels[k] for k in (first, last)], ["Nod", "Nod"])
                self.assertNotEqual(labels.get(first - 1), "Nod")
                self.assertNotEqual(labels.get(last + 1), "Nod")
                selected = at_twenty_fps(list(range(1, size + 1)))
                self.assertEqual(selected, [1 + (3 * k + 1) // 2 for k in range(len(selected))])
                check = {1, 3, 4, first - 1, first, last, last + 1, size}
                path = paths[name.replace("-", "_")]
                source = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
                self.addCleanup(source.release)
                seen = set()
                for f, (timestamp, image) in enumerate(aligned_video_frames(path, fps, size), start=1):
                    if f in check:
                        self.assertAlmostEqual(timestamp, (f - 1) / fps, places=5)
                        self.assertTrue(source.set(cv2.CAP_PROP_POS_FRAMES, (f - 1) * stride))
                        ok, independent_image = source.read()
                        self.assertTrue(ok)
                        self.assertTrue(np.array_equal(image, independent_image))
                        seen.add(f)
                self.assertEqual(seen, check)
                self.assertEqual(f, size)
