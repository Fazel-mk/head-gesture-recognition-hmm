import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from src.feature_batch import check_feature_file
from src.feature_extraction import eye_midpoint
from src.observations import TRACK_COLUMNS, Sample
from src.tracking_quality import measurements


class EyeTrackingTests(unittest.TestCase):
    def test_midpoint_uses_full_image_coordinates_and_positive_y_up(self):
        image = np.zeros((320, 400, 3), np.uint8)
        face, eyes = Mock(), Mock()
        face.detectMultiScale.return_value = [(20, 10, 100, 100)]
        eyes.detectMultiScale3.return_value = ([(25, 20, 30, 30), (120, 25, 30, 30),
                                                (115, 14, 30, 30)], [], [5, 6, 1])
        self.assertEqual(eye_midpoint(cv2, image, face, eyes), (139.5, 238.5))
        face.detectMultiScale.return_value = [(23, 14, 100, 100)]
        self.assertEqual(eye_midpoint(cv2, image, face, eyes), (145.5, 230.5))

    def test_ambiguous_face_and_unpaired_eyes_remain_missing(self):
        image = np.zeros((320, 400, 3), np.uint8)
        face, eyes = Mock(), Mock()
        box = (20, 10, 100, 100)
        for faces in [[], [box, box]]:
            face.detectMultiScale.return_value = faces
            self.assertEqual(eye_midpoint(cv2, image, face, eyes), (None, None))
        eyes.detectMultiScale3.assert_not_called()
        face.detectMultiScale.return_value = [box]
        for boxes in [[], [(25, 20, 30, 30)], [(25, 20, 30, 30), (35, 20, 30, 30)]]:
            eyes.detectMultiScale3.return_value = (boxes, [], [1] * len(boxes))
            self.assertEqual(eye_midpoint(cv2, image, face, eyes), (None, None))

    def test_sampled_file_alignment_missingness_and_bounds(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "track.csv"
            good = [(1, 0, 100, 100, "Nod"), (3, 2/30, "", "", ""), (4, .1, 97, 99, "")]
            for last, valid in [(good[-1], True), ((4, .1, "nan", 99, ""), False),
                                ((4, .1, 640, 99, ""), False), ((4, .1, 97, "", ""), False),
                                ((4, .2, 97, 99, ""), False), ((5, .1, 97, 99, ""), False)]:
                with path.open("w", newline="") as handle:
                    csv.writer(handle).writerows([TRACK_COLUMNS, *good[:2], last])
                args = (path, [1, 3, 4], 30, {1: "Nod"}, 640, 480)
                if valid:
                    self.assertEqual(check_feature_file(*args), 2)
                else:
                    with self.assertRaises(ValueError):
                        check_feature_file(*args)

    def test_motion_audit_never_connects_points_across_a_sampled_gap(self):
        points = [Sample(1, 100, 100), Sample(3, None, None),
                  Sample(4, 200, 100), Sample(6, 202, 100)]
        good, gaps, jumps = measurements(points, dict.fromkeys([1, 3, 4, 6], "Nod"), "Nod")
        self.assertEqual((good, gaps, jumps), ([1, 2], [1], [2.0]))
