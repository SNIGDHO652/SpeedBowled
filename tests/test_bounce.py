import unittest

import numpy as np

from app import BallDetection, detect_bounce_events


class BounceTests(unittest.TestCase):
    def events(self, positions, times=None, radii=None):
        n = len(positions)
        if times is None:
            times = np.arange(n) / 60
        if radii is None:
            radii = np.full(n, 8.0)
        detections = [
            BallDetection(i, t, 0, 0, r)
            for i, (t, r) in enumerate(zip(times, radii))
        ]
        return detect_bounce_events(
            np.asarray(times), np.asarray(positions), np.asarray(radii), detections
        )[0]

    def test_separate_headings_and_vertical_speeds_at_unequal_intervals(self):
        times = np.array([-0.05, -0.02, 0, 0.04, 0.1])
        for turn in (-1, 0, 1):
            positions = [
                t * np.array([0, 4, -10] if t < 0 else [5 * turn, -2, -5])
                for t in times
            ]
            event, = self.events(positions, times + 0.05)
            self.assertEqual(event["frame_index"], 2)
            self.assertAlmostEqual(event["lateral_movement_deg"], 45 * turn)
            self.assertAlmostEqual(event["vertical_speed_before_mps"], 4)
            self.assertAlmostEqual(event["vertical_speed_after_mps"], 2)
            self.assertAlmostEqual(event["coefficient_of_restitution"], 0.5)
            self.assertAlmostEqual(event["bounce_drop_pct"], 75)

    def test_pure_vertical_rebound_does_not_invent_heading_or_clip_drop(self):
        event, = self.events([(0, y, 3) for y in (0, 1, 2, 0, -2)])
        self.assertIsNone(event["lateral_movement_deg"])
        self.assertAlmostEqual(event["coefficient_of_restitution"], 2)
        self.assertAlmostEqual(event["bounce_drop_pct"], -300)

    def test_invalid_samples_gaps_and_depth_jumps_are_not_bounces(self):
        positions = [(0, y, 3) for y in (0, 1, 2, 1, 0)]
        self.assertFalse(self.events(positions, radii=[8, 1, 8, 8, 8]))
        self.assertFalse(self.events(positions, times=[0, 0.1, 0.2, 0.6, 0.7]))
        self.assertFalse(self.events(positions, times=[0, 0.1, 0.1, 0.2, 0.3]))
        self.assertFalse(self.events([(0, 0, y) for _, y, _ in positions]))

    def test_strongest_nearby_reversal_is_retained(self):
        positions = [(0, y, 3) for y in (0, 1, 2, 1, 0, 1, 3, 1, 0)]
        event, = self.events(positions)
        self.assertEqual(event["index"], 6)
        self.assertEqual(event["label"], "Bounce 1")
        separate = self.events(positions, np.arange(len(positions)) / 20)
        self.assertEqual([b["index"] for b in separate], [2, 6])
