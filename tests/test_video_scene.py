"""Vehicle positions can be replayed outside any rectangular route model."""
import json
import unittest

import numpy as np

from video_import import TurnTracker


class VideoSceneTest(unittest.TestCase):
    def test_off_axis_track_survives_and_can_be_serialized(self):
        tracker = TurnTracker(None)
        first = tracker.update([tuple(np.float32(x) for x in (.06, .08, .08, .10))], 0)
        second = tracker.update([tuple(np.float32(x) for x in (.08, .10, .10, .12))], .2)
        self.assertEqual(json.loads(json.dumps([first, second])),
                         [[[0, .07, .09]], [[0, .09, .11]]])
        self.assertEqual(tracker.events, [])
