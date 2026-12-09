from datetime import datetime, timezone
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import Console
from camera import Detection, MOTORCYCLE, QueueTracker, VehicleDetector
from traffic_agent import TrafficAgent


class CameraTest(unittest.TestCase):
    def test_stationary_count_and_gap(self):
        tracker = QueueTracker()
        box = (0.3, 0.3, 0.4, 0.4)
        self.assertEqual(tracker.update([box], 1.0), ([], False))
        self.assertEqual(tracker.update([box], 2.0), ([], False))
        self.assertEqual(tracker.update([box], 3.1), ([box], True))
        moved = (0.36, 0.3, 0.46, 0.4)
        self.assertEqual(tracker.update([moved], 4.0), ([], True))
        self.assertEqual(tracker.update([moved], 8.0), ([], False))

    @unittest.skipUnless(find_spec("cv2"), "Optional camera dependencies")
    def test_camera_crop_adds_inside_motorcycles_and_keeps_outside_visible(self):
        import cv2
        import numpy as np

        detector = VehicleDetector.__new__(VehicleDetector)
        detector.cv, detector.np = cv2, np
        outside = Detection((0.70, 0.30, 0.80, 0.45), MOTORCYCLE, 0.60)
        crop_hit = Detection((0.30, 0.30, 0.60, 0.60), MOTORCYCLE, 0.40)
        detector.detect = lambda image: [outside] if image.shape[0] == 100 else [crop_hit]
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        contour = np.array([(0.3, 0.25), (0.5, 0.25), (0.5, 0.45), (0.3, 0.45)],
                           dtype=np.float32)
        detections = detector.observe(frame, contour)
        self.assertEqual([(d.label, inside) for d, inside in detections],
                         [(MOTORCYCLE, False), (MOTORCYCLE, True)])
        self.assertEqual(detections[0][0].box, outside.box)
        self.assertGreater(detections[1][0].box[1], 0.25)

    def test_camera_evidence_can_change_selected_phase(self):
        env = SimpleNamespace(
            t=20, queues=[12, 0, 0, 0], ped_oldest=[0] * 4, ped_queues=[0] * 4,
            green=0, stage="green", allowed=lambda: (0, 1, 2),
            observation=lambda: [], pressures=lambda: (9, 1, 0)
        )
        def camera(queue):
            return {"queue": queue, "kind": "live", "sequence": queue, "observed_at": "example"}
        agent = TrafficAgent()
        self.assertEqual(agent.plan(env, "venue", camera(0))["target"], 0)
        high = agent.plan(env, "venue", camera(8))
        self.assertEqual(high["target"], 1)
        self.assertEqual(high["candidates"][1]["camera_bonus"], 16)

    def test_console_honors_evidence_revisions(self):
        report = {"status": "ready", "queue": 4, "kind": "live", "sequence": 8,
                  "observed_at": datetime.now(timezone.utc).isoformat()}
        program = Console(SimpleNamespace(snapshot=lambda: dict(report)))
        self.addCleanup(program.close)
        state = program.start({"advisor": "agent", "goal": "venue"})
        args = {"session": state["session"], "time": state["time"], "mode": "signal",
                "advisor": "agent", "goal": "venue", "command": "adopt"}
        self.assertEqual(state["advice"]["plan"]["camera"]["queue"], 4)
        with self.assertRaises(ValueError):
            program.step({**args, "camera_sequence": 7})
        report.update(status="no_detections", queue=None)
        with self.assertRaises(ValueError):
            program.step({**args, "camera_sequence": 8})
        self.assertIsNone(program.mode(args)["advice"]["plan"]["camera"])
        report.update(status="ready", queue=4)
        program.mode(args)
        report["status"] = "stale"
        with self.assertRaises(ValueError):
            program.step({**args, "camera_sequence": 8})
        next_state = program.mode(args)
        self.assertIsNone(next_state["advice"]["plan"]["camera"])
        self.assertEqual(next_state["time"], 0)
