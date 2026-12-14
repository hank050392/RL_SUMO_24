import json
from pathlib import Path
import unittest

from scene_json import read_scene_json
from scene_network import CSV_ARMS, executable, simulate_scene


class JsonSceneTest(unittest.TestCase):
    def test_stadium_import_retains_lane_and_pedestrian_data(self):
        payload = (Path(__file__).resolve().parents[1] / "data" / "c04_stadium_release.json").read_bytes()
        scene = read_scene_json(payload)
        self.assertEqual(scene["lanes"], [[3, 3], [2, 2], [3, 3], [2, 2]])
        self.assertEqual(len(scene["crosswalks"]), 4)
        self.assertEqual(len(scene["vehicles"]), 1026)
        self.assertEqual(len(scene["pedestrians"]), 238)

    def test_only_configured_crosswalks_can_receive_pedestrians(self):
        data = {"version": 1, "junction": {"lanes": dict.fromkeys("SENW", [2, 2]), "crosswalks": ["E"]},
                "vehicles": [{"arrival_s": 0, "from": "N", "to": "S"}],
                "pedestrians": [{"arrival_s": 3, "crosswalk": "N"}]}
        with self.assertRaisesRegex(ValueError, "指定的行穿線"):
            read_scene_json(json.dumps(data).encode())

    def test_sumo_renders_pedestrians_and_keeps_imported_lane_counts(self):
        try:
            executable("sumo")
            executable("netconvert")
        except ValueError as error:
            self.skipTest(str(error))
        data = {"version": 1,
                "junction": {"lanes": {"N": [3, 3], "S": [3, 3], "E": [2, 2], "W": [2, 2]},
                             "crosswalks": list("SENW")},
                "vehicles": [{"arrival_s": 0, "from": "N", "to": "S"},
                             {"arrival_s": 2, "from": "W", "to": "E"}],
                "pedestrians": [{"arrival_s": 1, "crosswalk": "N"}]}
        layout = read_scene_json(json.dumps(data).encode())
        result = simulate_scene({"aspect": 1, "arms": CSV_ARMS, "json_layout": layout}, {})
        self.assertEqual(result["lane_counts"], layout["lanes"])
        self.assertEqual(result["pedestrians"], 1)
        self.assertTrue(any(frame[2] for frame in result["frames"]))
        self.assertTrue(any(phase["pedestrian"] for phase in result["phases"]))
        self.assertEqual(result["arrived"], 2)
