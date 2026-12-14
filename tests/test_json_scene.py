import json
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
import unittest

from scene_json import read_scene_json
from scene_network import (CSV_ARMS, executable, position_metrics, pedestrian_phase_options,
                           pedestrian_policy_rank, simulate_scene)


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

    def test_wait_average_only_counts_completed_pedestrians(self):
        trips = ET.fromstring("""<tripinfos>
          <personinfo id="p0"><walk arrival="2"/></personinfo>
          <personinfo id="p1"><walk arrival="2"/></personinfo>
          <personinfo id="p2"><walk arrival="-1"/></personinfo>
        </tripinfos>""")
        with TemporaryDirectory() as directory:
            positions = Path(directory) / "positions.xml"
            positions.write_text("""<fcd-export>
              <timestep time="0"><person id="p0" speed="0"/><person id="p2" speed="0"/></timestep>
              <timestep time="0.5"><person id="p0" speed="0.03"/><person id="p1" speed="0.1"/></timestep>
              <timestep time="1"><person id="p0" speed="1.2"/><person id="p1" speed="0"/></timestep>
            </fcd-export>""")
            metrics = position_metrics(trips, positions, 0)
            self.assertEqual(metrics["pedestrians_arrived"], 2)
            self.assertEqual(metrics["pedestrian_total_wait_s"], 1.5)
            self.assertEqual(metrics["pedestrian_mean_wait_s"], .75)
            self.assertIsNone(position_metrics(ET.fromstring("<tripinfos/>"), positions, 0)["pedestrian_mean_wait_s"])

    def test_vehicle_stops_reset_and_count_unfinished_vehicles(self):
        def vehicle(number, lane, speed):
            return f'<vehicle id="{number}" lane="{lane}" speed="{speed}"/>'

        with TemporaryDirectory() as directory:
            positions = Path(directory) / "positions.xml"
            frames = []
            for step in range(122):
                elements = vehicle(0, "in0_0", 0) + vehicle(1, "in1_0", 2 if step == 60 else 0)
                elements += vehicle(2, "out0_0", 0)
                frames.append(f'<timestep time="{step / 2}">{elements}</timestep>')
            positions.write_text("<fcd-export>" + "".join(frames) + "</fcd-export>")
            result = position_metrics(ET.fromstring("<tripinfos/>"), positions, 4)
        self.assertEqual(result["max_stop_s"], 61)
        self.assertEqual(result["over_60_count"], 1)
        self.assertEqual(result["vehicles_on_network"], 3)
        self.assertEqual(result["vehicles_not_seen"], 1)

    def test_shared_option_reuses_compatible_sumo_greens(self):
        moves = frozenset({(0, 2)})
        exclusive, shared = pedestrian_phase_options([(moves, "GGr")], {0: {1}, 2: {2}})
        self.assertEqual(exclusive, [(moves, "Grr"), (frozenset({(-1, 0), (-1, 2)}), "rGG")])
        self.assertEqual(shared, [(moves | {(-1, 0)}, "GGr"), exclusive[-1]])
        self.assertEqual(pedestrian_phase_options([(moves, "Grr")], {0: {1}, 2: {2}}), [exclusive])

    def test_policy_ranking_prefers_completion_before_total_stops(self):
        def result(cars, people, car_wait, pedestrian_wait):
            return {"arrived": cars, "pedestrians_arrived": people,
                    "vehicle_total_wait_s": car_wait, "pedestrian_total_wait_s": pedestrian_wait}

        a = result(85, 13, 10, 3)
        b = result(85, 15, 13, 6)
        c = result(85, 15, 16, 1)
        self.assertEqual(min([a, b, c], key=pedestrian_policy_rank), c)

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
        for strategy in ["agent", "baseline"]:
            self.assertEqual(result["comparison"][strategy]["pedestrians_arrived"], 1)
            self.assertIsNotNone(result["comparison"][strategy]["pedestrian_mean_wait_s"])
            self.assertGreaterEqual(result["comparison"][strategy]["max_stop_s"], 0)
            self.assertGreaterEqual(result["comparison"][strategy]["over_60_count"], 0)
