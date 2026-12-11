"""Regression checks for routing imported demand through T junctions."""

from itertools import permutations
import unittest

from simulation import ARMS, Junction
from video_import import infer_missing_arm


class TopologyTest(unittest.TestCase):
    def test_auto_detects_each_t_orientation_from_bidirectional_routes(self):
        for missing in ARMS:
            with self.subTest(missing=missing):
                active = [arm for arm in ARMS if arm != missing]
                rows = [(0, "car", origin, destination)
                        for origin, destination in permutations(active, 2)] * 2
                self.assertEqual(infer_missing_arm(rows), missing)
                self.assertEqual(infer_missing_arm(rows[:5]), "")
                self.assertEqual(infer_missing_arm(rows + [(1, "car", active[0], missing)]), "")

    def test_every_t_network_routes_all_active_movements(self):
        for missing in ARMS:
            with self.subTest(missing=missing):
                active = [arm for arm in ARMS if arm != missing]
                rows = [(i * 3, "car", origin, destination) for i, (origin, destination)
                        in enumerate(permutations(active, 2))]
                with Junction("video", 981, duration=20, rows=rows, decision=1,
                              missing_arm=missing) as env:
                    self.assertIsNone(env.snapshot()["map_approaches"][ARMS.index(missing)])
                    while not env.done:
                        env.step(env.rule())
                    self.assertEqual(len(env.junction_exits), len(rows))
                    stats = env.results()
                    for metric in ("collision_vehicle_events", "clearance_violations", "teleports"):
                        self.assertEqual(stats[metric], 0)

    def test_t_network_rejects_demand_using_missing_arm(self):
        with self.assertRaisesRegex(ValueError, "T 字路口"):
            Junction("video", 981, rows=[(0, "car", "N", "S")], missing_arm="N")
