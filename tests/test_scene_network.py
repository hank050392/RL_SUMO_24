"""Exercise the generated network with real SUMO, including ring connections."""
import unittest

from scene_network import control_timeline, executable, simulate_scene, suggest_arms
from signal_planning import transitions, video_schedule

ARM_POINTS = [[.18, .24], [.52, .12], [.86, .39], [.76, .79], [.19, .76]]


def scene_for(arms):
    frames = []
    for sample in range(9):
        progress = sample / 8
        points = []
        for number, origin in enumerate(arms):
            destination = arms[(number + 1) % len(arms)]
            start, end = (origin, [.5, .5]) if progress <= .5 else ([.5, .5], destination)
            fraction = progress * 2 if progress <= .5 else progress * 2 - 1
            points.append([number, *(a + (b-a) * fraction for a, b in zip(start, end))])
        frames.append([sample / 2, points])
    return {"aspect": 1, "frames": frames}


class SceneNetworkTest(unittest.TestCase):
    def test_routes_generate_arbitrary_arm_suggestions(self):
        arms = ARM_POINTS[::2]
        self.assertEqual(len(suggest_arms(scene_for(arms), [.5, .5])), len(arms))

    def test_video_plan_requires_evidence_of_a_phase_change(self):
        phases = [(frozenset({(0, 1)}), "Gr"), (frozenset({(2, 0)}), "rG")]
        demand = [(0, 0, 1, t) for t in (3, 5, 8)] + [(10, 2, 0, t) for t in (21, 23, 27)]
        plan = video_schedule(phases, demand, 35, 60)
        self.assertEqual(list(transitions(plan))[:4],
                         [("Gr", 16), ("yr", 3), ("rr", 2), ("rG", 14)])
        self.assertIsNone(video_schedule(phases, demand[:3], 35, 60))
        no_change = [(0, 0, 1, t) for t in range(6)]
        self.assertIsNone(video_schedule(phases, no_change, 35, 60))

    def test_command_preserves_history_and_signal_clearance(self):
        default = [(0, "Gr"), (15, "yr"), (18, "rr"), (20, "rG")]
        phases = [(frozenset({(0, 1)}), "Gr"), (frozenset({(2, 0)}), "rG")]
        with self.assertRaisesRegex(ValueError, "7 秒"):
            control_timeline(default, phases, [[2, 1]], 100)
        controlled = control_timeline(default, phases, [[7, 1], [20, 0]], 100)
        self.assertEqual(controlled[:7],
                         [(0, "Gr"), (7, "yr"), (10, "rr"), (12, "rG"),
                          (20, "ry"), (23, "rr"), (25, "Gr")])
        self.assertEqual(default[1], (15, "yr"))

    def test_multilane_network_and_reward_comparison(self):
        try:
            executable("sumo")
            executable("netconvert")
        except ValueError as error:
            self.skipTest(str(error))
        arms = [[.5, .08], [.92, .5], [.5, .92], [.08, .5]]
        counts = [[3, 2], [3, 2], [3, 2], [3, 2]]
        result = simulate_scene(scene_for(arms), {"center": [.5, .5], "arms": arms, "lane_counts": counts})
        self.assertEqual(len(result["lanes"]), 20)
        self.assertEqual(len(result["lane_dividers"]), 12)
        self.assertTrue(all(len(approach["lane_ends"]) == 3 for approach in result["approaches"]))
        comparison = result["comparison"]
        self.assertEqual(comparison["baseline_type"], "fixed")
        self.assertFalse(comparison["recommended"])
        self.assertEqual(result["arrivals"], comparison["agent"]["arrivals"])
        self.assertTrue(result["decisions"])
        for item in (comparison["agent"], comparison["previous_reward"], comparison["baseline"]):
            self.assertEqual(item["arrived"], len(arms))
            self.assertGreater(item["last_exit_s"], 0)
        for item in (comparison["agent"], comparison["previous_reward"]):
            self.assertGreaterEqual(item["max_stop_s"], 0)
            self.assertLessEqual(item["over_60_count"], len(arms))

    def test_sumo_runs_a_y_junction_five_arms_and_roundabout(self):
        try:
            executable("sumo")
            executable("netconvert")
        except ValueError as error:
            self.skipTest(str(error))
        for arms, radius, lanes in [(ARM_POINTS[::2], 0, 6), (ARM_POINTS, 0, 10),
                                     (ARM_POINTS, .11, 15)]:
            with self.subTest(arms=len(arms), radius=radius):
                config = {"center": [.5, .5], "arms": arms, "ring_radius": radius}
                result = simulate_scene(scene_for(arms), config)
                self.assertEqual(len(result["lanes"]), lanes)
                self.assertEqual(result["vehicles"], len(arms))
                self.assertEqual(result["arrived"], len(arms))
                self.assertTrue(any(points for _, points in result["frames"]))
                self.assertEqual(len(result["crossings"]), len(arms))
                self.assertEqual(len(result["approaches"]), len(arms))
                if radius:
                    self.assertEqual(result["signals"], [])
                    self.assertIsNone(result["comparison"]["agent"])
                else:
                    self.assertGreater(result["comparison"]["training_episodes"], 1)
                    self.assertEqual(result["comparison"]["agent"]["arrived"], len(arms))
                    self.assertTrue(all(approach["links"] for approach in result["approaches"]))
                    self.assertTrue(any("y" in state for _, state in result["signals"]))
                    self.assertTrue(any("r" in state and "G" in state for _, state in result["signals"]))
