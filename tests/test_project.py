import csv
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import libsumo as sumo
import numpy as np
from app import Console
from dqn import DQN
from ppo import PPO, discounted_advantages
from simulation import DEFAULT_PEDESTRIAN_PRIORITY_S, MIN_GREEN, Junction, PERIODS, STATES, demand
from traffic_csv import load_traffic_csv
from video_import import TurnTracker, VideoTraffic

class C04Test(unittest.TestCase):
    def test_video_gates_require_an_observed_inbound_crossing(self):
        tracker = TurnTracker((.35, .35, .65, .65), gate_margin=.18)
        for i, y in enumerate((.26, .28, .32, .35, .40, .45, .50, .55, .61, .67, .70)):
            tracker.update([(.49, y - .01, .51, y + .01)], i * .2)
        self.assertEqual(tracker.events, [(.28, "N", "S", 1.73)])
        tracker = TurnTracker((.35, .35, .65, .65), gate_margin=.18)
        for i, y in enumerate((.32, .35, .40, .45, .50, .55, .61, .67, .70)):
            tracker.update([(.49, y - .01, .51, y + .01)], i * .2)
        self.assertEqual(tracker.events, [])

    def test_video_turns_require_a_complete_track(self):
        tracker = TurnTracker((.35, .35, .65, .65))
        for i, y in enumerate((.31, .33, .35, .40, .45, .50, .55, .60, .65, .70, .75, .80)):
            tracker.update([(.49, y - .01, .51, y + .01)], i * .2)
        self.assertEqual(tracker.events, [(0, "N", "S", 1.8)])
        tracker.update([(.40, .48, .42, .50)], 5)
        tracker.update([(.37, .48, .39, .50)], 5.2)
        tracker.update([(.33, .48, .35, .50)], 5.4)
        tracker.update([(.28, .48, .30, .50)], 5.6)
        self.assertEqual(len(tracker.events), 1)

    def test_video_profile_uses_only_recorded_demand(self):
        program = Console()
        self.addCleanup(program.close)
        rows = [(4.0, "car", "N", "S"), (6.0, "car", "E", "N")]
        program.video_import.traffic = VideoTraffic(18, rows, [12.2, 15.4])
        state = program.start({"scenario": "video", "advisor": "agent", "mode": "signal"})
        self.assertEqual(state["duration"], 18)
        self.assertEqual(state["results"]["generated_cars"], 2)
        self.assertEqual(state["results"]["generated_pedestrians"], 0)
        self.assertEqual(program.env.rows, rows)
        self.assertEqual(state["clearance_result"]["simulation_exits"], [])
        while not state["done"]:
            state = program.step({"session": state["session"], "time": state["time"],
                                  "mode": "signal", "goal": "balanced", "command": "adopt"})
        exits = state["clearance_result"]["simulation_exits"]
        self.assertEqual(len(exits), 2)
        self.assertLess(exits[-1], state["time"])

    def test_track_csv_preserves_observed_times(self):
        program = Console()
        self.addCleanup(program.close)
        program.csv_traffic = load_traffic_csv(
            b"arrival_s,arm,exit,exit_s\r\n5,E,W,12\r\n2,N,S,8\r\n")
        state = program.start({"scenario": "video", "advisor": "agent", "import_source": "csv"})
        result = state["clearance_result"]
        self.assertEqual(program.env.rows, [(2, "car", "N", "S"), (5, "car", "E", "W")])
        self.assertEqual(program.csv_traffic.exit_times, [8, 12])
        self.assertEqual(result["last_arrival"], 5)
        self.assertEqual(result["simulation_exits"], [])

    def test_import_reports_chosen_simulation_and_video_replay(self):
        program = Console()
        self.addCleanup(program.close)
        program.csv_traffic = load_traffic_csv(
            b"arrival_s,arm,exit,exit_s,junction_entry_s\n"
            b"0,E,W,9,4\n2,W,E,12,6\n17,N,S,28,23\n19,S,N,30,25\n")
        state = program.start({"scenario": "video", "advisor": "agent", "import_source": "csv",
                               "goal": "clearance"})
        result = state["clearance_result"]
        self.assertEqual(program.env.initial_green, 1)
        self.assertEqual(program.env.decision, 1)
        self.assertEqual(program.clearance_plan.initial_green, 1)
        self.assertEqual(result["simulation_exits"], [])
        self.assertEqual(len(result["video_replay"]["exits"]), 4)
        self.assertEqual(result["video_replay"]["initial_green"], program.env.initial_green)
        self.assertEqual(result["video_replay"]["switches"], (15,))
        for key in ("queue_rule", "video_exits"):
            self.assertNotIn(key, result)
        while not state["done"]:
            state = program.step({"session": state["session"], "time": state["time"],
                                  "mode": "signal", "goal": "clearance", "command": "adopt"})
        self.assertEqual(len(state["clearance_result"]["simulation_exits"]), 4)
        self.assertEqual(state["clearance_result"]["simulation_exits"][-1], program.clearance_plan.exit_s)

    def test_count_csv_accepts_previous_video_export(self):
        payload = (b"date,start,end,arm,exit,pcu_per_hour,observed_count\n"
                   b",00:00:00,0:01:40,E,W,72,3\n")
        traffic = load_traffic_csv(payload)
        self.assertEqual(traffic.source, "csv_counts")
        self.assertEqual(traffic.duration, 100)
        self.assertEqual(len(traffic.rows), 3)
        self.assertEqual(traffic.exit_times, [])
        self.assertEqual(traffic.rows, load_traffic_csv(payload).rows)

    def test_track_csv_rejects_partial_exit_times(self):
        with self.assertRaisesRegex(ValueError, "exit_s"):
            load_traffic_csv(b"arrival_s,arm,exit,exit_s\n2,N,S,8\n5,E,W,\n")

    def test_source_balance(self):
        with (ROOT / "data" / "c04_turns.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        def arm_totals(start, field):
            return {arm: sum(int(row["pcu_per_hour"]) for row in rows
                             if row["start"] == start and row[field] == arm) for arm in "NESW"}
        self.assertEqual(arm_totals("11:00", "arm"), dict(N=1354, E=202, S=1428, W=228))
        self.assertEqual(arm_totals("17:45", "arm"), dict(N=1760, E=168, S=1575, W=438))
        self.assertEqual(arm_totals("11:00", "exit"), dict(N=1277, E=131, S=1453, W=351))
        self.assertEqual(arm_totals("17:45", "exit"), dict(N=1423, E=125, S=1660, W=733))

    def test_seeded_flow(self):
        for scenario in PERIODS:
            self.assertEqual(demand(scenario, 981, 900), demand(scenario, 981, 900))
            self.assertNotEqual(demand(scenario, 981, 900), demand(scenario, 982, 900))

    def test_signal_link_groups(self):
        root = ET.parse(ROOT / "network" / "c04.net.xml").getroot()
        for connection in root.findall("connection"):
            if connection.get("tl") != "C04":
                continue
            origin = connection.get("from")
            index = int(connection.get("linkIndex"))
            expected = 2 if origin.startswith(":") else (0 if origin[0] in "NS" else 1)
            for phase, state in enumerate(STATES):
                self.assertEqual(state[index] in "gG", phase == expected)

    def test_people_take_intended_crossing(self):
        seen = set()
        with Junction("release", 981, duration=240, drain=380) as env:
            for _ in range(120):
                if env.done:
                    break
                env.step(env.rule(event_priority=True))
                for pedestrian in sumo.person.getIDList():
                    road = sumo.person.getRoadID(pedestrian)
                    if road.startswith(":C04_c"):
                        expected = int(pedestrian[1])
                        self.assertEqual(road[-1], str(expected))
                        seen.add(expected)
            self.assertEqual(env.clearance_violations, 0)
        self.assertEqual(seen, {0, 1, 2, 3})

    def test_manual_controls_and_reject_stale(self):
        program = Console()
        self.addCleanup(program.close)
        state = program.start({"scenario": "release", "mode": "signal"})
        token = state["session"]
        with self.assertRaisesRegex(ValueError, "過期"):
            program.step({"session": token, "time": 5, "mode": "manual", "command": "adopt"})
        with self.assertRaisesRegex(ValueError, "不允許"):
            program.step({"session": token, "time": 0, "mode": "manual", "command": "manual", "target": 2})
        state = program.mode({"session": token, "time": 0, "mode": "manual"})
        self.assertEqual(state["time"], 0)
        for _ in range(3):
            state = program.step({"session": token, "time": state["time"], "mode": "manual", "command": "hold"})
        state = program.step({"session": token, "time": 15, "mode": "manual",
                              "command": "manual", "target": 2, "animate": True})
        self.assertEqual(state["time"], 20)
        self.assertIn("行人", state["log"][-1]["executed"])
        with self.assertRaisesRegex(ValueError, "過期"):
            program.step({"session": token, "time": 15, "mode": "manual", "command": "hold"})
        resumed = program.resume({"session": token, "mode": "manual", "time": 15})
        self.assertEqual(resumed["time"], 20)
        self.assertEqual(resumed["log"], state["log"])
        self.assertEqual([frame["time"] for frame in resumed["motion"]], [16, 17, 18, 19])

    def test_pedestrian_advisor_changes_trigger_after_minimum_green(self):
        program = Console()
        self.addCleanup(program.close)
        state = program.start({"scenario": "release", "advisor": "dqn_pedestrian"})
        env = program.env
        self.assertLess(env.pedestrian_priority_s, DEFAULT_PEDESTRIAN_PRIORITY_S)
        env.ped_oldest[0] = env.pedestrian_priority_s
        self.assertEqual(env.allowed(), (env.green,))
        env.t = MIN_GREEN[env.green]
        self.assertEqual(env.allowed(), (2,))
        self.assertIn("行人優先", state["advice"]["source"])
        original = program.mode({"session": state["session"], "time": env.t,
                                 "mode": "signal", "advisor": "dqn"})
        self.assertEqual(env.pedestrian_priority_s, DEFAULT_PEDESTRIAN_PRIORITY_S)
        self.assertIn(env.green, original["allowed"])

    def test_agent_changes_recommendation_without_advancing_simulation(self):
        program = Console()
        self.addCleanup(program.close)
        state = program.start({"scenario": "release", "seed": 981, "advisor": "agent", "goal": "venue"})

        def options():
            return {"session": state["session"], "time": state["time"], "mode": "signal"}

        for _ in range(25):
            state = program.step({**options(), "command": "adopt", "goal": "venue"})
        venue = state["advice"]["plan"]
        self.assertEqual(state["time"], 125)
        self.assertEqual(venue["target"], 1)
        state = program.mode({**options(), "goal": "pedestrian"})
        pedestrian = state["advice"]["plan"]
        self.assertEqual(venue["evidence"], pedestrian["evidence"])
        self.assertEqual(pedestrian["target"], 2)
        with self.assertRaisesRegex(ValueError, "已變更"):
            program.step({**options(), "command": "adopt", "goal": "venue"})
        state = program.step({**options(), "command": "adopt", "goal": "pedestrian"})
        self.assertEqual(state["feedback"]["before"], pedestrian["evidence"])
        self.assertEqual(state["feedback"]["after"]["time"], 130)
        self.assertEqual(state["feedback"]["after"]["stage"], "clearance")
        self.assertEqual(state["advice"]["target"], state["green"])
        self.assertEqual(program.log[-1]["after_time"], 130)

    def test_ppo_updates_toward_positive_advantage(self):
        model = PPO(47)
        state = np.ones(25, dtype=np.float32)
        mask = np.array([True, False, True])
        old = model.policy(state, (0, 2))
        rollout = [(state, mask, 0, np.log(old[0]), 1.0, 0.0),
                   (state, mask, 2, np.log(old[2]), -1.0, 0.0)]
        model.update(rollout)
        new = model.policy(state, (0, 2))
        self.assertGreater(new[0], old[0])
        self.assertEqual(new[1], 0.0)
        np.testing.assert_allclose(discounted_advantages([1], [0], bootstrap=2), [2.96])

    def test_ppo_advisor_uses_legal_probabilities_and_original_threshold(self):
        program = Console()
        self.addCleanup(program.close)
        state = program.start({"scenario": "release", "advisor": "ppo"})
        self.assertEqual(program.env.pedestrian_priority_s, DEFAULT_PEDESTRIAN_PRIORITY_S)
        for _ in range(12):
            advice = state["advice"]
            self.assertEqual(advice["source"], "PPO")
            self.assertEqual(advice["score_unit"], "%")
            self.assertIn(advice["target"], state["allowed"])
            self.assertAlmostEqual(sum(advice["scores"]), 100, places=2)
            for phase, score in enumerate(advice["scores"]):
                if phase not in state["allowed"]:
                    self.assertEqual(score, 0)
            state = program.step({"session": state["session"], "time": state["time"],
                                  "mode": "signal", "command": "adopt"})

    def test_checkpoint_honors_allowed_action(self):
        model = DQN().load(ROOT / "results" / "dqn.npz")
        with Junction("day", 981, duration=120, drain=250) as env:
            self.assertEqual(len(env.observation()), 25)
            while not env.done:
                action = model.choose(env.observation(), env.allowed())
                self.assertIn(action, env.allowed())
                env.step(action)
            self.assertEqual(env.results()["clearance_violations"], 0)

if __name__ == "__main__":
    unittest.main()
