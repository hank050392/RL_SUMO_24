"""Compare C04 task objectives on the same simulated release demand."""
import json

import numpy as np

from dqn import DQN
from experiment import RESULTS, run, write_csv
from ppo import PPO
from simulation import Junction
from traffic_agent import GOALS, TrafficAgent

SEEDS = range(981, 989)


def main():
    agent = TrafficAgent(DQN().load(RESULTS / "dqn.npz"), PPO().load(RESULTS / "ppo.npz"))
    rows = []
    for seed in SEEDS:
        baseline, _ = run("release", seed, "event")
        rows.append({"seed": seed, "policy": "event", **baseline})
        fixed, _ = run("release", seed, "fixed")
        for key in ("generated_cars", "generated_pedestrians"):
            assert fixed[key] == baseline[key]
        rows.append({"seed": seed, "policy": "fixed", **fixed})
        for goal in GOALS:
            with Junction("release", seed) as env:
                while not env.done:
                    env.step(agent.plan(env, goal)["target"])
                result = env.results()
            for key in ("generated_cars", "generated_pedestrians"):
                assert result[key] == baseline[key]
            rows.append({"seed": seed, "policy": goal, **result})
    write_csv(RESULTS / "agent_runs.csv", rows)
    summary = []
    for policy in ("fixed", "event", *GOALS):
        runs = [row for row in rows if row["policy"] == policy]
        metrics = ("vehicle_stop_s", "pedestrian_stop_s", "west_peak_queue", "peak_pedestrian_wait_s")
        summary.append({"policy": policy, "runs": len(runs),
                        "cleared": sum(r["clearance_s"] is not None for r in runs),
                        "violations": sum(r["clearance_violations"] for r in runs),
                        **{metric: round(float(np.mean([r[metric] for r in runs])), 2)
                           for metric in metrics}})
    (RESULTS / "agent_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
