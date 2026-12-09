"""Train DQN and PPO under the same decision budget and evaluate on matched traffic."""
import argparse
from collections import deque
import csv
import json
from pathlib import Path

import numpy as np

from dqn import DQN
from ppo import PPO, discounted_advantages
from simulation import DEFAULT_PEDESTRIAN_PRIORITY_S, Junction, PERIODS

RESULTS = Path(__file__).resolve().parent / "results"
POLICIES = ("fixed", "queue", "event", "dqn", "dqn_pedestrian", "ppo")
THRESHOLD_VALIDATION_SEEDS = (721, 722, 723)

def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def run(profile, seed, policy, model=None, duration=900, drain=450,
        pedestrian_priority_s=DEFAULT_PEDESTRIAN_PRIORITY_S):
    with Junction(profile, seed, duration, drain, pedestrian_priority_s) as env:
        while not env.done:
            if policy == "fixed":
                action = env.fixed()
            elif policy in ("queue", "event"):
                action = env.rule(event_priority=policy == "event")
            else:
                action = model.choose(env.observation(), env.allowed())
            env.step(action, enforce=policy != "fixed")
        return env.results(), env.history

def objective(result):
    return (result["vehicle_stop_s"] + 1.5 * result["pedestrian_stop_s"] + 0.65 * result["west_peak_queue"]
            + 120 * result["unfinished_cars"] / max(1, result["generated_cars"])
            + 180 * result["unfinished_pedestrians"] / max(1, result["generated_pedestrians"]))

def validate(model, policy="dqn"):
    return float(np.mean([objective(run(profile, 710 + index, policy, model, 420, 300)[0])
                          for index, profile in enumerate(PERIODS)]))

def train(episodes, seed):
    model = DQN(seed)
    rng = np.random.default_rng(seed + 9)
    buffer = deque(maxlen=18000)
    history = []
    best = float("inf")
    steps = 0
    for episode in range(1, episodes + 1):
        profile = PERIODS[(episode - 1) % len(PERIODS)]
        epsilon = max(0.05, 0.92 * np.exp(-episode / (episodes / 4)))
        losses = []
        with Junction(profile, 3000 + episode, 420, 300) as env:
            while not env.done:
                state = env.observation()
                allowed = env.allowed()
                action = model.choose(state, allowed, epsilon)
                reward = env.step(action)
                steps += 1
                next_mask = [action_id in env.allowed() for action_id in range(3)]
                buffer.append((state, action, reward, env.observation(), env.done, next_mask))
                if len(buffer) >= 96 and env.t % 10 == 0:
                    batch = [buffer[i] for i in rng.choice(len(buffer), size=64, replace=False)]
                    losses.append(model.update(batch))
            score = objective(env.results())
        validation = None
        if episode == 1 or episode % 5 == 0 or episode == episodes:
            validation = validate(model)
            if validation < best:
                model.save(RESULTS / "dqn.npz")
                best = validation
            print(f"episode {episode:3d} | validation cost {validation:7.2f}", flush=True)
        history.append({"episode": episode, "scenario": profile, "epsilon": round(epsilon, 5),
                        "mean_huber": round(float(np.mean(losses)), 5) if losses else "",
                        "training_cost": round(score, 3),
                        "validation_cost": round(validation, 3) if validation is not None else ""})
    write_csv(RESULTS / "training.csv", history)
    return steps

def train_ppo(step_budget, seed):
    model = PPO(seed)
    steps, episode, best_episode = 0, 0, 0
    best = float("inf")
    history, rollout = [], []
    while steps < step_budget:
        episode += 1
        profile = PERIODS[(episode - 1) % len(PERIODS)]
        trajectory, rewards, values = [], [], []
        with Junction(profile, 3000 + episode, 420, 300) as env:
            while not env.done and steps < step_budget:
                state, allowed = env.observation(), env.allowed()
                action, logp, value = model.sample(state, allowed)
                trajectory.append((state, np.isin(np.arange(3), allowed), action, logp))
                rewards.append(env.step(action))
                values.append(value)
                steps += 1
            complete = env.done
            bootstrap = 0.0 if complete else model.value(env.observation())
            score = objective(env.results()) if complete else None
        advantages = discounted_advantages(rewards, values, bootstrap)
        rollout.extend((*transition, advantage, advantage + value)
                       for transition, advantage, value in zip(trajectory, advantages, values))
        validation = None
        if episode == 1 or episode % 5 == 0 or steps == step_budget:
            model.update(rollout)
            rollout.clear()
            validation = validate(model, "ppo")
            if validation < best:
                model.save(RESULTS / "ppo.npz")
                best, best_episode = validation, episode
            print(f"PPO episode {episode:3d} | {steps:5d} steps | validation cost {validation:7.2f}",
                  flush=True)
        history.append({"episode": episode, "scenario": profile, "steps": steps,
                        "training_cost": round(score, 3) if score is not None else "",
                        "validation_cost": round(validation, 3) if validation is not None else ""})
    write_csv(RESULTS / "ppo_training.csv", history)
    return {"seed": seed, "steps": steps, "episodes": episode,
            "selected_checkpoint_episode": best_episode, "selected_validation_cost": round(best, 3)}


def select_pedestrian_threshold(model):
    candidates = []
    for threshold in (60, 80, DEFAULT_PEDESTRIAN_PRIORITY_S):
        runs = [run("release", seed, "dqn", model, pedestrian_priority_s=threshold)[0]
                for seed in THRESHOLD_VALIDATION_SEEDS]
        candidates.append({
            "threshold_s": threshold,
            "complete_runs": sum(result["clearance_s"] is not None for result in runs),
            "mean_peak_pedestrian_wait_s": float(np.mean([r["peak_pedestrian_wait_s"] for r in runs])),
            "mean_vehicle_stop_s": float(np.mean([r["vehicle_stop_s"] for r in runs])),
        })
    # Keep the default as a reference and select an earlier trigger for the variant.
    chosen = min(candidates[:2], key=lambda r: (-r["complete_runs"],
                                                r["mean_peak_pedestrian_wait_s"],
                                                r["mean_vehicle_stop_s"]))
    return {"threshold_s": chosen["threshold_s"], "scenario": "release",
            "validation_seeds": THRESHOLD_VALIDATION_SEEDS, "candidates": candidates}


def evaluate(model, ppo):
    threshold_selection = select_pedestrian_threshold(model)
    threshold = threshold_selection["threshold_s"]
    print(f"selected pedestrian priority trigger: {threshold} s", flush=True)
    rows, series = [], {}
    for profile in PERIODS:
        series[profile] = {}
        for seed in range(981, 989):
            for policy in POLICIES:
                priority_s = threshold if policy == "dqn_pedestrian" else DEFAULT_PEDESTRIAN_PRIORITY_S
                controller = ppo if policy == "ppo" else model
                result, history = run(profile, seed, policy, controller, pedestrian_priority_s=priority_s)
                rows.append({"scenario": profile, "seed": seed, "policy": policy, **result})
                if seed == 981:
                    series[profile][policy] = history
        print(f"evaluated {profile}: 8 paired seeds × {len(POLICIES)} methods", flush=True)
    write_csv(RESULTS / "runs.csv", rows)
    (RESULTS / "traces.json").write_text(json.dumps(series, separators=(",", ":")), encoding="utf-8")
    summary = []
    metrics = list(rows[0])[3:]
    for profile in PERIODS:
        fixed = [r for r in rows if r["scenario"] == profile and r["policy"] == "fixed"]
        for policy in POLICIES:
            selection = [r for r in rows if r["scenario"] == profile and r["policy"] == policy]
            record = {"scenario": profile, "policy": policy, "replications": len(selection)}
            for key in metrics:
                values = [r[key] for r in selection if r[key] is not None]
                record[key] = round(float(np.mean(values)), 3) if values else None
            record["clearance_successes"] = sum(r["clearance_s"] is not None for r in selection)
            paired = np.asarray([other["vehicle_stop_s"] - base["vehicle_stop_s"]
                                 for other, base in zip(selection, fixed)])
            record["paired_car_delta_s"] = round(float(np.mean(paired)), 3)
            record["vehicle_stop_sd_s"] = round(float(np.std([r["vehicle_stop_s"] for r in selection], ddof=1)), 3)
            summary.append(record)
    write_csv(RESULTS / "summary.csv", summary)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (RESULTS / "pedestrian_priority.json").write_text(json.dumps(threshold_selection, indent=2) + "\n", encoding="utf-8")
    return summary

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=105)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    RESULTS.mkdir(exist_ok=True)
    if not args.evaluate_only:
        steps = train(args.episodes, args.seed)
        train_ppo(steps, args.seed)
    evaluate(DQN(args.seed).load(RESULTS / "dqn.npz"),
             PPO(args.seed).load(RESULTS / "ppo.npz"))

if __name__ == "__main__":
    main()
