"""Train and evaluate the schedule ranker on separate synthetic demand seeds."""

import json

import numpy as np

from clearance_planner import evaluate_schedule
from schedule_model import MODEL_PATH, features, proposals, ranked_proposals
from video_import import VideoTraffic


def make_traffic(seed):
    rng = np.random.default_rng(seed)
    count = int(rng.integers(15, 65))
    duration = int(rng.integers(50, 130))
    arms = rng.choice(list("NESW"), count, p=rng.dirichlet([2, 2, 2, 2]))
    arrivals = rng.beta(*rng.uniform(1, 4, 2), count) * duration
    rows = sorted((round(float(t), 2), "car", str(a), str(rng.choice([b for b in "NESW" if a != b])))
                  for t, a in zip(arrivals, arms))
    return VideoTraffic(duration, rows, [])


def main():
    inputs, labels = [], []
    rng = np.random.default_rng(919)
    for seed in range(32):
        traffic = make_traffic(seed)
        choices = list(proposals(traffic.rows))
        for index in rng.choice(len(choices), 45, replace=False):
            initial, switches = choices[index]
            _, score = evaluate_schedule(traffic, 981, switches, initial_green=initial)
            if score is not None:
                inputs.append(features(traffic.rows, initial, switches))
                labels.append(score[0] - traffic.rows[-1][0])
    matrix = np.asarray(inputs)
    mean, scale = matrix.mean(axis=0), matrix.std(axis=0).clip(min=1e-6)
    standardized = (matrix - mean) / scale
    weights = np.linalg.solve(standardized.T @ standardized + 10 * np.eye(matrix.shape[1]),
                              standardized.T @ labels)
    MODEL_PATH.write_text(json.dumps({"mean": mean.tolist(), "scale": scale.tolist(),
                                      "weights": weights.tolist()}, indent=2) + "\n")
    print(f"Trained on {len(labels)} schedules across 32 synthetic scenarios.", flush=True)

    ranked_wins, ties, random_wins = 0, 0, 0
    for seed in range(100, 112):
        traffic = make_traffic(seed)
        choices = list(proposals(traffic.rows))
        random = [choices[index] for index in rng.choice(len(choices), 24, replace=False)]
        ranked = ranked_proposals(traffic.rows)

        def best(candidates):
            outcomes = (evaluate_schedule(traffic, 981, switches, initial_green=initial)[1]
                        for initial, switches in candidates)
            return min((score[0] for score in outcomes if score is not None), default=float("inf"))

        learned, sampled = best(ranked), best(random)
        ranked_wins += learned < sampled
        ties += learned == sampled
        random_wins += learned > sampled
        print(seed, learned, sampled, flush=True)
    print(f"Held-out ranked/random/tied wins: {ranked_wins}/{random_wins}/{ties}", flush=True)


if __name__ == "__main__":
    main()
