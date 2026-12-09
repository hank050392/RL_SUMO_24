"""Learn which signal schedules to verify first. SUMO decides which one wins."""

from itertools import product
import json
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).parent / "models" / "schedule_ranker.json"


def proposals(rows):
    times = sorted({int(row[0]) for row in rows})
    landmarks = {12, 18, 25, 35, 45, 55}
    for fraction in (.2, .45, .7, .9, 1.):
        second = times[round(fraction * (len(times) - 1))]
        landmarks.update((second - 4, second, second + 4))
    for initial, head, span in product((0, 1), sorted(landmarks), (19, 26, 34, 43, 53)):
        if 12 <= head <= 60:
            yield initial, (head, head + span)
            for tail in (20, 32, 45):
                yield initial, (head, head + span, head + span + tail)


def features(rows, initial, switches):
    arrivals = np.array([row[0] for row in rows])
    desired = np.array([int(row[2] in "EW") for row in rows])
    ready = arrivals + 4
    next_green = np.full(len(rows), np.inf)
    for index, (start, end) in enumerate(zip((0, *switches), (*switches, np.inf))):
        phase = (initial + index) % 2
        release = np.maximum(ready, start + (7 if index else 0))
        eligible = (desired == phase) & (release < end)
        next_green = np.minimum(next_green, np.where(eligible, release, np.inf))
    wait = np.where(np.isfinite(next_green), next_green - ready, 60)
    tail = arrivals + wait
    return [len(rows), arrivals[-1], desired.mean(), initial, len(switches),
            wait.mean(), np.max(wait), np.percentile(wait, 90),
            np.max(tail) - arrivals[-1], np.percentile(tail, 90) - arrivals[-1],
            np.count_nonzero(~np.isfinite(next_green)), switches[0],
            switches[-1] - arrivals[-1]]


def ranked_proposals(rows, limit=24):
    if not MODEL_PATH.exists():
        return []
    model = json.loads(MODEL_PATH.read_text())
    choices = list(proposals(rows))
    matrix = np.array([features(rows, *choice) for choice in choices])
    predictions = ((matrix - model["mean"]) / model["scale"]) @ model["weights"]
    return [choices[index] for index in np.argsort(predictions, kind="stable")[:limit]]
