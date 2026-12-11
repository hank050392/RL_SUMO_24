"""Offline SUMO search for clearing a known set of imported arrivals."""

from dataclasses import dataclass

from simulation import Junction
from schedule_model import ranked_proposals

MAX_PLANNING_DURATION = 300
MAX_PLANNING_CARS = 400


@dataclass(frozen=True)
class ClearancePlan:
    initial_green: int
    switches: tuple
    exit_s: int
    candidates: int

    def target(self, env):
        return planned_target(env, self.switches)


def planned_target(env, switches):
    legal = env.allowed()
    if len(legal) == 1:
        return legal[0]
    return 1 - env.green if env.t in switches else env.green


def evaluate_schedule(traffic, seed, switches, policy=None, decision=1, initial_green=0, missing_arm=""):
    actual = []
    with Junction("video", seed, duration=traffic.duration, rows=traffic.rows,
                  decision=decision, initial_green=initial_green, missing_arm=missing_arm) as env:
        while not env.done:
            target = policy(env) if policy else planned_target(env, switches)
            if target != env.green and env.stage == "green":
                actual.append(env.t)
            env.step(target)
        stats = env.results()
        valid = (len(env.junction_exits) == len(traffic.rows)
                 and not any(stats[key] for key in (
                     "collision_vehicle_events", "clearance_violations", "teleports")))
        score = (max(env.junction_exits.values()), stats["vehicle_stop_s"]) if valid else None
    return tuple(actual), score


def find_clearance_plan(traffic, seed, reactive_target, initial_green=0, missing_arm=""):
    """Compare legal schedules using the entire recorded arrival trace."""
    if traffic.duration > MAX_PLANNING_DURATION or len(traffic.rows) > MAX_PLANNING_CARS:
        return None

    runs = {}

    queued, _ = evaluate_schedule(traffic, seed, (), Junction.rule, initial_green=initial_green, missing_arm=missing_arm)
    reactive, _ = evaluate_schedule(traffic, seed, (), reactive_target, initial_green=initial_green, missing_arm=missing_arm)

    def test(switches):
        if switches not in runs:
            runs[switches] = evaluate_schedule(traffic, seed, switches, initial_green=initial_green, missing_arm=missing_arm)

    for switches in (queued, reactive, ()):
        test(switches)
    for head in range(10, min(61, max(22, traffic.duration)), 10):
        for length in (20, 35, 45, 50):
            second = head + length
            for third_gap in (20, 30, 45):
                test((head, second, second + third_gap))

    for initial, switches in ranked_proposals(traffic.rows):
        if initial == initial_green:
            test(switches)

    def best():
        return sorted((score, actual) for actual, score in runs.values() if score is not None)

    for _ in range(4):
        leaders = list(dict.fromkeys(best()))[:4]
        for _score, switches in leaders:
            for index, current in enumerate(switches):
                for shift in (-10, -5, -2, -1, 1, 2, 5, 10):
                    moved = current + shift
                    if moved >= 0 and moved not in switches:
                        test(tuple(sorted((*switches[:index], moved, *switches[index + 1:]))))
                test(switches[:index] + switches[index + 1:])

    ranked = best()
    if not ranked:
        return None
    (exit_s, _), switches = ranked[0]
    return ClearancePlan(initial_green, switches, exit_s, len(runs))
