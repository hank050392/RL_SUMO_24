"""Estimate a replay baseline from observed junction entries."""

from itertools import groupby
from math import ceil, floor

from clearance_planner import planned_target
from simulation import ARMS, Junction, MIN_GREEN


def infer_schedule(traffic):
    evidence = []
    for (_, arm, exit_arm, _), entry in zip(traffic.events, traffic.entries):
        # Right turns can be permitted separately from the through phase.
        if entry is not None and (ARMS.index(arm) - ARMS.index(exit_arm)) % 4 != 1:
            evidence.append((entry, int(arm in "EW")))
    groups = [(phase, [time for time, _ in observations])
              for phase, observations in groupby(sorted(evidence), key=lambda item: item[1])]
    if len(groups) < 2 or any(len(times) < 2 for _, times in groups):
        return None

    switches = []
    green_start = 0
    for (old_phase, old_entries), (_, new_entries) in zip(groups, groups[1:]):
        # The controller needs seven seconds for yellow and all-red. Subtract
        # one more second for the first vehicle to enter the observed box.
        request = floor(new_entries[0] - 8)
        if request < max(floor(old_entries[-1]) - 2, green_start + MIN_GREEN[old_phase]):
            return None
        switches.append(request)
        green_start = request + 7
    return groups[0][0], tuple(switches)


def replay_reference(traffic, seed, schedule, missing_arm=""):
    initial, switches = schedule
    recovery_at = ceil(max(traffic.exit_times))
    with Junction("video", seed, duration=traffic.duration, rows=traffic.rows,
                  decision=1, initial_green=initial, missing_arm=missing_arm) as env:
        actual = []
        while not env.done:
            target = env.rule() if env.t >= recovery_at else planned_target(env, switches)
            if env.stage == "green" and target != env.green and env.t < recovery_at:
                actual.append(env.t)
            env.step(target)
        stats = env.results()
        if actual != list(switches) or any(stats[key] for key in (
                "collision_vehicle_events", "clearance_violations", "teleports")):
            return None
        return {
            "exits": sorted(env.junction_exits.values()), "stop_s": stats["vehicle_stop_s"],
            "switches": switches, "initial_green": initial, "recovery_at": recovery_at,
        }
