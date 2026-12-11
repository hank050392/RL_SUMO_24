"""Offline Q-learning for clearance-time optimisation using SUMO episode returns."""
from collections import Counter, defaultdict
from random import Random

from signal_planning import ALL_RED, MIN_GREEN, YELLOW

TRANSITION = YELLOW + ALL_RED


def clearance_loss(metrics, total, horizon):
    """Rank unserved vehicles ahead of elapsed time under a common simulation horizon."""
    if metrics["last_exit_s"] is not None:
        # Prefer less waiting on an exact 0.5-second clearance tie.
        wait = metrics["mean_wait_s"] or 0
        return metrics["last_exit_s"] + .24 * wait / (wait + 10)
    arrivals = metrics["arrivals"]
    return horizon + 1 + (total - metrics["arrived"]) * (horizon + 1) + (
        sum(arrivals) / len(arrivals) / (horizon + 1) if arrivals else 1)


def revise_tail(schedule, phases, demand, switch_at, priority_seconds, others_seconds):
    """Preserve a timed prefix and follow it with a cycle serving all legal movements."""
    prefix, time = [], 0
    for state, duration in schedule:
        if time + duration + TRANSITION > switch_at:
            green = max(MIN_GREEN, round(switch_at - time - TRANSITION, 2))
            prefix.append((state, min(duration, green)))
            time += min(duration, green) + TRANSITION
            break
        prefix.append((state, duration))
        time += duration + TRANSITION

    remaining = Counter((a, b) for arrival, a, b, _ in demand if arrival >= time - 32)
    ordered = sorted(phases, key=lambda phase: -sum(remaining[move] for move in phase[0]))
    # Avoid closing, then immediately reopening, the exact same phase.
    if prefix and ordered[0][1] == prefix[-1][0]:
        state, green = prefix.pop()
        prefix.append((state, round(green + priority_seconds, 2)))
        ordered = ordered[1:] + ordered[:1]
    return tuple(prefix + [(state, priority_seconds if index == 0 else others_seconds)
                           for index, (_, state) in enumerate(ordered)] * 2)


def insert_service(schedule, phases, delayed, rng):
    """Give a delayed movement a compatible phase before the end of the run."""
    if not delayed:
        return schedule
    arrival, origin, destination = rng.choice(delayed)
    options = sorted((len(movements), signal) for movements, signal in phases
                     if (origin, destination) in movements)
    if not options:
        return schedule
    state = options[0][1] if rng.random() < .8 else rng.choice(options)[1]
    green = rng.choice([7, 9, 12, 16])
    time = 0
    target = arrival + rng.choice([10, 17, 25, 34, 44, 54, 65])
    for index, (active, duration) in enumerate(schedule):
        end = time + duration + TRANSITION
        if target < end:
            if active == state:
                return schedule[:index] + ((active, round(duration + green, 2)),) + schedule[index + 1:]
            if duration >= 2 * MIN_GREEN + green + 2 * TRANSITION:
                # Replace time inside a long window without shifting later switches.
                before = round(max(MIN_GREEN, min(target - time, duration - MIN_GREEN - green - 2 * TRANSITION)), 2)
                after = round(duration - before - green - 2 * TRANSITION, 2)
                return schedule[:index] + ((active, before), (state, green), (active, after)) + schedule[index + 1:]
            return schedule[:index + 1] + ((state, green),) + schedule[index + 1:]
        time = end
    return schedule


def edit_schedule(schedule, phases, demand, delayed, action, rng):
    if action == "serve_delayed":
        return insert_service(schedule, phases, delayed, rng)
    if action == "finish":
        end = demand[-1][0]
        return revise_tail(schedule, phases, demand, end + rng.choice([-28, -16, -8, 0, 7, 14]),
                           rng.choice([8, 12, 17, 23]), rng.choice([7, 9, 13]))

    # Focus on switches that can affect the last arrivals, while allowing changes earlier.
    positions, time = [], 0
    for index, (_, green) in enumerate(schedule):
        if index and time <= demand[-1][0] + 100:
            positions.append(index)
        time += green + TRANSITION
    if not positions:
        return schedule
    index = rng.choice(positions if action == "retime" else positions[len(positions) // 2:])
    proposal = list(schedule)
    state, duration = proposal[index]
    if action == "phase":
        options = [phase for _, phase in phases if phase != state]
        if options:
            proposal[index] = (rng.choice(options), duration)
    else:
        delta = rng.choice([-18, -10, -5, -2, 2, 5, 10, 18])
        proposal[index] = (state, round(max(MIN_GREEN, duration + delta), 2))
    return tuple(proposal)


def learn_schedule(phases, demand, seeds, evaluate, horizon, budget=40, initial_results=()):
    """Learn a schedule-edit policy, then return the best evaluated rollout.

    A transition evaluates the edited signal plan in SUMO. Tabular Q-learning
    uses episode depth and the current score relative to the incumbent as its
    state features. The deterministic seeds and search budget bound import time.
    """
    rng = Random(981)
    actions = ("serve_delayed", "finish", "retime_tail", "retime", "phase")
    q = defaultdict(float)
    initial = dict(initial_results)
    tried = initial.copy()
    total = len(demand)

    def evaluate_new(candidate):
        if candidate not in tried:
            tried[candidate] = evaluate(candidate)
        return tried[candidate]

    def loss(candidate):
        return clearance_loss(tried[candidate], total, horizon)

    seeds = list(dict.fromkeys(tuple(seed) for seed in seeds if seed))
    for schedule in seeds:
        evaluate_new(schedule)
    reference = min(seeds, key=loss)
    starting_count = len(tried)
    for iteration in range(budget * 3):
        if len(tried) - starting_count >= budget:
            break
        depth = iteration % 4
        best = min(tried, key=loss)
        if depth == 0:
            schedule = best if rng.random() < .7 else rng.choice(seeds)
        old_loss = loss(schedule)
        state = (depth, min(3, int(max(0, old_loss - loss(best)) // 4)))
        if rng.random() < .5:
            action = rng.choice(actions)
        else:
            value = max(q[state, action] for action in actions)
            action = rng.choice([action for action in actions if q[state, action] == value])
        candidate = edit_schedule(schedule, phases, demand, tried[schedule].get("delayed_moves", ()), action, rng)
        if candidate in tried:
            continue
        evaluate_new(candidate)
        new_loss = loss(candidate)
        reward = max(-2., min(2., (old_loss - new_loss) / 10.))
        new_best = min(loss(best), new_loss)
        successor = (depth + 1, min(3, int(max(0, new_loss - new_best) // 4)))
        future = max(q[successor, action] for action in actions) if depth < 3 else 0
        q[state, action] += .35 * (reward + .75 * future - q[state, action])
        schedule = candidate

    candidates = [schedule for schedule in tried if schedule not in initial]
    winner = min(candidates, key=loss, default=reference)
    return winner, tried[winner], len(tried) - len(initial_results)
