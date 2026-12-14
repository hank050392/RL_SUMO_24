"""Per-decision Q-learning controller for a generated intersection, run in its own SUMO process."""
import json
from pathlib import Path
from random import Random
import sys

from signal_planning import ALL_RED, MIN_GREEN, YELLOW

STEP = .5
DECISION_INTERVAL = 5
TRAINING_EPISODES = 12
MAX_GREEN_WITH_DEMAND = 45
STARVATION_LIMIT = 60
LONG_WAIT_START = 30
LONG_WAIT_WEIGHT = 2
PEDESTRIAN_WEIGHT = 1.5


def observe(sumo, ingresses, demand):
    counts, waiting = {}, {}
    stops = {}
    for edge in ingresses:
        for vehicle in sumo.edge.getLastStepVehicleIDs(edge):
            movement = tuple(demand[int(vehicle)][1:3])
            halted = sumo.vehicle.getSpeed(vehicle) < .1
            counts[movement] = counts.get(movement, 0) + (1 if halted else .25)
            if halted:
                wait = sumo.vehicle.getWaitingTime(vehicle)
                stops[vehicle] = wait
                waiting[movement] = max(waiting.get(movement, 0), wait)
    return counts, waiting, stops


def phase_choices(phases, active, age, counts, waiting):
    pressure = [sum(counts.get(move, 0) for move in movements) for movements in phases]
    oldest = [max((waiting.get(move, 0) for move in movements), default=0) for movements in phases]
    # A competing phase must serve demand that the active phase cannot serve.
    alternatives = [i for i, movements in enumerate(phases)
                    if any(counts.get(move, 0) for move in movements - phases[active])]
    if not alternatives:
        return (0, 0, 0, 0), {0: active}
    busiest = max(alternatives, key=lambda i: (pressure[i], oldest[i]))
    longest = max(alternatives, key=lambda i: (oldest[i], pressure[i]))
    state = (min(3, int(pressure[active] // 3)), min(3, int(pressure[busiest] // 3)),
             min(3, int(oldest[longest] // 15)), min(3, int(age // 12)))
    if oldest[longest] >= STARVATION_LIMIT:
        return state, {2: longest}
    choices = {1: busiest, 2: longest}
    if age < MAX_GREEN_WITH_DEMAND:
        choices[0] = active
    if busiest == longest:
        choices.pop(2)
    return state, choices


def episode(sumo, settings, q, seed, rng, epsilon, trace=False):
    phases = [set(map(tuple, moves)) for moves, _ in settings["phases"]]
    colors = [state for _, state in settings["phases"]]
    demand = settings["demand"]
    ingresses = settings["ingresses"]
    pedestrian_links = set(settings.get("pedestrian_links", []))
    crossings = set(settings.get("crossing_edges", []))
    pedestrian_crosswalks = settings.get("pedestrian_crosswalks", [])
    last_depart = settings.get("last_depart", demand[-1][0])
    commands = iter(settings["commands"] if trace else [])
    command = next(commands, None)
    args = [settings["sumo"], "-n", "generated.net.xml", "-r", "routes.xml", "--seed", str(seed),
            "--step-length", str(STEP), "--no-step-log", "true", "--time-to-teleport", "-1",
            "--end", str(settings["stop"])]
    if trace:
        args += ["--tripinfo-output", "trips.xml", "--fcd-output", "positions.xml",
                 "--fcd-output.attributes", "id,x,y,angle,speed,lane"]
    sumo.start(args)
    try:
        signals, decisions = [], []
        peak_stops = {}
        long_wait_weight = LONG_WAIT_WEIGHT if settings["penalize_long_wait"] else 0

        def signal(now, state):
            sumo.trafficlight.setRedYellowGreenState("center", state)
            signals.append((now, state))

        active, target = 0, 0
        green_at, due, transition = 0, MIN_GREEN, None
        signal(0, colors[active])
        previous, reward = None, 0.0

        def learn(value):
            if not trace and previous is not None:
                old = q.get(previous, 0.0)
                q[previous] = old + .25 * (reward + .85 * value - old)

        while (now := sumo.simulation.getTime()) < settings["stop"]:
            counts, waiting, stops = observe(sumo, ingresses, demand)
            pedestrian_waits = []
            occupied = False
            if crossings:
                for person in sumo.person.getIDList():
                    edge = sumo.person.getRoadID(person)
                    occupied |= edge in crossings
                    if edge.startswith(":center_w"):
                        wait = sumo.person.getWaitingTime(person)
                        movement = (-1, pedestrian_crosswalks[int(person[1:])])
                        counts[movement] = counts.get(movement, 0) + (
                            PEDESTRIAN_WEIGHT if wait > 0 else .25)
                        if wait > 0:
                            pedestrian_waits.append(wait)
                            waiting[movement] = max(waiting.get(movement, 0), wait)
            if trace:
                for vehicle, wait in stops.items():
                    peak_stops[vehicle] = max(peak_stops.get(vehicle, 0), wait)
            if transition == "yellow" and now >= due:
                signal(now, "r" * len(colors[active]))
                transition, due = "red", now + ALL_RED
            elif transition == "red" and now >= due and not occupied:
                active, green_at = target, now
                transition, due = None, now + MIN_GREEN
                signal(now, colors[active])

            if command is not None and command[0] <= now:
                if transition or (command[1] != active and now - green_at < MIN_GREEN):
                    raise ValueError("號誌仍在過渡或未達最短綠燈時間。")
                target = command[1]
                command = next(commands, None)
                due = now
            elif transition is None and now >= due:
                state, choices = phase_choices(phases, active, now - green_at, counts, waiting)
                values = {action: q.get((state, action), 0.0) for action in choices}
                learn(max(values.values()))
                if rng.random() < epsilon:
                    action = rng.choice(list(choices))
                else:
                    action = max(choices, key=lambda item: (values[item], item == 1))
                target = choices[action]
                previous, reward = (state, action), 0.0
                if trace:
                    decisions.append([now, target, len(stops)])

            if transition is None and now >= due:
                if target == active:
                    due = now + DECISION_INTERVAL
                else:
                    signal(now, "".join("y" if color in "Gg" and i not in pedestrian_links else "r"
                                        for i, color in enumerate(colors[active])))
                    transition, due = "yellow", now + YELLOW
                    reward -= .2
            excess = sum(max(0, wait - LONG_WAIT_START) for wait in stops.values())
            reward -= (len(stops) + PEDESTRIAN_WEIGHT * len(pedestrian_waits)
                       + long_wait_weight * excess / 15) * STEP / 10
            sumo.simulationStep()
            if now >= last_depart and not sumo.simulation.getMinExpectedNumber():
                break
        if command is not None:
            raise ValueError("指揮時間超過本輪模擬結束時刻。")
        learn(0)
        return signals, decisions, {
            "max_stop_s": max(peak_stops.values(), default=0),
            "over_60_count": sum(wait > STARVATION_LIMIT for wait in peak_stops.values()),
        }
    finally:
        sumo.close()


def main():
    import libsumo as sumo

    settings = json.loads(Path("adaptive-input.json").read_text())
    saved = settings["weights"]
    q = {(tuple(state), action): value for state, action, value in saved or []}
    if saved is None:
        rng = Random(731)
        for i in range(TRAINING_EPISODES):
            episode(sumo, settings, q, 1200 + i, rng, .35 - .025 * i)
    signals, decisions, waiting = episode(sumo, settings, q, 981, Random(981), 0, trace=True)
    Path("adaptive-output.json").write_text(json.dumps({
        "signals": signals, "decisions": decisions, "waiting": waiting,
        "weights": [[state, action, value] for (state, action), value in q.items()],
    }))


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        sys.exit(f"Error: {error}")
