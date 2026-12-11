"""Compare video-inferred signal timing and an offline SUMO planning agent."""
from collections import Counter
import xml.etree.ElementTree as ET

YELLOW = 3
ALL_RED = 2
MIN_GREEN = 7


def compatible_phases(logic, connections):
    movements = {}
    for link in connections:
        source, target = link.get("from"), link.get("to")
        if link.get("tl") == "center" and source.startswith("in") and target.startswith("out"):
            movement = (int(source[2:]), int(target[3:]))
            movements.setdefault(movement, set()).add(int(link.get("linkIndex")))
    phases = {}
    for phase in logic.findall("phase"):
        state = phase.get("state")
        if "y" in state.lower():
            continue
        served = frozenset(move for move, indices in movements.items()
                           if any(state[index] in "Gg" for index in indices))
        if served and served not in phases:
            phases[served] = state
    return list(phases.items())


def transitions(schedule):
    for state, duration in schedule:
        yield state, duration
        yield "".join("y" if c in "Gg" else "r" for c in state), YELLOW
        yield "r" * len(state), ALL_RED


def video_schedule(phases, demand, horizon, simulation_end):
    """Estimate green windows from vehicle entries, using compatible SUMO movements."""
    evidence = sorted((entry, (origin, destination))
                      for _, origin, destination, entry in demand if entry is not None)
    evidence = [(time, move) for time, move in evidence if any(move in served for served, _ in phases)]
    if len(evidence) < 6 or len(phases) < 2:
        return None
    current = max(range(len(phases)), key=lambda i: sum(move in phases[i][0] for _, move in evidence[:3]))
    start, observed = 0, {current}
    schedule = []
    for index, (now, move) in enumerate(evidence):
        if move in phases[current][0] or now - start < MIN_GREEN + YELLOW + ALL_RED:
            continue
        possible = [i for i, (served, _) in enumerate(phases) if move in served]
        current_state = phases[current][1]
        next_phase = max(possible, key=lambda i: sum(candidate in phases[i][0]
                         for t, candidate in evidence[index:] if t <= now + 5))
        green = round(now - start - YELLOW - ALL_RED, 2)
        schedule.append((current_state, green))
        start += green + YELLOW + ALL_RED
        current = next_phase
        observed.add(current)
    if len(observed) < 2:
        return None
    schedule.append((phases[current][1], max(MIN_GREEN, round(horizon - start, 2))))
    # The recorded clip does not constrain timings after its end.
    cycle = [(state, 12) for _, state in phases]
    time_left = max(0, simulation_end - horizon)
    repetitions = int(time_left // (len(cycle) * (12 + YELLOW + ALL_RED))) + 1
    schedule.extend(cycle * repetitions)
    return schedule


def agent_schedules(phases, demand):
    """Build alternatives from observed demand by movement, before scoring them in SUMO."""
    counts = Counter((a, b) for _, a, b, _ in demand)
    order = list(range(len(phases)))
    weights = [sum(counts[move] for move in served) for served, _ in phases]
    if not order:
        return []
    def candidate(indices, budget):
        weight = max(1, sum(weights))
        return [(phases[i][1], round(MIN_GREEN + budget * weights[i] / weight, 2)) for i in indices]
    ranked = sorted(order, key=lambda i: -weights[i])
    first = (demand[0][1], demand[0][2])
    initial = next((i for i in ranked if first in phases[i][0]), ranked[0])
    return [
        candidate([initial] + [i for i in order if i != initial], 12),
        candidate(ranked, 28),
        candidate(ranked, 48),
        [(state, 12) for _, state in phases],
    ]


def install_program(network_path, output, schedule):
    network = ET.parse(network_path)
    logic = network.getroot().find("tlLogic[@id='center']")
    for phase in list(logic.findall("phase")):
        logic.remove(phase)
    for state, duration in transitions(schedule):
        ET.SubElement(logic, "phase", duration=str(duration), state=state)
    network.write(output, encoding="utf-8")
