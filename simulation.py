"""Demand generation and five-second decisions for a SUMO model of C04."""
from collections import Counter
from functools import lru_cache
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import libsumo as sumo
import numpy as np

ROOT = Path(__file__).resolve().parent
ARMS = "NESW"
PERIODS = ("day", "game", "release")
TARGETS = ("NS", "EW", "PED")
DECISION = 5
MIN_GREEN = (12, 10, 15)
MAX_GREEN = (60, 55, 25)
PED_PATHS = (("E", "W"), ("S", "N"), ("W", "E"), ("N", "S"))
NET = ROOT / "network" / "c04.net.xml"

def map_geometry(network):
    edges = {edge.get("id"): edge for edge in network.findall("edge")}
    crossings = {edge.get("crossingEdges").split()[0][0]: edge.find("lane")
                 for edge in edges.values() if edge.get("function") == "crossing"}
    approaches = []
    for arm in ARMS:
        if f"{arm}_in" not in edges:
            approaches.append(None)
            continue
        axis = 1 if arm in "NS" else 0
        lanes = [lane for lane in edges[f"{arm}_in"].findall("lane")
                 if lane.get("allow") != "pedestrian"]
        crossing = crossings[arm]
        endpoints = [tuple(map(float, point.split(","))) for point in crossing.get("shape").split()]
        approaches.append({
            "lanes": [float(lane.get("width", "3.2")) for lane in lanes],
            "stop": abs(float(lanes[0].get("shape").split()[-1].split(",")[axis])),
            "crossing": abs(endpoints[0][axis]),
            "crossing_width": float(crossing.get("width")),
            "crossing_span": abs(endpoints[-1][1 - axis] - endpoints[0][1 - axis]),
        })
    return approaches

def phase_states(network, missing_arm):
    phases = [phase.get("state") for phase in network.find("tlLogic").findall("phase")]
    connections = {int(link.get("linkIndex")): link.get("from")
                   for link in network.findall("connection") if link.get("tl") == "C04"}
    if not missing_arm:
        ns, ew = phases[1], phases[4]
        ped = "".join("G" if connections[index].startswith(":C04_w") else "r"
                      for index in range(len(ns)))
        return ns, ew, ped

    vehicle_states = []
    for axis in ("NS", "EW"):
        incoming = {index for index, origin in connections.items()
                    if origin.endswith("_in") and origin[0] in axis}
        phase = next((state for state in phases
                      if {index for index, value in enumerate(state) if value in "Gg"
                          and connections[index].endswith("_in")} == incoming), None)
        if phase is None or not incoming:
            raise ValueError(f"Invalid vehicle phases in T junction without {missing_arm}.")
        vehicle_states.append("".join(value if index in incoming else "r"
                                      for index, value in enumerate(phase)))
    return (*vehicle_states, "r" * len(phases[0]))


@lru_cache(maxsize=5)
def network_config(missing_arm):
    path = NET if not missing_arm else NET.with_name(f"c04-t-{missing_arm.lower()}.net.xml")
    network = ET.parse(path).getroot()
    return path, map_geometry(network), phase_states(network, missing_arm)


STATES = network_config("")[2]

def demand(profile, seed, duration):
    """Return seeded departures. Each observed PCU is one car-equivalent."""
    if profile not in PERIODS:
        raise ValueError("Unknown scenario.")
    observed_start = "11:00" if profile == "day" else "17:45"
    with (ROOT / "data" / "c04_turns.csv").open(newline="") as handle:
        rates = {(r["arm"], r["exit"]): int(r["pcu_per_hour"])
                 for r in csv.DictReader(handle) if r["start"] == observed_start}
    rng = np.random.default_rng(seed)
    rows = []
    for start in range(0, duration, 60):
        end = min(start + 60, duration)
        segment = start / duration
        wave = 0.35 + 1.75 * np.exp(-((segment - 0.45) / 0.25) ** 2)
        for (arm, exit_arm), rate in rates.items():
            multiplier = (wave if arm == "W" else (0.65 + 0.32 * wave)) if profile == "release" else 1
            amount = rng.poisson(rate * multiplier * (end - start) / 3600)
            rows.extend((float(t), "car", arm, exit_arm) for t in rng.uniform(start, end, amount))
        for index, rate in enumerate((160, 245, 140, 225) if profile == "release" else (50, 55, 45, 55)):
            assumed_rate = rate * wave if profile == "release" else rate
            amount = rng.poisson(assumed_rate * (end - start) / 3600)
            rows.extend((float(t), "ped", index, 0) for t in rng.uniform(start, end, amount))
    return sorted(rows)

def write_routes(path, rows, approach_distance=None):
    root = ET.Element("routes")
    car_length = 5.0
    ET.SubElement(root, "vType", id="car", accel="2.3", decel="4.5", sigma="0.45",
                  maxSpeed="11.11", length=str(car_length))
    ET.SubElement(root, "vType", id="walk", vClass="pedestrian", maxSpeed="1.4",
                  speedFactor="1.0", speedDev="0.1")
    for index, (depart, kind, arm, exit_arm) in enumerate(rows):
        t = f"{depart:.2f}"
        if kind == "car":
            params = {"depart": t, "departLane": "best", "departSpeed": "max"}
            if approach_distance is not None:
                params["departPos"] = str(-approach_distance + car_length / 2)
            moving = ET.SubElement(root, "vehicle", id=f"V{index}", type="car", **params)
            ET.SubElement(moving, "route", edges=f"{arm}_in {exit_arm}_out")
        else:
            origin, destination = PED_PATHS[arm]
            walker = ET.SubElement(root, "person", id=f"P{arm}_{index}", type="walk",
                                   depart=t, departPos="216")
            ET.SubElement(walker, "walk", **{"from": f"{origin}_in", "to": f"{destination}_out",
                                            "arrivalPos": "27"})
    ET.ElementTree(root).write(path, encoding="utf-8")

DEFAULT_PEDESTRIAN_PRIORITY_S = 100


class Junction:
    """Own the single libsumo simulation. All commands affect the sandboxed model."""
    def __init__(self, profile, seed, duration=900, drain=450,
                 pedestrian_priority_s=DEFAULT_PEDESTRIAN_PRIORITY_S, rows=None, decision=DECISION, initial_green=0,
                 missing_arm=""):
        self.pedestrian_priority_s = pedestrian_priority_s
        self.decision = decision
        self.peak_pedestrian_wait_s = 0
        self.profile = profile
        self.seed = seed
        self.duration = duration
        self.end_at = duration + drain
        self.rows = demand(profile, seed, duration) if rows is None else rows
        if missing_arm and (profile != "video" or missing_arm not in tuple(ARMS)
                            or any(kind != "car" or missing_arm in (arm, exit_arm)
                                   for _, kind, arm, exit_arm in self.rows)):
            raise ValueError("車流資料與所選 T 字路口不符。")
        network, self.map_approaches, self.states = network_config(missing_arm)
        self.missing_arm = missing_arm
        self.red = "r" * len(self.states[0])
        self.yellow = tuple("".join("y" if c in "Gg" and i != 2 else "r" for c in state)
                            for i, state in enumerate(self.states))
        self.generated = Counter(row[1] for row in self.rows)
        self.paths = TemporaryDirectory()
        route_path = Path(self.paths.name) / "departures.rou.xml"
        write_routes(route_path, self.rows, approach_distance=30 if profile == "video" else None)
        try:
            sumo.start(["sumo", "-n", str(network), "-r", str(route_path), "--seed", str(seed),
                        "--no-step-log", "true", "--duration-log.disable", "true",
                        "--time-to-teleport", "-1", "--no-warnings", "true",
                        "--collision.action", "warn", "--collision.check-junctions", "true"])
        except Exception:
            self.paths.cleanup()
            raise
        self.t = 0
        self.green = self.initial_green = initial_green
        self.green_since = 0
        self.pending = None
        self.stage = "green"
        self.change_at = 0
        self.arrived = Counter()
        self.departed = Counter()
        self.delays = Counter()
        self.scheduled = 0
        self.scheduled_cars = 0
        self.peak_west = 0
        self.peak_total = 0
        self.collisions = 0
        self.teleports = 0
        self.cleared_at = None
        self.switches = 0
        self.history = []
        self.last_wait = {}
        self.queues = [0] * 4
        self.approaching = [0] * 4
        self.oldest = [0] * 4
        self.ped_queues = [0] * 4
        self.ped_oldest = [0] * 4
        self.receiving = [0] * 4
        self.crossing_occupied = False
        self.junction_occupied = False
        self.clearance_violations = 0
        self.closed = False
        self.junction_exits = {}
        self._apply(self.states[self.green])

    def close(self):
        if not self.closed:
            try:
                sumo.close()
            finally:
                self.closed = True
                self.paths.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _apply(self, state):
        sumo.trafficlight.setRedYellowGreenState("C04", state)

    @property
    def elapsed(self):
        return self.t - self.green_since

    @property
    def done(self):
        return self.t >= self.end_at or self.cleared_at is not None

    def allowed(self):
        if self.stage != "green" or self.elapsed < MIN_GREEN[self.green]:
            return (self.green,)
        if self.profile == "video":
            return (1 - self.green,) if self.elapsed >= MAX_GREEN[self.green] else (0, 1)
        if self.green != 2 and max(self.ped_oldest) >= self.pedestrian_priority_s:
            return (2,)
        if self.elapsed >= MAX_GREEN[self.green]:
            return tuple(phase for phase in range(3) if phase != self.green)
        return (0, 1, 2)

    def pressures(self):
        return (
            self.queues[0] + self.queues[2] + 0.16 * (self.oldest[0] + self.oldest[2])
            - 0.14 * (self.receiving[0] + self.receiving[2]),
            self.queues[1] + self.queues[3] + 0.16 * (self.oldest[1] + self.oldest[3])
            - 0.14 * (self.receiving[1] + self.receiving[3]),
            2.4 * sum(self.ped_queues) + 0.23 * max(self.ped_oldest),
        )

    def rule_scores(self, pedestrian_priority=False, event_priority=False):
        scores = list(self.pressures())
        scores[self.green] += 6
        if event_priority:
            scores[1] += 2.2 * max(0, self.queues[3] - 9)
        if pedestrian_priority and sum(self.ped_queues):
            scores[2] += 6
        return scores

    def rule(self, pedestrian_priority=False, event_priority=False):
        scores = self.rule_scores(pedestrian_priority, event_priority)
        return max(self.allowed(), key=lambda phase: scores[phase])

    def fixed(self):
        if self.stage != "green":
            return self.green
        return (self.green + 1) % 3 if self.elapsed >= (35, 20, 18)[self.green] else self.green

    def observation(self):
        return np.asarray(
            [min(q / 35, 3) for q in self.queues]
            + [min(w / 125, 3) for w in self.oldest]
            + [min(q / 14, 3) for q in self.ped_queues]
            + [min(w / 125, 3) for w in self.ped_oldest]
            + [min(v / 100, 2) for v in self.receiving]
            + [float(self.green == phase) for phase in range(3)]
            + [min(self.elapsed / 65, 2), float(self.stage != "green")],
            dtype=np.float32,
        )

    def _command(self, target):
        if target == self.green or self.stage != "green":
            return
        self.pending = target
        self.switches += 1
        if self.green == 2:
            self.stage = "clearance"
            self.change_at = self.t + 4
            self._apply(self.red)
        else:
            self.stage = "yellow"
            self.change_at = self.t + 3
            self._apply(self.yellow[self.green])

    def _advance_phase(self):
        if self.stage == "yellow" and self.t >= self.change_at:
            self.stage = "clearance"
            self.change_at = self.t + 4
            self._apply(self.red)
        elif (self.stage == "clearance" and self.t >= self.change_at
              and not self.crossing_occupied and not self.junction_occupied):
            self.green = self.pending
            self.pending = None
            self.stage = "green"
            self.green_since = self.t
            self._apply(self.states[self.green])

    def _tally(self):
        queues = [0] * 4
        approaching = [0] * 4
        oldest = [0] * 4
        halted_cars = 0
        wait_tracker = {}
        self.junction_occupied = False
        for vehicle_id in sumo.vehicle.getIDList():
            road = sumo.vehicle.getRoadID(vehicle_id)
            if self.profile == "video":
                if (road.endswith("_out") and (vehicle_id in self.junction_exits
                        or sumo.vehicle.getLanePosition(vehicle_id) >= sumo.vehicle.getLength(vehicle_id) / 2)):
                    self.junction_exits.setdefault(vehicle_id, self.t)
                elif road.endswith("_in"):
                    approaching[ARMS.index(road[0])] += 1
            self.junction_occupied |= road.startswith(":C04_")
            if sumo.vehicle.getSpeed(vehicle_id) >= 0.1:
                continue
            halted_cars += 1
            if road.endswith("_in"):
                arm = ARMS.index(road[0])
                queues[arm] += 1
                wait_tracker[vehicle_id] = self.last_wait.get(vehicle_id, 0) + 1
                oldest[arm] = max(oldest[arm], wait_tracker[vehicle_id])
        self.last_wait = wait_tracker
        pedestrian_waiting = [0] * 4
        pedestrian_oldest = [0] * 4
        self.crossing_occupied = False
        halted_pedestrians = 0
        for person_id in sumo.person.getIDList():
            road = sumo.person.getRoadID(person_id)
            self.crossing_occupied |= road.startswith(":C04_c")
            if sumo.person.getSpeed(person_id) >= 0.1:
                continue
            halted_pedestrians += 1
            # Walking areas adjoin the requested crossing. Ignore people still approaching.
            if road.startswith(":C04_w"):
                arm = int(person_id[1])
                pedestrian_waiting[arm] += 1
                pedestrian_oldest[arm] = max(pedestrian_oldest[arm],
                                             int(sumo.person.getWaitingTime(person_id)))
        if self.stage == "green":
            if (self.green == 2 and self.junction_occupied) or (self.green != 2 and self.crossing_occupied):
                self.clearance_violations += 1
        self.queues, self.oldest = queues, oldest
        self.approaching = approaching
        self.ped_queues, self.ped_oldest = pedestrian_waiting, pedestrian_oldest
        self.peak_pedestrian_wait_s = max(self.peak_pedestrian_wait_s, *pedestrian_oldest)
        self.receiving = [sumo.edge.getLastStepOccupancy(f"{arm}_out") if arm != self.missing_arm
                          else 0 for arm in ARMS]
        self.peak_west = max(self.peak_west, queues[3])
        self.peak_total = max(self.peak_total, sum(queues))
        while self.scheduled < len(self.rows) and self.rows[self.scheduled][0] < self.t:
            self.scheduled_cars += self.rows[self.scheduled][1] == "car"
            self.scheduled += 1
        backlog = max(0, self.scheduled_cars - self.departed["car"])
        self.delays["car"] += halted_cars + backlog
        self.delays["ped"] += halted_pedestrians
        return halted_cars + backlog + 1.5 * halted_pedestrians + max(0, queues[3] - 12)

    def step(self, target, enforce=True, capture=None):
        if self.done:
            return 0.0
        legal = self.allowed()
        if enforce and target not in legal:
            target = self.rule()
        if self.stage == "green":
            self._command(target)
        cost = 0.0
        for _ in range(self.decision):
            if self.done:
                break
            self._advance_phase()
            sumo.simulationStep()
            self.t += 1
            self.departed["car"] += sumo.simulation.getDepartedNumber()
            self.arrived["car"] += sumo.simulation.getArrivedNumber()
            self.arrived["ped"] += sumo.simulation.getArrivedPersonNumber()
            self.collisions += sumo.simulation.getCollidingVehiclesNumber()
            self.teleports += sumo.simulation.getStartingTeleportNumber()
            cost += self._tally()
            if self.t >= self.duration and self.arrived == self.generated:
                self.cleared_at = self.t
            if capture is not None:
                capture(self.map_frame())
        self.history.append([self.t, *self.queues, sum(self.ped_queues)])
        if self.t >= self.end_at and self.cleared_at is None:
            cost += 20 * (sum(self.generated.values()) - sum(self.arrived.values()))
        return -cost / 100

    def results(self):
        return {"generated_cars": self.generated["car"], "generated_pedestrians": self.generated["ped"],
                "arrived_cars": self.arrived["car"], "arrived_pedestrians": self.arrived["ped"],
                "unfinished_cars": self.generated["car"] - self.arrived["car"],
                "unfinished_pedestrians": self.generated["ped"] - self.arrived["ped"],
                "vehicle_stop_s": round(self.delays["car"] / max(1, self.generated["car"]), 3),
                "pedestrian_stop_s": round(self.delays["ped"] / max(1, self.generated["ped"]), 3),
                "peak_pedestrian_wait_s": self.peak_pedestrian_wait_s,
                "west_peak_queue": self.peak_west, "peak_total_queue": self.peak_total,
                "clearance_s": self.cleared_at - self.duration if self.cleared_at is not None else None,
                "collision_vehicle_events": self.collisions, "clearance_violations": self.clearance_violations, "teleports": self.teleports, "switches": self.switches}

    def map_frame(self):
        def coords(position):
            return [round(value, 1) for value in position]
        cars = [[v, *coords(sumo.vehicle.getPosition(v)), round(sumo.vehicle.getAngle(v)),
                 sumo.vehicle.getSpeed(v) < 0.1, sumo.vehicle.getLength(v), sumo.vehicle.getWidth(v)]
                for v in sumo.vehicle.getIDList()]
        people = [[p, *coords(sumo.person.getPosition(p))] for p in sumo.person.getIDList()]
        return {"time": self.t, "green": self.green, "stage": self.stage, "cars": cars, "people": people}

    def snapshot(self, map_frame=None):
        return {**(map_frame if map_frame is not None else self.map_frame()),
                "duration": self.duration, "horizon": self.end_at, "elapsed": self.elapsed,
                "pending": self.pending, "allowed": self.allowed(), "queues": self.queues,
                "oldest": self.oldest, "ped_queues": self.ped_queues, "ped_oldest": self.ped_oldest,
                "receiving": [round(v, 1) for v in self.receiving],
                "map_approaches": self.map_approaches, "missing_arm": self.missing_arm,
                "done": self.done, "results": self.results()}
