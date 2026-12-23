"""Generate a SUMO network from calibrated approaches and replay video-derived demand."""
from collections import defaultdict
from bisect import bisect_right
from math import atan2, cos, hypot, isfinite, pi, sin, tau
from pathlib import Path
import json
import shutil
import subprocess
import sys
from statistics import median
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

from adaptive_rl import STEP, TRAINING_EPISODES
from signal_planning import (ALL_RED, MIN_GREEN, YELLOW, compatible_phases,
                             install_program, video_schedule)


CLEARANCE_WINDOW_S = 240


def metric_point(point, aspect):
    return float(point[0]) * 120, (1 - float(point[1])) * 120 / aspect


def tracks_from_scene(scene):
    tracks = defaultdict(list)
    for time, positions in scene["frames"]:
        for number, x, y in positions:
            tracks[number].append((time, x, y))
    return tracks.values()


def suggest_arms(scene, center):
    """Find clusters of outer track points from movements near the chosen junction."""
    aspect = scene["aspect"]
    cx, cy = metric_point(center, aspect)
    samples = []
    for track in tracks_from_scene(scene):
        if len(track) < 4:
            continue
        points = [metric_point((x, y), aspect) for _, x, y in track]
        radii = [hypot(x - cx, y - cy) for x, y in points]
        if min(radii) > 12:
            continue
        for (x, y), distance in zip((points[0], points[-1]), (radii[0], radii[-1])):
            if distance < 14:
                continue
            dx, dy = (x - cx) / distance, (y - cy) / distance
            tx = (120 - cx if dx > 0 else cx) / abs(dx) if abs(dx) > 1e-5 else float("inf")
            ty = (120 / aspect - cy if dy > 0 else cy) / abs(dy) if abs(dy) > 1e-5 else float("inf")
            if distance >= .60 * min(tx, ty):
                samples.append((atan2(dy, dx), x, y))
    # Merge nearby directions across the -pi/pi seam as well.
    clusters = []
    for angle, x, y in sorted(samples):
        for cluster in clusters:
            dx = sum(qx - cx for qx, _ in cluster)
            dy = sum(qy - cy for _, qy in cluster)
            if abs((angle - atan2(dy, dx) + pi) % tau - pi) < .43:
                cluster.append((x, y))
                break
        else:
            clusters.append([(x, y)])
    arms = []
    for cluster in clusters:
        if len(cluster) < 2:
            continue
        dx = sum(x - cx for x, _ in cluster) / len(cluster)
        dy = sum(y - cy for _, y in cluster) / len(cluster)
        # Use the longest observed reach without changing the mean bearing.
        factor = max(hypot(x - cx, y - cy) for x, y in cluster) / hypot(dx, dy)
        arms.append([round(min(1, max(0, (cx + dx * factor) / 120)), 4),
                     round(min(1, max(0, 1 - (cy + dy * factor) * aspect / 120)), 4)])
    return arms if 2 <= len(arms) <= 16 else []


def suggest_lane_counts(scene, center, anchors):
    """Estimate lanes in each direction from repeated track crossings of a station."""
    cx, cy = metric_point(center, scene["aspect"])
    tracks = [[metric_point((x, y), scene["aspect"]) for _, x, y in track]
              for track in tracks_from_scene(scene) if len(track) >= 5]
    tracks = [points for points in tracks if min(hypot(x - cx, y - cy) for x, y in points) <= 20]
    counts = []
    for anchor in anchors:
        x, y = metric_point(anchor, scene["aspect"])
        reach = hypot(x - cx, y - cy)
        if reach < 10:
            counts.append([1, 1])
            continue
        ux, uy = (x - cx) / reach, (y - cy) / reach
        # Measure outside the junction, where vehicles still occupy clear lanes.
        station = reach * .81
        lateral_samples = [[], []]
        for points in tracks:
            start = (points[0][0] - cx) * ux + (points[0][1] - cy) * uy
            end = (points[-1][0] - cx) * ux + (points[-1][1] - cy) * uy
            if abs(end - start) < 9 or min(start, end) > station or max(start, end) < station:
                continue
            inbound = end < start
            for (a, b), (c, d) in zip(points, points[1:]):
                old = (a - cx) * ux + (b - cy) * uy
                new = (c - cx) * ux + (d - cy) * uy
                if (new < old) != inbound or old == new or not min(old, new) <= station <= max(old, new):
                    continue
                fraction = (station - old) / (new - old)
                x = a + (c - a) * fraction - cx
                y = b + (d - b) * fraction - cy
                offset = y * ux - x * uy
                if abs(offset) <= min(14, reach * .52):
                    lateral_samples[int(not inbound)].append(offset)
                break
        # A track on the opposite carriageway often comes from a brief ID swap.
        # Infer handedness from the dominant directional samples.
        if min(map(len, lateral_samples)) >= 3:
            inbound_center, outbound_center = map(median, lateral_samples)
            division = 0 if inbound_center * outbound_center < 0 else (inbound_center + outbound_center) / 2
            right_hand = inbound_center > outbound_center
            if abs(inbound_center - outbound_center) >= 2.5:
                lateral_samples = [[sample for sample in values
                                    if (sample > division) == (right_hand == (side == 0))]
                                   for side, values in enumerate(lateral_samples)]
        lane_counts = []
        for samples in lateral_samples:
            bins = []
            for offset in sorted(samples):
                if bins and offset - median(bins[-1]) <= 1.15:
                    bins[-1].append(offset)
                else:
                    bins.append([offset])
            centers = []
            for samples_in_lane in sorted(bins, key=len, reverse=True):
                if len(samples_in_lane) < 2:
                    break
                candidate = median(samples_in_lane)
                if all(abs(candidate - other) >= 2.15 for other in centers):
                    centers.append(candidate)
            lane_counts.append(min(6, max(1, len(centers))))
        counts.append(lane_counts)
    return counts


def route_demand(scene, center, arms, circle_radius):
    cx, cy = center

    def approach(point):
        x, y = point[0] - cx, point[1] - cy
        distance = hypot(x, y)
        angle = atan2(y, x)
        closest = min(range(len(arms)), key=lambda i: abs((angle - arms[i][0] + pi) % tau - pi))
        bearing, ax, ay = arms[closest]
        error = abs((angle - bearing + pi) % tau - pi)
        if error > .37 or distance < max(hypot(ax - cx, ay - cy) * .48, circle_radius + 3):
            return None
        return closest

    rows = []
    for track in tracks_from_scene(scene):
        if len(track) < 4:
            continue
        points = [metric_point((x, y), scene["aspect"]) for _, x, y in track]
        if min(hypot(x - cx, y - cy) for x, y in points) > circle_radius + 12:
            continue
        origin, destination = approach(points[0]), approach(points[-1])
        if origin is not None and destination is not None and origin != destination:
            entry = next((t for (t, _, _), (x, y) in zip(track, points)
                          if hypot(x - cx, y - cy) <= circle_radius + 7), None)
            rows.append((track[0][0], origin, destination, entry))
    return sorted(rows, key=lambda row: row[:3])


def executable(name):
    path = shutil.which(name) or Path(sys.executable).with_name(name)
    if not Path(path).is_file():
        raise ValueError("找不到 SUMO 執行檔，請先安裝 requirements.txt 的 eclipse-sumo。")
    return str(path)


def run_sumo_command(args, directory):
    try:
        subprocess.run(args, cwd=directory, check=True, capture_output=True, text=True, timeout=75)
    except subprocess.TimeoutExpired as error:
        raise ValueError("SUMO 生成或模擬逾時。") from error
    except subprocess.CalledProcessError as error:
        message = next((line for line in error.stderr.splitlines() if line.startswith("Error:")), "")
        raise ValueError(f"SUMO 無法使用這組道路設定。請檢查中心點與各入口位置。{message}") from error


def write_network(directory, center, arms, radius, lane_counts, crosswalks=None):
    nodes, edges, connections = ET.Element("nodes"), ET.Element("edges"), ET.Element("connections")
    cx, cy = center

    def node(name, x, y, kind="priority"):
        ET.SubElement(nodes, "node", id=name, x=f"{x:.4f}", y=f"{y:.4f}", type=kind)

    def edge(name, origin, destination, **kwargs):
        ET.SubElement(edges, "edge", {"id": name, "from": origin, "to": destination,
                                      "numLanes": "1", "speed": "8.33", **kwargs})

    if not radius:
        node("center", cx, cy, "traffic_light")
    for i, (angle, x, y) in enumerate(arms):
        outer = f"a{i}"
        inner = f"c{i}" if radius else "center"
        node(outer, x, y)
        if radius:
            node(inner, cx + radius * cos(angle), cy + radius * sin(angle))
        inbound, outbound = lane_counts[i]
        edge(f"in{i}", outer, inner, sidewalkWidth="1.8", numLanes=str(inbound))
        edge(f"out{i}", inner, outer, sidewalkWidth="1.8", numLanes=str(outbound))
        if crosswalks is None or i in crosswalks:
            ET.SubElement(connections, "crossing", node=inner, edges=f"in{i} out{i}",
                          priority="false" if radius else "true", width="3.2")
    if radius:
        for i, (start, _, _) in enumerate(arms):
            after = (i + 1) % len(arms)
            span = (arms[after][0] - start) % tau
            points = [start + span * k / 12 for k in range(13)]
            shape = " ".join(f"{cx + radius * cos(a):.4f},{cy + radius * sin(a):.4f}" for a in points)
            edge(f"ring{i}", f"c{i}", f"c{after}", priority="3", shape=shape, sidewalkWidth="1.8")
            previous = (i - 1) % len(arms)
            for source, target in ((f"in{i}", f"ring{i}"), (f"ring{previous}", f"ring{i}"),
                                   (f"ring{previous}", f"out{i}")):
                ET.SubElement(connections, "connection", {"from": source, "to": target,
                                                           "fromLane": "1", "toLane": "1"})
        ET.SubElement(edges, "roundabout", edges=" ".join(f"ring{i}" for i in range(len(arms))))
    for name, root in (("nodes.xml", nodes), ("edges.xml", edges), ("connections.xml", connections)):
        ET.ElementTree(root).write(directory / name, encoding="utf-8")
    args = [executable("netconvert"), "-n", "nodes.xml", "-e", "edges.xml",
            "--offset.disable-normalization", "true", "--no-turnarounds", "true", "-o", "generated.net.xml"]
    args.extend(["-x", "connections.xml", "--walkingareas", "true"])
    run_sumo_command(args, directory)


CSV_ARMS = [[.5, .1], [.9, .5], [.5, .9], [.1, .5]]


def csv_scene(traffic):
    """Keep the imported arrival times and compass routes on a generic crossing."""
    arm_index = {arm: index for index, arm in enumerate("SENW")}
    entry_times = {(event[0], event[1], event[2]): entry
                   for event, entry in zip(traffic.events, traffic.entries)}
    demand = [(time, arm_index[origin], arm_index[destination],
               entry_times.get((time, origin, destination)))
              for time, _, origin, destination in traffic.rows]
    return {"aspect": 1, "duration": traffic.duration, "csv_demand": demand, "arms": CSV_ARMS}


def control_timeline(default, phases, commands, stop):
    """Keep the executed TLS history and edit only future phases."""
    timeline = default[:]
    validate_commands(commands, len(phases), stop)
    for now, target in commands:
        index = bisect_right(timeline, now, key=lambda interval: interval[0]) - 1
        started, active = timeline[index]
        desired = phases[target][1]
        if not any(color in "Gg" for color in active) or "y" in active.lower():
            raise ValueError("請等待號誌完成切換。")
        if active != desired and now - started < MIN_GREEN:
            raise ValueError(f"綠燈至少需維持 {MIN_GREEN} 秒。")

        future = timeline[:index + 1]
        red = "r" * len(active)
        if active == desired:
            scheduled_end = timeline[index + 1][0] if index + 1 < len(timeline) else stop
            if scheduled_end >= now + 5:
                continue
            end = now + 5
        else:
            future.extend([(now, "".join("y" if color in "Gg" else "r" for color in active)),
                           (now + YELLOW, red), (now + YELLOW + ALL_RED, desired)])
            end = now + YELLOW + ALL_RED + MIN_GREEN + 5
        future.extend([(end, "".join("y" if color in "Gg" else "r" for color in desired)),
                       (end + YELLOW, red)])
        resume = end + YELLOW + ALL_RED
        future.extend((resume + time, state) for time, state in default if resume + time < stop)
        timeline = future
    return timeline


def read_signals(directory):
    signals = []
    for item in ET.parse(directory / "signals.xml").getroot():
        state = item.get("state")
        if not signals or signals[-1][1] != state:
            signals.append((float(item.get("time")), state))
    return signals


def validate_commands(commands, phase_count, stop):
    previous = -1
    for command in commands:
        if not isinstance(command, list) or len(command) != 2:
            raise ValueError("指揮操作格式錯誤。")
        now, target = command
        if (type(now) not in (int, float) or not isfinite(now)
                or not previous < now < stop or now * 2 % 1 != 0
                or type(target) is not int or not 0 <= target < phase_count):
            raise ValueError("指揮時間或放行方案無效。")
        previous = now


def position_metrics(tripinfo, positions_path, vehicle_count):
    """Use the same sampled entry-lane wait definition for every strategy."""
    completed_people = {person.get("id") for person in tripinfo.findall("personinfo")
                        if any(float(walk.get("arrival", "-1")) >= 0 for walk in person.findall("walk"))}
    seen = set()
    on_network = 0
    previous_stops = {}
    peaks = defaultdict(int)
    pedestrian_samples = 0
    for _, step in ET.iterparse(positions_path, events=("end",)):
        if step.tag != "timestep":
            continue
        vehicles = step.findall("vehicle")
        on_network = len(vehicles)
        current_stops = {}
        for vehicle in vehicles:
            vehicle_id = vehicle.get("id")
            seen.add(vehicle_id)
            if vehicle.get("lane", "").startswith("in") and float(vehicle.get("speed")) < .1:
                samples = previous_stops.get(vehicle_id, 0) + 1
                current_stops[vehicle_id] = samples
                peaks[vehicle_id] = max(peaks[vehicle_id], samples)
        previous_stops = current_stops
        pedestrian_samples += sum(person.get("id") in completed_people and float(person.get("speed")) < .1
                                  for person in step.findall("person"))
        step.clear()
    pedestrian_wait = STEP * pedestrian_samples
    return {"max_stop_s": STEP * max(peaks.values(), default=0),
            "over_60_count": sum(samples * STEP > 60 for samples in peaks.values()),
            "vehicles_on_network": on_network, "vehicles_not_seen": max(0, vehicle_count - len(seen)),
            "pedestrians_arrived": len(completed_people), "pedestrian_total_wait_s": pedestrian_wait,
            "pedestrian_mean_wait_s": round(pedestrian_wait / len(completed_people), 2)
            if completed_people else None}



def pedestrian_phase_options(phases, crossing_signals):
    """Use SUMO's native compatible greens and keep a dedicated walking phase."""
    count = len(phases[0][1])
    pedestrian_links = {i for indices in crossing_signals.values() for i in indices}
    walking_moves = frozenset((-1, arm) for arm in crossing_signals)
    walking = (walking_moves, "".join("G" if i in pedestrian_links else "r" for i in range(count)))
    exclusive = [(moves, "".join("r" if i in pedestrian_links else c for i, c in enumerate(state)))
                 for moves, state in phases] + [walking]
    shared = [(moves | frozenset((-1, arm) for arm, indices in crossing_signals.items()
                                 if any(state[i] in "Gg" for i in indices)), state)
              for moves, state in phases] + [walking]
    return [exclusive] if exclusive == shared else [exclusive, shared]


def pedestrian_policy_rank(result):
    """Prefer completed trips, then minimize person- and vehicle-seconds stopped."""
    return (-(result["arrived"] + result["pedestrians_arrived"]),
            result["vehicle_total_wait_s"] + result["pedestrian_total_wait_s"])


def scale_demand(demand, percent):
    if percent == 100 or not demand:
        return demand
    size = max(1, round(len(demand) * percent / 100))
    if size > 12000:
        raise ValueError("調整後超過 12,000 輛上限，請降低比例。")
    # Evenly sample or repeat sorted arrivals to retain the original time profile.
    return [demand[int((i + .5) * len(demand) / size)] for i in range(size)]


def simulate_scene(scene, config):
    percent = config.get("percent", 100)
    if type(percent) is not int or not 50 <= percent <= 200:
        raise ValueError("車流比例須為 50 至 200 的整數。")
    commands = config.get("commands", [])
    if not isinstance(commands, list) or len(commands) > 256:
        raise ValueError("本輪最多可調整 256 次時相。")
    layout = scene.get("json_layout")
    people = layout["pedestrians"] if layout else []
    if layout:
        config = {"center": [.5, .5], "arms": scene["arms"], "lane_counts": layout["lanes"]}
    elif "csv_demand" in scene:
        config = {"center": [.5, .5], "arms": scene["arms"]}

    def valid(point):
        return (isinstance(point, list) and len(point) == 2 and all(
                type(coord) in (float, int) and isfinite(coord) and 0 <= coord <= 1 for coord in point))

    center = config.get("center")
    anchors = config.get("arms")
    ring_size = config.get("ring_radius", 0)
    if (not valid(center) or not isinstance(anchors, list) or not 2 <= len(anchors) <= 16
            or not all(map(valid, anchors)) or type(ring_size) not in (int, float)
            or not isfinite(ring_size) or not 0 <= ring_size <= .24):
        raise ValueError("請標記中心與 2 至 16 個道路入口；圓環至少需要 3 個入口。")
    cx, cy = metric_point(center, scene["aspect"])
    road_points = [metric_point(anchor, scene["aspect"]) for anchor in anchors]
    order = sorted(range(len(road_points)),
                   key=lambda i: atan2(road_points[i][1] - cy, road_points[i][0] - cx))
    arms = [(atan2(road_points[i][1] - cy, road_points[i][0] - cx), *road_points[i]) for i in order]
    radius = ring_size * 120
    requested = config.get("lane_counts")
    if requested is not None and (not isinstance(requested, list) or len(requested) != len(arms)
            or any(not isinstance(pair, list) or len(pair) != 2
                   or any(type(n) is not int or not 1 <= n <= 6 for n in pair) for pair in requested)):
        raise ValueError("每個道路方向的車道數須在 1 至 6 之間。")
    if radius or "csv_demand" in scene:
        lane_counts = [[1, 1] for _ in arms]
    else:
        if requested is None:
            requested = suggest_lane_counts(scene, center, anchors)
        lane_counts = [requested[i] for i in order]
    if (radius and (len(arms) < 3 or radius < 5)) or any(
            hypot(x - cx, y - cy) <= radius + 10 for _, x, y in arms):
        raise ValueError("請把入口標記移到離中心或圓環較遠的路段。")
    if any((arms[(i + 1) % len(arms)][0] - angle) % tau < .18 for i, (angle, _, _) in enumerate(arms)):
        raise ValueError("兩個入口方向過近，請在不同道路上標記。")
    if layout:
        demand = layout["vehicles"]
    elif "csv_demand" in scene:
        demand = scene["csv_demand"]
    else:
        demand = route_demand(scene, (cx, cy), arms, radius)
    demand = scale_demand(demand, percent)
    with TemporaryDirectory() as path:
        directory = Path(path)
        if layout:
            write_network(directory, (cx, cy), arms, radius, lane_counts, layout["crosswalks"])
        else:
            write_network(directory, (cx, cy), arms, radius, lane_counts)
        network = ET.parse(directory / "generated.net.xml").getroot()
        def shape(element):
            return [[float(v) for v in point.split(",")] for point in element.get("shape").split()]

        network_edges = network.findall("edge")
        road_lanes = {edge.get("id"): [shape(lane) for lane in edge.findall("lane")
                                       if lane.get("allow") != "pedestrian"]
                      for edge in network_edges if edge.get("function") is None}
        lanes = [lane for road in road_lanes.values() for lane in road]

        def median_line(first, second):
            return [[(x + ox) / 2, (y + oy) / 2]
                    for (x, y), (ox, oy) in ((first[0], second[0]), (first[-1], second[-1]))]

        centerlines = [median_line(road_lanes[f"in{i}"][-1], road_lanes[f"out{i}"][-1][::-1])
                       for i in range(len(arms))]
        lane_dividers = [median_line(first, second) for road in road_lanes.values()
                         for first, second in zip(road, road[1:])]
        junctions = [shape(node) for node in network.findall("junction")
                     if not node.get("id").startswith(":") and node.get("shape")]
        crossings = [{"shape": shape(edge.find("lane")), "width": float(edge.find("lane").get("width"))}
                     for edge in network_edges if edge.get("function") == "crossing"]
        links = network.findall("connection")
        approaches = []
        for edge in network_edges:
            if not edge.get("id").startswith("in"):
                continue
            in_lanes = road_lanes[edge.get("id")]
            approaches.append({"line": in_lanes[0][-2:], "lane_ends": [lane[-2:] for lane in in_lanes],
                               "number": int(edge.get("id")[2:]) + 1,
                               "links": [int(link.get("linkIndex")) for link in links
                                         if link.get("from") == edge.get("id") and link.get("tl") == "center"]})
        signalized = network.find("tlLogic[@id='center']") is not None
        phases = compatible_phases(network.find("tlLogic[@id='center']"), links) if signalized else []
        crossing_edges = {edge.get("id"): edge for edge in network_edges if edge.get("function") == "crossing"}
        crossing_signals = defaultdict(set)
        if people:
            for link in links:
                crossing = crossing_edges.get(link.get("to"))
                if crossing is not None and link.get("tl") == "center":
                    inbound = next(edge for edge in crossing.get("crossingEdges").split()
                                   if edge.startswith("in"))
                    crossing_signals[int(inbound[2:])].add(int(link.get("linkIndex")))
            if not phases or not set(layout["crosswalks"]).issubset(crossing_signals):
                raise ValueError("SUMO 未生成可用的行人號誌。")
        pedestrian_links = sorted({i for indices in crossing_signals.values() for i in indices})
        phase_options = pedestrian_phase_options(phases, crossing_signals) if people else [phases]
        if commands and not phases:
            raise ValueError("這個路網沒有可調整的號誌時相。")
        routes = ET.Element("routes")
        for index, (depart, origin, destination, _) in enumerate(demand):
            vehicle = ET.SubElement(routes, "vehicle", id=str(index), depart=f"{depart:.3f}", departLane="best")
            edges = [f"in{origin}"]
            if radius:
                for offset in range((destination - origin) % len(arms)):
                    edges.append(f"ring{(origin + offset) % len(arms)}")
            edges.append(f"out{destination}")
            ET.SubElement(vehicle, "route", edges=" ".join(edges))
        if people:
            sidewalk_lengths = [
                float(network.find(f"edge[@id='in{i}']/lane[@allow='pedestrian']").get("length"))
                for i in range(len(arms))
            ]
            for index, (depart, origin, destination) in enumerate(people):
                start = max(0, sidewalk_lengths[origin] - 8)
                person = ET.SubElement(routes, "person", id=f"p{index}", depart=f"{depart:.3f}",
                                       departPos=f"{start:.3f}")
                ET.SubElement(person, "walk", {"from": f"in{origin}", "to": f"out{destination}",
                                               "arrivalPos": "8"})
            routes[:] = sorted(routes, key=lambda element: float(element.get("depart")))
        ET.ElementTree(routes).write(directory / "routes.xml", encoding="utf-8")

        last_depart = max(demand[-1][0] if demand else 0, people[-1][0] if people else 0)
        stop = round(last_depart + CLEARANCE_WINDOW_S) if demand else 75
        original = directory / "generated.net.xml"

        def trial(net, trace=False):
            args = [executable("sumo"), "-n", str(net), "-r", "routes.xml",
                    "--end", str(stop), "--seed", "981", "--step-length", str(STEP),
                    "--no-step-log", "true", "--time-to-teleport", "-1",
                    "--tripinfo-output", "trips.xml", "--fcd-output", "positions.xml",
                    "--fcd-output.attributes", "id,x,y,angle,speed,lane"]
            if trace and signalized:
                args.extend(["-a", "additional.xml"])
            run_sumo_command(args, directory)

            return read_metrics()

        def read_metrics():
            tripinfo = ET.parse(directory / "trips.xml").getroot()
            trips = tripinfo.findall("tripinfo")
            arrivals = sorted(float(trip.get("arrival")) for trip in trips)
            count = len(arrivals)
            total_wait = sum(float(trip.get("waitingTime")) for trip in trips)
            metrics = {"arrived": count, "last_exit_s": arrivals[-1] if count and count == len(demand) else None,
                       "last_arrival_s": arrivals[-1] if count else None,
                       "mean_wait_s": round(total_wait / count, 2) if count else None, "arrivals": arrivals}
            metrics.update(position_metrics(tripinfo, directory / "positions.xml", len(demand)))
            if people:
                metrics["vehicle_total_wait_s"] = total_wait
            return metrics

        baseline = baseline_type = agent_result = prior_reward = None
        decisions = []
        plan_signals = []
        recommended = False
        if signalized and demand and phases:
            cache_key = (percent, tuple(arms), tuple(map(tuple, lane_counts)), cx, cy, radius)
            cache = scene.setdefault("adaptive_rl", {})
            saved = cache.get(cache_key)
            settings = {
                "sumo": executable("sumo"), "stop": stop, "demand": demand,
                "ingresses": [f"in{i}" for i in range(len(arms))],
                "phases": [],
                "weights": saved["weights"] if saved else None, "commands": [],
                "penalize_long_wait": True, "last_depart": last_depart,
                "pedestrian_links": pedestrian_links if people else [],
                "crossing_edges": sorted(crossing_edges) if people else [],
                "pedestrian_crosswalks": [(origin + 1) % len(arms) for _, origin, _ in people],
            }

            def adaptive_run():
                (directory / "adaptive-input.json").write_text(json.dumps(settings), encoding="utf-8")
                script = Path(__file__).resolve().with_name("adaptive_rl.py")
                run_sumo_command([sys.executable, str(script)], directory)
                return json.loads((directory / "adaptive-output.json").read_text(encoding="utf-8"))

            if saved is None:
                baseline_program = None if scene.get("synthetic") else video_schedule(phases, demand, scene.get("duration", demand[-1][0]), stop)
                if baseline_program:
                    baseline_net = directory / "video-replay.net.xml"
                    install_program(original, baseline_net, baseline_program)
                    baseline = trial(baseline_net)
                    baseline_type = "observed"
                else:
                    baseline = trial(original)
                    baseline_type = "fixed"
                candidates = []
                for variant in phase_options:
                    settings.update(phases=[(sorted(moves), state) for moves, state in variant], weights=None)
                    if not people:
                        settings["penalize_long_wait"] = False
                        adaptive_run()
                        prior_reward = read_metrics()
                        settings["penalize_long_wait"] = True
                    evaluation = adaptive_run()
                    metrics = read_metrics()
                    candidates.append((metrics, evaluation, variant))
                best = min(range(len(candidates)), key=lambda i: pedestrian_policy_rank(candidates[i][0])) if people else 0
                agent_result, evaluation, phases = candidates[best]
                saved = {"baseline": baseline, "basis": baseline_type, "agent": agent_result,
                         "previous_reward": prior_reward, "phases": phases,
                         "weights": evaluation["weights"], "signals": evaluation["signals"]}
                if len(cache) >= 4:
                    cache.pop(next(iter(cache)))
                cache[cache_key] = saved
                replay = bool(commands) or best != len(candidates) - 1
            else:
                replay = True

            phases = saved["phases"]
            validate_commands(commands, len(phases), stop)
            baseline, baseline_type, agent_result = saved["baseline"], saved["basis"], saved["agent"]
            prior_reward = saved["previous_reward"]
            plan_signals = saved["signals"]
            if replay:
                settings.update(phases=[(sorted(moves), state) for moves, state in phases],
                                weights=saved["weights"], commands=commands)
                evaluation = adaptive_run()
            run = read_metrics() if replay else agent_result
            signals, decisions = evaluation["signals"], evaluation["decisions"]
            clearance, reference = agent_result["last_exit_s"], baseline["last_exit_s"]
            recommended = (baseline_type == "observed" and clearance is not None
                           and reference is not None and clearance < reference)
        else:
            if signalized:
                additional = ET.Element("additional")
                ET.SubElement(additional, "timedEvent", type="SaveTLSStates", source="center", dest="signals.xml")
                ET.ElementTree(additional).write(directory / "additional.xml", encoding="utf-8")
            run = trial(original, trace=True)
            signals = plan_signals = read_signals(directory) if signalized else []

        frames = []
        stopped_since = {}
        for step in ET.parse(directory / "positions.xml").getroot():
            time = float(step.get("time"))
            positions = []
            stopped_now = {}
            walkers = [[float(person.get("x")), float(person.get("y")), float(person.get("speed"))]
                       for person in step.findall("person")]
            for vehicle in step.findall("vehicle"):
                lane = vehicle.get("lane", "")
                approach = int(lane.split("_")[0][2:]) + 1 if lane.startswith("in") else 0
                speed = float(vehicle.get("speed"))
                vehicle_id = int(vehicle.get("id"))
                wait = 0
                if approach and speed < .1:
                    started = stopped_since.get(vehicle_id, time)
                    stopped_now[vehicle_id] = started
                    wait = time - started
                positions.append([vehicle_id, float(vehicle.get("x")), float(vehicle.get("y")),
                                  float(vehicle.get("angle")), approach, speed, wait])
            stopped_since = stopped_now
            frames.append([time, positions, walkers] if people else [time, positions])
        arrived = run["arrived"]
        if demand and arrived == len(demand):
            while (len(frames) > 1 and not any(frames[-2][1:])
                   and frames[-1][0] > last_depart):
                frames.pop()
        duration = frames[-1][0] if frames else 0
    return {"lanes": lanes, "junctions": junctions, "frames": frames, "crossings": crossings,
            "approaches": approaches, "centerlines": centerlines, "lane_dividers": lane_dividers,
            "lane_counts": lane_counts, "signals": [item for item in signals if item[0] <= duration],
            "agent_signals": [item for item in plan_signals if item[0] <= duration],
            "pedestrians": len(people), "pedestrian_links": pedestrian_links if people else [],
            "phases": [{"state": state, "pedestrian": any(a < 0 for a, _ in movements),
                        "movements": [[a + 1, b + 1] for a, b in sorted(movements) if a >= 0]}
                       for movements, state in phases],
            "demand": [[time, a + 1, b + 1] for time, a, b, _ in demand],
            "minimum_green_s": MIN_GREEN, "duration": duration, "simulation_end_s": stop,
            "clearance_window_s": CLEARANCE_WINDOW_S if demand else None,
            "vehicles": len(demand), "arrived": arrived, "arrivals": run["arrivals"],
            "pedestrians_arrived": run["pedestrians_arrived"],
            "decisions": [item for item in decisions if item[0] <= duration],
            "comparison": {"agent": agent_result, "baseline": baseline, "previous_reward": prior_reward,
                           "recommended": recommended,
                           "controlled": run if commands else None, "baseline_type": baseline_type,
                           "training_episodes": TRAINING_EPISODES if agent_result is not None else 0, "signalized": signalized}}
