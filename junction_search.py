"""Taiwan junction lookup and reproducible synthetic demand."""
from collections import defaultdict
from math import atan2, cos, hypot, radians, tau
import json
import os
import random
import taichung_vd
import re
import socket
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def search_page(html):
    if os.getenv("TRAFFIC_HOST_GPS") == "1":
        return html.replace('<option value="host">', '<option value="host" selected>')
    return html


def host_position():
    if os.getenv("TRAFFIC_HOST_GPS") != "1":
        raise ValueError("主機 GPS 未啟用，請使用裝置定位或輸入縣市與兩條路名。")
    try:
        with socket.create_connection(("127.0.0.1", 2947), timeout=3) as sock:
            sock.sendall(b'?WATCH={"enable":true,"json":true};\n')
            deadline = time.monotonic() + 5
            with sock.makefile() as stream:
                while time.monotonic() < deadline:
                    line = stream.readline(65536)
                    if not line:
                        break
                    fix = json.loads(line)
                    if fix.get("class") == "TPV" and fix.get("mode", 0) >= 2:
                        return [round(float(fix["lat"]), 3), round(float(fix["lon"]), 3)]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    raise ValueError("主機尚未取得 GPS 定位，請確認 gpsd 或使用完整路口。")


def lookup(query, position):
    if not isinstance(query, str) or len(query) > 80:
        raise ValueError("請輸入路口名稱。")
    query = query.strip().replace("台", "臺")
    region = re.match(r"^([一-鿿]{2,3}?[市縣])\s*([一-鿿]{1,4}?[區鄉鎮市])?", query)
    prefix = "[out:json][timeout:20];"
    if region:
        query = query[region.end():].strip()
        city, district = region.groups()
        city = city.replace("臺", "[台臺]")
        prefix += f'area["boundary"="administrative"]["name"~"^{city}$"]->.city;' 
        scope = "(area.city)"
        if district:
            prefix += f'area["boundary"="administrative"]["name"="{district}"]->.district;'
            scope += "(area.district)"
        position = None
    else:
        if not isinstance(position, list) or len(position) != 2 or any(
                type(v) not in (int, float) or not -limit <= v <= limit
                for v, limit in zip(position, (90, 180))):
            raise ValueError("請先定位，或輸入縣市及兩條道路，例如「臺中市南區 興大路與學府路」。")
        scope = f"(around:2000,{position[0]:.3f},{position[1]:.3f})"
    query = re.sub(r"\s*([與、，,/／&＆×])\s*", r"\1", query)
    names = re.split(r"[、，,與/／&＆×\s]+", re.sub("交叉口$|交會口$|(?<=路)口$","",query).strip()) if query else []
    if len(names) > 2 or (region and len(names) != 2) or any(
            not re.fullmatch(r"[一-鿿A-Za-z0-9]{1,30}", n) for n in names):
        raise ValueError("請用「與」或斜線分隔兩條路名，遠端搜尋需填縣市。")
    roads = '["highway"~"^(primary|secondary|tertiary|residential|unclassified|living_street|trunk)$"]'
    if region:
        patterns = [name.replace("臺", "[台臺]") for name in names]
        selector = '["name"~"^(' + "|".join(patterns) + ')"]'
    else:
        selector = '["name"]'
    statement = prefix + f"way{roads}{selector}{scope};out geom;"
    req = Request("https://overpass-api.de/api/interpreter",
                  urlencode({"data": statement}).encode(), {"User-Agent": "TrafficAgent-SUMO/1.0"})
    try:
        with urlopen(req, timeout=28) as response:
            data = json.loads(response.read(12000000))
        if data.get("remark"):
            raise ValueError
    except (OSError, ValueError):
        raise ValueError("OpenStreetMap 查詢逾時或服務忙碌，請稍後再試。") from None
    return intersections(data["elements"], names, position)


def intersections(ways, names, position):
    nodes = defaultdict(dict)
    centers = {}
    for way in ways:
        tags = way["tags"]
        points = way["geometry"]
        for i, key in enumerate(way["nodes"]):
            center = points[i]
            centers[key] = (center["lat"], center["lon"])
            for j in (i-1, i+1):
                if 0 <= j < len(points):
                    nodes[key][way["nodes"][j]] = (points[j], tags, j > i)
    matches = []
    for key, branches in nodes.items():
        lat, lon = centers[key]
        scale = cos(radians(lat))
        distance = round(111320 * hypot(lat-position[0], (lon-position[1])*scale)) if position else None
        if distance is not None and distance > 2000:
            continue
        labels = sorted({tags["name"] for _, tags, _ in branches.values()})
        if not 3 <= len(branches) <= 6 or len(labels) < 2:
            continue
        if names and not any(all(label.replace("台","臺").startswith(n) for label,n in zip(pair,names))
                             for pair in ((a,b) for a in labels for b in labels if a != b)):
            continue
        arms = []
        for point, tags, forward in branches.values():
            if tags.get("oneway") in ("yes","1","true","-1") or tags.get("junction") == "roundabout":
                break
            dx, dy = (point["lon"]-lon)*scale, point["lat"]-lat
            length = hypot(dx, dy)
            if not length:
                break
            def count(field, default):
                value = tags.get(field, "")
                return int(value) if value.isascii() and value.isdigit() and len(value)<3 else default
            total = count("lanes", 2)
            f = count("lanes:forward", max(1,total//2))
            b = count("lanes:backward", max(1,total-f))
            if max(f,b)>6 or min(f,b)<1:
                break
            anchor = [.5+.45*dx/length, .5-.45*dy/length]
            angle = atan2((1-anchor[1])*120-60, anchor[0]*120-60)
            arms.append((angle,anchor,[b,f] if forward else [f,b], tags["name"]))
        if len(arms)!=len(branches):
            continue
        arms.sort()
        if any((arms[(i+1)%len(arms)][0]-a[0])%tau < .2 for i,a in enumerate(arms)):
            continue
        matches.append(dict(node=key, name=" × ".join(labels), distance=distance,
                            lat=round(lat,5), lon=round(lon,5), arms=arms))
    matches.sort(key=lambda row: row["distance"] or 0)
    return matches[:12]


def build_scene(match, counts=None):
    arms = match["arms"]
    rng = random.Random(match["node"])
    vehicles = []
    for i, (angle, _, lanes, _) in enumerate(arms):
        exits = [j for j in range(len(arms)) if j != i]
        weights = [5 if cos(arms[j][0]-angle)<-.85 else 1 for j in exits]
        if counts is not None:
            for _ in range(counts[i]):
                arrival = round(rng.uniform(0, 300), 2)
                vehicles.append((arrival, i, rng.choices(exits, weights)[0], None))
            continue
        arrival = 0
        while True:
            arrival += rng.expovariate(lanes[0]/10)
            if arrival > 300:
                break
            vehicles.append((round(arrival,2), i, rng.choices(exits, weights)[0], None))
    return {"aspect":1, "arms":[a[1] for a in arms], "synthetic":True,
            "json_layout":{"lanes":[a[2] for a in arms], "crosswalks":[],
                           "vehicles":sorted(vehicles), "pedestrians":[]}}


def handle(store, payload):
    data = json.loads(payload)
    if not isinstance(data, dict):
        raise ValueError("路口查詢格式錯誤。")
    if data.get("action") == "stadium":
        from pathlib import Path
        from scene_json import read_scene_json
        from scene_network import CSV_ARMS
        path = Path(__file__).parent / "data" / "c04_stadium_release.json"
        scene = {"aspect": 1, "arms": CSV_ARMS, "json_layout": read_scene_json(path.read_bytes())}
        return {"scene_id": store.register_scene(scene)}
    if data.get("action") == "select":
        match = getattr(store, "junctions", {}).get(str(data.get("node")))
        if not match:
            raise ValueError("請重新搜尋路口。")
        counts, note = taichung_vd.estimate(match)
        scene = build_scene(match, counts)
        return {"scene_id": store.register_scene(scene), "note": note,
                "source": "VD 比例推估" if counts is not None else "合成車流"}
    position = host_position() if data.get("host") else data.get("position")
    rows = lookup(data.get("query",""), position)
    store.junctions = {str(row["node"]):row for row in rows}
    return {"results":[{k:v for k,v in row.items() if k!="arms"} for row in rows]}
