"""Estimate relative road demand from Taichung detector snapshots."""
from datetime import datetime, timedelta, timezone
from math import cos, hypot, isfinite, radians
from threading import Lock
from time import monotonic
from urllib.request import urlopen
import json
import re

BASE = "https://newdatacenter.taichung.gov.tw/api/v1/no-auth/resource.download?rid="
SITES = "50d116d1-e787-4322-ab2f-ebbdfa1f8ef0"
FLOW = "f2cc28e7-ebea-4be1-9088-df367251623a"
TW = timezone(timedelta(hours=8))
_cache = {}
_lock = Lock()


def download(resource, ttl):
    with _lock:
        expires, records = _cache.get(resource, (0, None))
        if expires > monotonic():
            return records
        with urlopen(BASE + resource, timeout=6) as response:
            data = json.loads(response.read(8000000).decode("utf-8-sig"))
        if isinstance(data, dict):
            data = data.get("records", data.get("data"))
        if not isinstance(data, list):
            raise ValueError("unexpected VD response")
        rows = [{k.lower().strip(): str(v).strip() for k, v in row.items()}
                for row in data if isinstance(row, dict)]
        _cache[resource] = monotonic() + ttl, rows
        return rows


def road_key(name):
    return re.sub(r"[一二三四五六七八九十0-9]+段$", "", name.replace("台", "臺"))


def select_sites(match, sites, flows, now):
    roads = {road_key(name) for name in match["name"].split(" × ")}
    locations = {}
    for site in sites:
        try:
            dx = (float(site["x"]) - match["lon"]) * cos(radians(match["lat"]))
            dy = float(site["y"]) - match["lat"]
            distance = 111320 * hypot(dx, dy)
            if distance <= 300 and site["id"]:
                locations[site["id"]] = distance
        except (KeyError, ValueError):
            continue
    selected = {}
    for row in flows:
        try:
            key = row["id"]
            if key not in locations:
                continue
            road = road_key(row["roadname"])
            if road not in roads:
                continue
            stamp = datetime.fromisoformat(row["updatetime"].replace("/", "-"))
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=TW)
            volume = float(row["totalvol"])
            if not isfinite(volume) or not 0 <= volume <= 100000:
                continue
            if not 0 <= (now - stamp).total_seconds() <= 900:
                continue
            candidate = (locations[key], key, stamp.astimezone(TW), volume)
            if road not in selected or candidate[0] < selected[road][0]:
                selected[road] = candidate
        except (KeyError, ValueError, OverflowError):
            continue
    return selected


def estimate(match):
    lat, lon = match["lat"], match["lon"]
    if not (23.95 <= lat <= 24.48 and 120.43 <= lon <= 121.46):
        return None, "臺中查詢範圍外，採用合成車流。"
    try:
        sites = download(SITES, 86400)
        flows = download(FLOW, 60)
    except (OSError, ValueError):
        return None, "臺中 VD 資料服務未回應或格式不符，採用合成車流。"
    selected = select_sites(match, sites, flows, datetime.now(TW))
    roads = [road_key(arm[3]) for arm in match["arms"]]
    if len(selected) < 2 or any(name not in selected for name in roads):
        return None, "300 公尺內缺少各道路近 15 分鐘的有效 VD 資料，採用合成車流。"
    stamps = [site[2] for site in selected.values()]
    total = sum(site[3] for site in selected.values())
    if max(stamps) - min(stamps) > timedelta(seconds=60) or not total:
        return None, "VD 更新時間差超過一分鐘或總量為零，採用合成車流。"
    lanes = [arm[2][0] for arm in match["arms"]]
    counts = []
    for road, n in zip(roads, lanes):
        road_lanes = sum(k for name, k in zip(roads, lanes) if name == road)
        share = selected[road][3] / total
        counts.append(round(30 * sum(lanes) * share * n / road_lanes))
    details = "；".join(
        f"{road} VD {key}（約 {distance:.0f} m，{stamp:%m/%d %H:%M}，TotalVol {vol:g}）"
        for road, (distance, key, stamp, vol) in selected.items())
    return counts, "臺中市交通局｜" + details + "。依道路流量比例與入口車道分配，總需求、方向及轉向為推估。"
