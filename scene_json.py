"""Read the versioned JSON format for a signalized four-way junction."""
import json
from math import isfinite

from traffic_csv import MAX_VEHICLES

# Matches the generated SUMO approach order around the junction.
ARMS = "SENW"
MAX_DURATION = 7200


def read_scene_json(payload):
    try:
        data = json.loads(payload)
        if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
            raise ValueError("版本須為 1")
        junction = data["junction"]
        roads = junction["lanes"]
        if not isinstance(roads, dict) or set(roads) != set(ARMS):
            raise ValueError("車道設定須包含 S、E、N、W")
        lanes = [roads[arm] for arm in ARMS]
        if any(not isinstance(pair, list) or len(pair) != 2 or
               any(type(n) is not int or not 1 <= n <= 6 for n in pair) for pair in lanes):
            raise ValueError("車道請填 [入口車道數, 出口車道數]，每項須介於 1 至 6")
        crossings = junction["crosswalks"]
        if not isinstance(crossings, list) or any(c not in tuple(ARMS) for c in crossings):
            raise ValueError("行穿線須用 N/E/S/W 指定所在道路")
        crossings = set(crossings)
        vehicles, pedestrians = data["vehicles"], data.get("pedestrians", [])
        if (not isinstance(vehicles, list) or not vehicles or len(vehicles) > MAX_VEHICLES
                or not isinstance(pedestrians, list) or len(pedestrians) > MAX_VEHICLES):
            raise ValueError("請提供 1 至 12,000 筆車輛，行人最多 12,000 筆")

        def depart(row):
            t = row["arrival_s"]
            if type(t) not in (float, int) or not isfinite(t) or not 0 <= t <= MAX_DURATION:
                raise ValueError("arrival_s 須介於 0 至 7200 秒")
            return t

        cars = []
        for row in vehicles:
            start, end = row["from"], row["to"]
            if start not in tuple(ARMS) or end not in tuple(ARMS) or start == end:
                raise ValueError("車輛的 from、to 須為不同道路方向")
            cars.append((depart(row), ARMS.index(start), ARMS.index(end), None))
        people = []
        for row in pedestrians:
            arm = row["crosswalk"]
            if arm not in crossings:
                raise ValueError("行人指定的行穿線須存在於 crosswalks")
            i = ARMS.index(arm)
            people.append((depart(row), (i - 1) % 4, (i + 1) % 4))
    except (UnicodeError, KeyError, TypeError, OverflowError) as error:
        raise ValueError("JSON 場景欄位不完整或格式錯誤。") from error
    except ValueError as error:
        raise ValueError(f"JSON 場景無效：{error}") from error
    return {"lanes": lanes, "crosswalks": [ARMS.index(c) for c in ARMS if c in crossings],
            "vehicles": sorted(cars), "pedestrians": sorted(people)}
