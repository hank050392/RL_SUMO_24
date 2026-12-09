"""Convert per-vehicle or interval CSV observations to SUMO demand."""

import csv
import io
from datetime import time
from math import ceil, isfinite
from random import Random

from video_import import ARMS, VideoTraffic

TRACK_HEADER = ("arrival_s", "arm", "exit", "exit_s")
MAX_VEHICLES = 12000
MAX_SECONDS = 86400


def clock(value):
    if value[1:2] == ":":
        value = "0" + value
    parsed = time.fromisoformat(value)
    if parsed.tzinfo is not None:
        raise ValueError
    return parsed.hour * 3600 + parsed.minute * 60 + parsed.second + parsed.microsecond / 1e6


def load_traffic_csv(payload):
    try:
        reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
        names = [name.strip().lower() for name in (reader.fieldnames or [])]
    except (UnicodeError, csv.Error) as error:
        raise ValueError("請使用 UTF-8 編碼的 CSV。") from error
    timed = {"arrival_s", "arm", "exit"} <= set(names)
    counted = {"start", "end", "arm", "exit"} <= set(names) and bool(
        {"observed_count", "pcu_per_hour"} & set(names))
    if len(names) != len(set(names)) or not (timed or counted):
        raise ValueError("CSV 需要 arrival_s,arm,exit，或 start,end,arm,exit 加上 observed_count 或 pcu_per_hour。")
    reader.fieldnames = names
    rows, observations, intervals = [], [], []
    duration, total = 0, 0
    dates = set()
    rules = set()
    try:
        for row in reader:
            try:
                if None in row or None in row.values():
                    raise ValueError
                arm, exit_arm = (row[key].strip().upper() for key in ("arm", "exit"))
                if arm not in tuple(ARMS) or exit_arm not in tuple(ARMS) or arm == exit_arm:
                    raise ValueError
                if timed:
                    rules.add(row.get("counting_rule", "").strip())
                    arrival = float(row["arrival_s"])
                    if not 0 <= arrival < MAX_SECONDS:
                        raise ValueError
                    rows.append((arrival, "car", arm, exit_arm))
                    exit_s = row.get("exit_s", "").strip()
                    end = arrival
                    if exit_s:
                        end = float(exit_s)
                        if not arrival <= end <= MAX_SECONDS:
                            raise ValueError
                        entry_s = row.get("junction_entry_s", "").strip()
                        entry = float(entry_s) if entry_s else None
                        if entry is not None and not arrival <= entry <= end:
                            raise ValueError
                        observations.append(((arrival, arm, exit_arm, end), entry))
                    elif row.get("junction_entry_s", "").strip():
                        raise ValueError
                    duration = max(duration, ceil(end))
                    total += 1
                else:
                    start, end = (clock(row[key].strip()) for key in ("start", "end"))
                    if end < start:
                        end += MAX_SECONDS
                    if end <= start:
                        raise ValueError
                    observed = row.get("observed_count", "").strip()
                    count = int(observed) if observed else float(row["pcu_per_hour"]) * (end - start) / 3600
                    if not isfinite(count) or not 0 <= count <= MAX_VEHICLES:
                        raise ValueError
                    count = round(count)
                    intervals.append((start, end, arm, exit_arm, count))
                    if row.get("date", "").strip():
                        dates.add(row["date"].strip())
                    total += count
                if total > MAX_VEHICLES:
                    raise ValueError(f"上限為 {MAX_VEHICLES:,} 輛，請縮短資料時段。")
            except (ValueError, KeyError, OverflowError) as error:
                detail = str(error) if str(error).startswith("上限") else "請檢查時間、方向（N/E/S/W）與車數。"
                raise ValueError(f"CSV 第 {reader.line_num} 行，{detail}") from error
    except csv.Error as error:
        raise ValueError(f"CSV 第 {reader.line_num} 行的引號或欄位格式有誤。") from error
    if not total:
        raise ValueError("CSV 沒有可模擬的車流。")
    if len(dates) > 1:
        raise ValueError("時段流量 CSV 請一次匯入同一天的資料。")
    if not timed:
        start_at = min(start for start, *_ in intervals)
        duration = ceil(max(end for _, end, *_ in intervals) - start_at)
        rng = Random(981)
        for start, end, arm, exit_arm, count in sorted(intervals):
            rows.extend((start - start_at + (i + rng.random()) * (end - start) / count,
                         "car", arm, exit_arm) for i in range(count))
    if observations and len(observations) != total:
        raise ValueError("使用原始離開時間時，每輛車都需填寫 exit_s。")
    observations.sort(key=lambda observed: observed[0])
    events = [event for event, _ in observations]
    return VideoTraffic(max(1, duration), sorted(rows), sorted(event[3] for event in events),
                        "csv_tracks" if timed else "csv_counts", sorted(events),
                        bool(events and rules == {"center_gates_v1"} and min(rows)[0] == 0),
                        [entry for _, entry in observations])
