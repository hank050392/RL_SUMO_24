"""Extract complete approach-to-exit tracks from a fixed-view junction video."""

from collections import Counter
from dataclasses import dataclass, field
from importlib.util import find_spec
from math import ceil, hypot, isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock, Thread
from uuid import uuid4

ARMS = "NESW"
ANALYSIS_FPS = 5


class AerialDetector:
    def __init__(self, model):
        import cv2
        import numpy as np

        self.cv, self.np = cv2, np
        cv2.setNumThreads(2)
        self.net = cv2.dnn.readNetFromONNX(str(model))

    def boxes(self, image):
        cv, np = self.cv, self.np
        h, w = image.shape[:2]
        size = 640
        ratio = size / max(w, h)
        resized_width, resized_height = round(w * ratio), round(h * ratio)
        padded = np.full((size, size, 3), 114, dtype=np.uint8)
        padded[:resized_height, :resized_width] = cv.resize(image, (resized_width, resized_height))
        self.net.setInput(cv.dnn.blobFromImage(padded, scalefactor=1 / 255, swapRB=True))
        results = self.net.forward()[0].T
        scores = results[:, 4:].max(axis=1)
        labels = results[:, 4:].argmax(axis=1)
        # VisDrone classes 3–9 cover cars, vans, trucks, tricycles, buses and motorcycles.
        selected = (labels >= 3) & (scores >= .25)
        boxes = results[selected, :4].copy()
        boxes[:, :2] -= boxes[:, 2:] / 2
        kept = cv.dnn.NMSBoxes(boxes.tolist(), scores[selected].tolist(), .25, .45)
        scale_x, scale_y = size / resized_width, size / resized_height
        return [(max(0, x * scale_x), max(0, y * scale_y),
                 min(1, (x + width) * scale_x), min(1, (y + height) * scale_y))
                for x, y, width, height in boxes[np.asarray(kept, dtype=int).ravel()]
                if 0 <= (x + width / 2) * scale_x <= 1 and 0 <= (y + height / 2) * scale_y <= 1]


@dataclass
class Track:
    x: float
    y: float
    time: float
    arm: str | None
    first_seen: float
    vx: float = 0
    vy: float = 0
    entered_at: float | None = None
    exit_arm: str | None = None
    exit_seen: float | None = None
    gate_arrival: float | None = None
    number: int = 0


@dataclass(frozen=True)
class VideoTraffic:
    duration: int
    rows: list
    exit_times: list
    source: str = "video"
    events: list = field(default_factory=list)
    gate_counting: bool = False
    entries: list = field(default_factory=list)


def infer_missing_arm(rows):
    """Suggest a T only when three arms carry repeated traffic in both directions."""
    incoming = Counter(arm for _, _, arm, _ in rows)
    outgoing = Counter(exit_arm for _, _, _, exit_arm in rows)
    used = incoming.keys() | outgoing.keys()
    if len(used) == 3 and len(rows) >= 12 and all(
            incoming[arm] >= 2 and outgoing[arm] >= 2 for arm in used):
        return next(arm for arm in ARMS if arm not in used)
    return ""


class TurnTracker:
    def __init__(self, region, gate_margin=None):
        self.region = region
        if region is not None:
            self.left, self.top, self.right, self.bottom = region
        self.gate_margin = gate_margin
        self.tracks = []
        self.events = []
        self.entries = []
        self.next_number = 0

    def distance(self, arm, x, y):
        return {"N": self.top - y, "E": x - self.right,
                "S": y - self.bottom, "W": self.left - x}[arm]

    def gate_distance(self, arm):
        span = self.right - self.left if arm in "EW" else self.bottom - self.top
        return self.gate_margin * span

    def zone(self, x, y):
        if self.region is None:
            return None
        horizontal = self.left <= x <= self.right
        vertical = self.top <= y <= self.bottom
        if horizontal and vertical:
            return "center"
        if horizontal:
            return "N" if y < self.top else "S"
        if vertical:
            return "W" if x < self.left else "E"
        return None

    def update(self, boxes, time):
        centers = [((a + c) / 2, (b + d) / 2) for a, b, c, d in boxes]
        self.tracks = [track for track in self.tracks if time - track.time <= 0.85]
        matches = []
        for i, track in enumerate(self.tracks):
            dt = time - track.time
            for j, (x, y) in enumerate(centers):
                distance = hypot(x - track.x - track.vx * dt, y - track.y - track.vy * dt)
                if distance <= 0.022 + 0.080 * dt:
                    matches.append((distance, i, j))
        tracks_used, detections_used = set(), set()
        for _, i, j in sorted(matches):
            if i in tracks_used or j in detections_used:
                continue
            tracks_used.add(i)
            detections_used.add(j)
            track = self.tracks[i]
            x, y = centers[j]
            dt = time - track.time
            prev_x, prev_y = track.x, track.y
            track.vx = (0.35 * track.vx + 0.65 * (x - track.x) / dt)
            track.vy = (0.35 * track.vy + 0.65 * (y - track.y) / dt)
            track.x, track.y, track.time = x, y, time
            zone = self.zone(x, y)
            if track.arm is None:
                continue
            if track.entered_at is None:
                if self.gate_margin is not None and track.gate_arrival is None and zone in (track.arm, "center"):
                    before = self.distance(track.arm, prev_x, prev_y)
                    after = self.distance(track.arm, x, y)
                    gate = self.gate_distance(track.arm)
                    if before >= gate > after:
                        track.gate_arrival = time - dt * (gate - after) / (before - after)
                if zone == "center":
                    track.entered_at = float(time)
                continue
            if zone and zone != "center" and zone != track.arm:
                if track.exit_arm == zone:
                    arrival = track.first_seen if self.gate_margin is None else track.gate_arrival
                    if arrival is not None:
                        self.events.append((round(float(arrival), 2), track.arm, zone,
                                            round(float(track.exit_seen), 2)))
                        self.entries.append(track.entered_at)
                    track.arm = None
                else:
                    track.exit_arm, track.exit_seen = zone, time
                    if self.gate_margin is not None:
                        before = self.distance(zone, prev_x, prev_y)
                        after = self.distance(zone, x, y)
                        if before <= 0 < after:
                            track.exit_seen = time - dt * after / (after - before)
            else:
                track.exit_arm, track.exit_seen = None, None
        for j, (x, y) in enumerate(centers):
            if j not in detections_used:
                zone = self.zone(x, y)
                self.tracks.append(Track(x, y, time, zone if zone and zone in ARMS else None,
                                         time, number=self.next_number))
                self.next_number += 1
        return [[track.number, round(float(track.x), 4), round(float(track.y), 4)]
                for track in self.tracks if track.time == time]


class VideoImport:
    def __init__(self, model):
        self.model = model
        self.lock = Lock()
        self.report = {"status": "idle"}
        self.traffic = None
        self.completed = None
        self.scene = None

    def submit(self, source, length, region, gate_margin=.18, scene_view=False):
        if find_spec("cv2") is None:
            raise ValueError("請先執行 python -m pip install -r requirements-camera.txt")
        with self.lock:
            if self.report["status"] == "analyzing":
                raise ValueError("上一段影片還在分析。")
            previous = self.report
            self.report = {"status": "analyzing", "progress": 0, "tracks": 0}
        path = None
        try:
            with NamedTemporaryFile(suffix=".mp4", delete=False) as temp:
                path = Path(temp.name)
                while length:
                    chunk = source.read(min(length, 1024 * 1024))
                    if not chunk:
                        raise ValueError("影片上傳不完整，請重新選取。")
                    temp.write(chunk)
                    length -= len(chunk)
            Thread(target=self.analyze, args=(path, region, gate_margin, scene_view), daemon=True).start()
        except BaseException:
            if path is not None:
                path.unlink(missing_ok=True)
            with self.lock:
                self.report = previous
            raise
        return self.snapshot()

    def analyze(self, path, region, gate_margin=.18, scene_view=False):
        capture = None
        try:
            detector = AerialDetector(self.model)
            cv = detector.cv
            capture = cv.VideoCapture(str(path))
            fps = capture.get(cv.CAP_PROP_FPS)
            total = capture.get(cv.CAP_PROP_FRAME_COUNT)
            if not capture.isOpened() or not isfinite(fps) or fps <= 0:
                raise ValueError("無法讀取影片。請試用可播放的 MP4 影片。")
            tracker = TurnTracker(None if scene_view else region, gate_margin=gate_margin)
            stride = max(1, round(fps / ANALYSIS_FPS))
            if scene_view and isfinite(total) and total > 0:
                stride = max(stride, ceil(total / 3000))
            frame = 0
            scene_frames, backgrounds = [], []
            next_scene_time = 0
            scene_interval = stride / fps
            background_gap = max(1, ceil(total / (15 * stride))) if isfinite(total) and total > 0 else 20
            while capture.grab():
                if frame % stride == 0:
                    ok, image = capture.retrieve()
                    if not ok:
                        raise ValueError("影片解碼中斷，請確認檔案完整。")
                    time = frame / fps
                    points = tracker.update(detector.boxes(image), time)
                    if scene_view:
                        if time >= next_scene_time:
                            scene_frames.append([round(time, 3), points])
                            # Keep the full time range if duration metadata is missing.
                            if len(scene_frames) >= 3200:
                                scene_frames = scene_frames[::2]
                                scene_interval *= 2
                            next_scene_time = time + scene_interval * 0.97
                        if len(backgrounds) < 15 and frame % (background_gap * stride) == 0:
                            height, width = image.shape[:2]
                            scale = min(1, 960 / max(width, height))
                            backgrounds.append(cv.resize(image, (max(1, round(width * scale)),
                                                                 max(1, round(height * scale))),
                                                         interpolation=cv.INTER_AREA))
                    if frame % (stride * 5) == 0:
                        with self.lock:
                            self.report.update(progress=min(99, int(100 * frame / total)) if total > 0 else 0,
                                               tracks=len(tracker.events))
                frame += 1
            if total > 0 and frame + 1 < total:
                raise ValueError("影片解碼中斷，請確認檔案完整。")
            if scene_view:
                if not backgrounds:
                    raise ValueError("影片沒有可用影格。")
                scene_id = uuid4().hex
                background = detector.np.median(backgrounds, axis=0).astype(detector.np.uint8)
                ok, jpeg = cv.imencode(".jpg", background, [cv.IMWRITE_JPEG_QUALITY, 88])
                if not ok:
                    raise ValueError("無法產生影片底圖。")
                scene = {"id": scene_id, "duration": round(frame / fps, 3), "frames": scene_frames,
                         "aspect": background.shape[1] / background.shape[0]}
                with self.lock:
                    self.scene = (scene_id, scene, jpeg.tobytes())
                    self.report = {"status": "ready", "tracks": 0, "progress": 100,
                                   "duration": scene["duration"], "scene_id": scene_id,
                                   "has_detections": any(points for _, points in scene_frames)}
                return
            if not tracker.events:
                raise ValueError("沒有完整穿過兩道計數線的車輛。請調整計數框或選用較完整的俯視影片。")
            origin = min(event[0] for event in tracker.events)
            observations = sorted((round(a - origin, 2), arm, out, round(b - origin, 2),
                                   round(entry - origin, 2))
                                  for (a, arm, out, b), entry in zip(tracker.events, tracker.entries))
            events = [row[:4] for row in observations]
            duration = frame / fps - origin
            rows = sorted((arrival, "car", arm, exit_arm) for arrival, arm, exit_arm, _ in events)
            exits = sorted(exit_time for _, _, _, exit_time in events)
            counts = Counter((arm, exit_arm) for _, _, arm, exit_arm in rows)
            with self.lock:
                self.traffic = VideoTraffic(ceil(duration), rows, exits, events=events, gate_counting=True,
                                            entries=[row[4] for row in observations])
                self.report = {"status": "ready", "tracks": len(rows), "progress": 100,
                               "duration": round(duration, 2),
                               "turns": [[arm, exit_arm, count] for (arm, exit_arm), count in sorted(counts.items())]}
                self.completed = self.report
        except Exception as error:
            with self.lock:
                message = str(error) if isinstance(error, ValueError) else "影片分析失敗，請確認影片格式與辨識套件。"
                self.report = {"status": "error", "error": message}
        finally:
            if capture is not None:
                capture.release()
            path.unlink(missing_ok=True)

    def register_scene(self, scene):
        scene_id = uuid4().hex
        with self.lock:
            if self.report["status"] == "analyzing":
                raise ValueError("上一段影片還在分析。")
            self.scene = (scene_id, scene, None)
        return scene_id

    def scene_result(self, scene_id):
        with self.lock:
            return self.scene[1:] if self.scene and self.scene[0] == scene_id else None

    def snapshot(self):
        with self.lock:
            return dict(self.report)

    def result(self):
        with self.lock:
            if self.traffic is None:
                raise ValueError("請先完成影片分析。")
            return self.traffic

    def completed_report(self):
        with self.lock:
            return self.completed

    def completed_events(self):
        with self.lock:
            return self.traffic.events if self.traffic else []
