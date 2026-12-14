"""One C04 camera or a local replay. Only aggregate queue estimates feed SUMO advice."""

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import blake2b
from http.client import HTTPException
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic
from urllib.request import urlopen

C04_STREAM = "https://tcnvr1.taichung.gov.tw/2b8271c4"
C04_POLYGON = ((0.31, 0.40), (0.55, 0.40), (0.575, 0.23), (0.485, 0.23))
GONGYI_STREAM = "https://tcnvr5.taichung.gov.tw/ba31aa33"
GONGYI_POLYGON = ((0.31, 0.22), (0.456, 0.22), (0.492, 0.072), (0.436, 0.072))
MAX_JPEG_BYTES = 4 * 1024 * 1024
STOP_SECONDS = 2.0
MAX_FRAME_GAP = 3.0
STALE_SECONDS = 8.0
VEHICLE_LABELS = {2: "CAR", 3: "MOTO", 5: "BUS", 7: "TRUCK"}
MOTORCYCLE = 3
MOTORCYCLE_THRESHOLD = 0.23
VEHICLE_THRESHOLD = 0.35


@dataclass(frozen=True)
class Detection:
    box: tuple
    label: int
    confidence: float

    def translate_crop(self, left, top, width, height):
        x1, y1, x2, y2 = self.box
        return Detection((left + x1 * width, top + y1 * height,
                          left + x2 * width, top + y2 * height),
                         self.label, self.confidence)


class VehicleDetector:
    def __init__(self, model):
        import cv2
        import numpy as np

        self.cv, self.np = cv2, np
        try:
            self.net = cv2.dnn.readNetFromONNX(str(model))
        except cv2.error as error:
            raise ValueError(f"OpenCV 無法讀取攝影機模型 {model}。") from error
        grids, scales = [], []
        for stride in (8, 16, 32):
            x, y = np.meshgrid(np.arange(640 // stride), np.arange(640 // stride))
            grids.append(np.column_stack((x.ravel(), y.ravel())))
            scales.append(np.full(x.size, stride))
        self.grid = np.concatenate(grids).astype(np.float32)
        self.scale = np.concatenate(scales).astype(np.float32)[:, None]

    def detect(self, frame):
        cv, np = self.cv, self.np
        height, width = frame.shape[:2]
        ratio = 640 / max(width, height)
        size = (round(width * ratio), round(height * ratio))
        resized = cv.resize(frame, size)
        padded = np.full((640, 640, 3), 114, np.float32)
        padded[:size[1], :size[0]] = resized
        self.net.setInput(np.ascontiguousarray(padded.transpose(2, 0, 1)[None]))
        output = self.net.forward()[0]
        classification = output[:, 5:]
        labels = classification.argmax(axis=1)
        scores = output[:, 4] * classification.max(axis=1)
        thresholds = np.where(labels == MOTORCYCLE, MOTORCYCLE_THRESHOLD, VEHICLE_THRESHOLD)
        valid = np.isin(labels, tuple(VEHICLE_LABELS)) & (scores >= thresholds)
        if not valid.any():
            return []
        xy = (output[valid, :2] + self.grid[valid]) * self.scale[valid]
        wh = np.exp(np.clip(output[valid, 2:4], -10, 10)) * self.scale[valid]
        boxes = np.column_stack((xy - wh / 2, wh)) / ratio
        vehicle_scores, vehicle_labels = scores[valid], labels[valid]
        kept = cv.dnn.NMSBoxes(boxes.tolist(), vehicle_scores.tolist(), MOTORCYCLE_THRESHOLD, 0.5)
        detections = []
        for index in np.asarray(kept, dtype=int).ravel():
            x, y, w, h = boxes[index]
            left, top = max(0, x / width), max(0, y / height)
            right, bottom = min(1, (x + w) / width), min(1, (y + h) / height)
            if left < right and top < bottom:
                detections.append(Detection((left, top, right, bottom), int(vehicle_labels[index]),
                                            float(vehicle_scores[index])))
        return detections

    def observe(self, frame, contour):
        cv, np = self.cv, self.np
        height, width = frame.shape[:2]

        def inside(detection):
            return cv.pointPolygonTest(contour, foot(detection.box), False) >= 0

        detections = self.detect(frame)
        # Include space around the queue polygon so an approaching rider fits in the crop.
        lower = np.maximum(contour.min(axis=0) - (0.07, 0.09), 0)
        upper = np.minimum(contour.max(axis=0) + (0.07, 0.07), 1)
        left, top = np.floor(lower * (width, height)).astype(int)
        right, bottom = np.ceil(upper * (width, height)).astype(int)
        if (right - left) * (bottom - top) < 0.7 * width * height:
            for found in self.detect(frame[top:bottom, left:right]):
                detection = found.translate_crop(left / width, top / height,
                                                 (right - left) / width, (bottom - top) / height)
                if inside(detection):
                    detections.append(detection)
        boxes = [[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in
                 (detection.box for detection in detections)]
        keep = cv.dnn.NMSBoxes(boxes, [d.confidence for d in detections], MOTORCYCLE_THRESHOLD, 0.45)
        return [(detections[index], inside(detections[index]))
                for index in np.asarray(keep, dtype=int).ravel()]


@dataclass
class Track:
    box: tuple
    anchor: tuple
    stopped_since: float


def foot(box):
    return ((box[0] + box[2]) / 2, box[3])


class QueueTracker:
    def __init__(self):
        self.tracks = []
        self.first = None
        self.last = None

    def update(self, boxes, time):
        if self.last is None or time - self.last > MAX_FRAME_GAP:
            self.tracks = []
            self.first = time
        self.last = time
        points = [foot(box) for box in boxes]
        matches = []
        for old_id, track in enumerate(self.tracks):
            prev = foot(track.box)
            for new_id, point in enumerate(points):
                distance = ((point[0] - prev[0]) ** 2 + (point[1] - prev[1]) ** 2) ** 0.5
                if distance < max(0.025, (track.box[2] - track.box[0]) * 0.8):
                    matches.append((distance, old_id, new_id))
        used, assigned = set(), {}
        for _, old_id, new_id in sorted(matches):
            if old_id not in used and new_id not in assigned:
                used.add(old_id)
                assigned[new_id] = self.tracks[old_id]
        next_tracks, stopped = [], []
        for index, (box, point) in enumerate(zip(boxes, points)):
            prior = assigned.get(index)
            radius = max(0.005, (box[2] - box[0]) * 0.10)
            if prior and max(abs(a - b) for a, b in zip(point, prior.anchor)) <= radius:
                track = Track(box, prior.anchor, prior.stopped_since)
            else:
                track = Track(box, point, time)
            next_tracks.append(track)
            if time - track.stopped_since >= STOP_SECONDS:
                stopped.append(box)
        self.tracks = next_tracks
        return stopped, time - self.first >= STOP_SECONDS


class Camera:
    def __init__(self, model, video=None, gongyi=False):
        self.detector = VehicleDetector(model)
        self.detector.cv.setNumThreads(2)
        self.video = Path(video).resolve() if video else None
        self.gongyi = gongyi
        self.lock = Lock()
        self.stop = Event()
        self.polygon = None if video else GONGYI_POLYGON if gongyi else C04_POLYGON
        self.revision = 0
        self.latest = None
        self.frame_id = 0
        self.preview = None
        self.report = {"status": "connecting", "sequence": 0, "queue": None, "observed_at": None}
        self.reader = Thread(target=self._read_gongyi if gongyi else self._read, daemon=True)
        self.worker = Thread(target=self._analyze, daemon=True)
        self.reader.start()
        self.worker.start()

    def _set_status(self, status):
        with self.lock:
            self.report = {**self.report, "status": status, "queue": None}

    def _publish_frame(self, frame):
        with self.lock:
            self.frame_id += 1
            self.latest = (self.frame_id, frame, monotonic(), datetime.now(timezone.utc).isoformat())

    def _disconnect(self):
        with self.lock:
            self.latest = None
            self.revision += 1
            self.report = {**self.report, "status": "offline", "queue": None}

    def _read_gongyi(self):
        cv, np = self.detector.cv, self.detector.np
        while not self.stop.is_set():
            pending = bytearray()
            previous_hash = None
            try:
                with urlopen(GONGYI_STREAM, timeout=6) as response:
                    if response.headers.get_content_type() != "multipart/x-mixed-replace":
                        raise OSError("Expected an MJPEG stream")
                    while not self.stop.is_set():
                        chunk = response.read1(32768)
                        if not chunk:
                            break
                        pending.extend(chunk)
                        while (start := pending.find(b"\xff\xd8")) >= 0:
                            end = pending.find(b"\xff\xd9", start + 2)
                            if end < 0:
                                del pending[:start]
                                break
                            jpeg = bytes(pending[start:end + 2])
                            del pending[:end + 2]
                            digest = blake2b(jpeg, digest_size=8).digest()
                            if digest != previous_hash:
                                frame = cv.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv.IMREAD_COLOR)
                                if frame is not None:
                                    self._publish_frame(frame)
                                    previous_hash = digest
                        if len(pending) > MAX_JPEG_BYTES:
                            break
            except (OSError, HTTPException, cv.error):
                pass
            self._disconnect()
            self.stop.wait(3)

    def _read(self):
        cv = self.detector.cv
        previous_hash = None
        while not self.stop.is_set():
            source = str(self.video) if self.video else C04_STREAM
            index = 0
            cap = cv.VideoCapture(source, cv.CAP_FFMPEG, [
                cv.CAP_PROP_OPEN_TIMEOUT_MSEC, 6000, cv.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
            if cap.isOpened():
                start = monotonic()
                fps = cap.get(cv.CAP_PROP_FPS)
                fps = fps if 1 <= fps <= 120 else 10
                while not self.stop.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if self.video and self.stop.wait(max(0, start + index / fps - monotonic())):
                        break
                    index += 1
                    digest = blake2b(frame, digest_size=8).digest()
                    if self.video or digest != previous_hash:
                        previous_hash = digest
                        self._publish_frame(frame)
            cap.release()
            if self.stop.is_set():
                return
            if self.video:
                self._set_status("ended" if index else "offline")
                return
            self._disconnect()
            previous_hash = None
            self.stop.wait(3)

    def _analyze(self):
        cv, np = self.detector.cv, self.detector.np
        tracker = QueueTracker()
        processed, prior_revision = 0, -1
        while not self.stop.wait(0.2):
            with self.lock:
                latest, polygon, revision = self.latest, self.polygon, self.revision
            if latest is None or (latest[0], revision) == (processed, prior_revision):
                continue
            sequence, frame, received, instant = latest
            if monotonic() - received > STALE_SECONDS:
                continue
            if revision != prior_revision:
                tracker = QueueTracker()
            processed, prior_revision = sequence, revision
            try:
                preview = frame.copy()
                queue, ready = None, False
                vehicles_detected = None
                motorcycles_detected, motorcycles_stopped = None, None
                if polygon is not None:
                    contour = np.array(polygon, dtype=np.float32)
                    detections = self.detector.observe(frame, contour)
                    boxes = [detection.box for detection, in_region in detections if in_region]
                    stopped, ready = tracker.update(boxes, received)
                    vehicles_detected = len(boxes)
                    queue = len(stopped) if ready and boxes else None
                    height, width = preview.shape[:2]
                    cv.polylines(preview, [(contour * (width, height)).astype(np.int32)],
                                 True, (110, 230, 255), 2)
                    stopped_boxes = set(stopped)
                    motorcycle_boxes = {detection.box for detection, in_region in detections
                                        if in_region and detection.label == MOTORCYCLE}
                    motorcycles_detected = len(motorcycle_boxes)
                    motorcycles_stopped = len(motorcycle_boxes & stopped_boxes) if ready else None
                    for detection, in_region in detections:
                        box = detection.box
                        x1, y1, x2, y2 = (np.array(box) * (width, height, width, height)).astype(int)
                        if not in_region:
                            color = (175, 175, 175)
                        else:
                            color = (76, 215, 255) if box in stopped_boxes else (130, 205, 94)
                        cv.rectangle(preview, (x1, y1), (x2, y2), color, 2 if in_region else 1)
                        cv.putText(preview, VEHICLE_LABELS[detection.label], (x1, max(11, y1 - 3)),
                                   cv.FONT_HERSHEY_SIMPLEX, 0.37, color, 1, cv.LINE_AA)
                ok, jpeg = cv.imencode(".jpg", preview, [cv.IMWRITE_JPEG_QUALITY, 82])
                if not ok:
                    continue
            except (ValueError, cv.error):
                self._set_status("error")
                continue
            with self.lock:
                if revision != self.revision:
                    continue
                self.preview = jpeg.tobytes()
                if self.report["status"] == "ended":
                    continue
                if ready:
                    status = "ready" if queue is not None else "no_detections"
                else:
                    status = "warming" if polygon else "calibration"
                self.report = {"status": status, "sequence": sequence, "queue": queue,
                               "observed_at": instant, "received": received,
                               "vehicles_detected": vehicles_detected,
                               "motorcycles_detected": motorcycles_detected,
                               "motorcycles_stopped": motorcycles_stopped}

    def snapshot(self):
        with self.lock:
            report = dict(self.report)
            report["preview"] = self.preview is not None
        received = report.pop("received", None)
        if received is not None and monotonic() - received > STALE_SECONDS and report["status"] in (
                "ready", "no_detections", "warming", "calibration"):
            report.update(status="stale", queue=None)
        if report["status"] != "ready":
            report.update(vehicles_detected=None, motorcycles_detected=None, motorcycles_stopped=None)
        return {**report, "kind": "replay" if self.video else "live",
                "camera_id": "TC00258" if self.gongyi else "TC00264",
                "feeds_agent": not self.gongyi}

    def set_region(self, region):
        with self.lock:
            self.polygon = region
            self.revision += 1
            self.report = {**self.report, "status": "warming", "queue": None}

    def close(self):
        self.stop.set()
        self.reader.join(timeout=7)
        self.worker.join(timeout=3)
