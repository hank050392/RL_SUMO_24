"""Local, simulation-only traffic command console."""
import argparse
from datetime import datetime, timedelta, timezone
import csv
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import traceback
import uuid
import webbrowser

from camera import Camera, STALE_SECONDS
from clearance_planner import find_clearance_plan
from dqn import DQN
from observed_signals import infer_schedule, replay_reference
from ppo import PPO
from traffic_agent import DEFAULT_GOAL, GOALS, TrafficAgent
from simulation import DECISION, DEFAULT_PEDESTRIAN_PRIORITY_S, Junction, PERIODS
from traffic_csv import TRACK_HEADER, load_traffic_csv
from video_import import ARMS, VideoImport, infer_missing_arm
from scene_network import CSV_ARMS, csv_scene, simulate_scene, suggest_arms, suggest_lane_counts
from scene_json import read_scene_json

ROOT = Path(__file__).resolve().parent
PHASE_LABELS = ("崇德路南北向", "崇德十九路東西向", "行人專用")
VIDEO_PHASE_LABELS = ("南北向", "東西向", "行人專用")
MODEL = ROOT / "results" / "dqn.npz"
PPO_MODEL = ROOT / "results" / "ppo.npz"
MODES = ("signal", "manual")
ADVISORS = ("agent", "event", "dqn", "dqn_pedestrian", "ppo")


class StepOutOfDate(ValueError):
    """Refresh the current session before requesting another step."""


class Console:
    def __init__(self, camera=None):
        self.camera = camera
        self.camera_evidence = None
        self.env = None
        self.model = DQN().load(MODEL) if MODEL.exists() else None
        self.ppo = PPO().load(PPO_MODEL) if PPO_MODEL.exists() else None
        settings = ROOT / "results" / "pedestrian_priority.json"
        self.pedestrian_priority_s = (json.loads(settings.read_text(encoding="utf-8"))["threshold_s"]
                                      if settings.exists() else None)
        self.session = None
        self.log = []
        self.advisor = "event"
        self.goal = DEFAULT_GOAL
        self.feedback = None
        self.last_motion = None
        self.agent = TrafficAgent(self.model, self.ppo)
        self.video_import = VideoImport(ROOT / "models" / "visdrone.onnx")
        self.video_traffic = None
        self.csv_traffic = None
        self.initial_green = 0
        self.video_replay = None
        self.plan_key = None
        self.clearance_plan = None
        self.agent_only = True

    def phase_labels(self):
        return VIDEO_PHASE_LABELS if self.env.profile == "video" else PHASE_LABELS

    def start(self, options):
        scenario = options.get("scenario", "release")
        seed = options.get("seed", 981)
        mode = options.get("mode", "signal")
        if scenario not in (*PERIODS, "video") or mode not in MODES or type(seed) is not int or not 1 <= seed <= 999999:
            raise ValueError("情境、模式或種子無效。")
        custom = None
        if scenario == "video":
            source = options.get("import_source", self.video_traffic.source if self.video_traffic else "video")
            if source == "video":
                custom = self.video_import.result()
            elif source in ("csv", "csv_tracks", "csv_counts") and self.csv_traffic is not None:
                custom = self.csv_traffic
            else:
                raise ValueError("請先匯入 MP4 或 CSV。")
        missing_arm = ""
        if custom is not None and custom.source == "video":
            layout = options.get("video_layout", "cross")
            if layout == "auto":
                missing_arm = infer_missing_arm(custom.rows)
            elif layout in tuple(ARMS):
                missing_arm = layout
            elif layout != "cross":
                raise ValueError("路口形狀設定無效。")
        if missing_arm and any(missing_arm in (arm, exit_arm) for _, _, arm, exit_arm in custom.rows):
            raise ValueError("所選缺口方向仍有辨識到的車流。請改選正確的缺口或十字路口。")
        self.advisor, self.goal = self.read_advisor(options), self.read_goal(options, custom is not None)
        if self.env is not None:
            self.env.close()
            self.env = None
        duration, rows = (custom.duration, custom.rows) if custom is not None else (900, None)
        if custom is not None and (self.plan_key is None or self.plan_key[0] is not custom
                                   or self.plan_key[1:] != (seed, missing_arm)):
            schedule = infer_schedule(custom)
            self.video_replay = replay_reference(custom, seed, schedule, missing_arm=missing_arm) if schedule else None
            self.initial_green = self.video_replay["initial_green"] if self.video_replay else 0
            self.clearance_plan = find_clearance_plan(
                custom, seed, lambda env: self.agent.plan(env, "balanced")["target"],
                initial_green=self.initial_green, missing_arm=missing_arm)
            self.plan_key = (custom, seed, missing_arm)
        self.env = Junction(scenario, seed, duration=duration, rows=rows,
                            pedestrian_priority_s=self.priority_for(mode),
                            decision=1 if custom is not None else DECISION,
                            initial_green=self.initial_green if custom is not None else 0,
                            missing_arm=missing_arm)
        self.session = uuid.uuid4().hex
        self.video_traffic = custom
        self.agent_only = True
        self.log = []
        self.feedback = None
        self.last_motion = None
        return self.state(mode)

    def advice(self, mode):
        env = self.env
        legal = env.allowed()
        plan = None
        if mode == "signal" and self.advisor == "agent":
            goal = "balanced" if self.goal == "clearance" else self.goal
            plan = self.agent.plan(env, goal, self.camera_evidence)
            if self.goal == "clearance":
                plan.update(goal="clearance", goal_label="最快清空車流")
                if (self.clearance_plan and self.agent_only
                        and env.initial_green == self.clearance_plan.initial_green):
                    chosen = self.clearance_plan.target(env)
                    reason = (f"預先比較 {self.clearance_plan.candidates} 組號誌時序，"
                              f"所選時序的最後一輛車預計於第 {self.clearance_plan.exit_s} 秒離開。")
                    plan.update(target=chosen, reason=reason, clearance=True,
                                tradeoff="使用匯入檔的完整到車紀錄預先規劃。")
                elif self.agent_only:
                    plan["reason"] = ("請重新開始以套用預先規劃的起始燈號。" if self.clearance_plan
                                      else "這批資料沒有預先規劃結果，目前依當前車流提供建議。")
                else:
                    plan["reason"] = "本輪曾變更操作，改依當前車流提供建議。重新開始可套用預先規劃。"
            scores = [candidate["score"] for candidate in plan["candidates"]]
            source = "交管 Agent"
        elif mode == "signal" and self.advisor == "ppo":
            scores = 100 * self.ppo.policy(env.observation(), legal)
            source = "PPO"
        elif mode == "signal" and self.advisor in ("dqn", "dqn_pedestrian"):
            scores = self.model.q(env.observation()).tolist()
            source = "DQN 行人優先" if self.advisor == "dqn_pedestrian" else "DQN"
        else:
            scores = env.rule_scores(pedestrian_priority=mode == "manual", event_priority=True)
            source = "活動規則"
        selected = plan["target"] if plan else max(legal, key=lambda action: scores[action])
        if env.stage != "green":
            title = "等待時相切換完成"
            note = "模擬正在執行黃燈、全紅或行人清空程序。"
        elif legal == (env.green,):
            title = "維持目前放行"
            note = f"目前已放行 {env.elapsed} 秒，這個時相仍在最短放行時間內。"
        elif legal == (2,) and env.green != 2:
            title = "下一時相優先放行人"
            note = f"行人最久已等待 {max(env.ped_oldest)} 秒，達到 {env.pedestrian_priority_s} 秒的優先觸發門檻。"
        else:
            title = f"{'維持' if selected == env.green else '優先放行'}{self.phase_labels()[selected]}"
            note = (f"南北向排隊 {env.queues[0] + env.queues[2]} 輛、"
                    f"東西向排隊 {env.queues[1] + env.queues[3]} 輛，"
                    f"行人等候 {sum(env.ped_queues)} 人。")
            if source == "活動規則" and selected == 1 and env.queues[3] > 9:
                note += f" 球場側已排 {env.queues[3]} 輛，增加東西向優先分數。"
            if source.startswith("DQN"):
                note += " 從允許時相中選取 Q 值最高的動作。"
            elif source == "PPO":
                note += " 從允許時相中選取策略機率最高的動作。"
        return {"target": selected, "title": title, "note": plan["reason"] if plan else note,
                "source": source, "plan": plan,
                "score_unit": "%" if source == "PPO" else "",
                "scores": [round(float(value), 3) if value is not None else None for value in scores]}

    def state(self, mode, motion=None):
        report = self.camera.snapshot() if self.camera and self.env.profile != "video" else None
        self.camera_evidence = (
            {key: report[key] for key in ("kind", "sequence", "queue", "observed_at")}
            if report and report["status"] == "ready" and report.get("feeds_agent", True)
            and mode == "signal" else None
        )
        playback = {"motion": motion[:-1]} if motion else {}
        clearance_result = None
        if self.video_traffic is not None:
            clearance_result = {
                "simulation_exits": sorted(self.env.junction_exits.values()),
                "last_arrival": self.video_traffic.rows[-1][0],
                "agent_only": self.agent_only,
                "offline_plan": bool(self.clearance_plan and self.agent_only and self.goal == "clearance"
                                     and self.env.initial_green == self.clearance_plan.initial_green),
                "source": self.video_traffic.source,
                "vehicles": len(self.video_traffic.rows),
                "video_replay": self.video_replay,
                "simulation_stop_s": self.env.results()["vehicle_stop_s"] if self.env.done else None,
            }
        return {**self.env.snapshot(motion[-1] if motion else None), **playback, "clearance_result": clearance_result,
                "session": self.session, "mode": mode,
                "scenario": self.env.profile, "seed": self.env.seed, "advisor": self.advisor,
                "advice": self.advice(mode) if not self.env.done else None,
                "goal": self.goal, "feedback": self.feedback, "log": self.log[-14:]}

    def read_advisor(self, options):
        advisor = options.get("advisor", self.advisor)
        if (advisor not in ADVISORS or (advisor in ("dqn", "dqn_pedestrian") and self.model is None)
                or (advisor == "ppo" and self.ppo is None)
                or (advisor == "dqn_pedestrian" and self.pedestrian_priority_s is None)):
            raise ValueError("無法使用該建議策略。")
        return advisor

    def read_goal(self, options, imported=None):
        goal = options.get("goal", self.goal)
        if imported is None:
            imported = self.env is not None and self.env.profile == "video"
        if goal == "clearance" and imported:
            return goal
        if not isinstance(goal, str) or goal not in GOALS:
            raise ValueError("未知的交管任務。")
        return goal

    def priority_for(self, mode):
        if mode == "signal" and self.advisor == "dqn_pedestrian":
            return self.pedestrian_priority_s
        return DEFAULT_PEDESTRIAN_PRIORITY_S

    def verify(self, options):
        mode = self.verify_session(options)
        if options.get("time") != self.env.t:
            raise StepOutOfDate("畫面進度已過期，請重新同步。")
        return mode

    def verify_session(self, options):
        if self.env is None or options.get("session") != self.session:
            raise ValueError("畫面已過期，請重新開啟模擬。")
        mode = options.get("mode")
        if mode not in MODES:
            raise ValueError("未知的操作模式。")
        return mode

    def resume(self, options):
        mode = self.verify_session(options)
        if self.last_motion and options.get("time") == self.last_motion[0]:
            return self.state(mode, self.last_motion[1])
        return self.state(mode)

    def mode(self, options):
        mode = self.verify(options)
        advisor, goal = self.read_advisor(options), self.read_goal(options)
        if self.env.t > 0 and (advisor != self.advisor or goal != self.goal):
            self.agent_only = False
        self.advisor, self.goal = advisor, goal
        self.env.pedestrian_priority_s = self.priority_for(mode)
        return self.state(mode)

    def camera_region(self, options):
        mode = self.verify(options)
        region = options.get("bounds")
        if not self.camera or not isinstance(region, list) or len(region) != 4 or any(
                type(value) not in (int, float) or not 0 <= value <= 1 for value in region):
            raise ValueError("觀測區無效。")
        x1, y1, x2, y2 = region
        left, right = sorted((x1, x2))
        top, bottom = sorted((y1, y2))
        if right - left < 0.03 or bottom - top < 0.03:
            raise ValueError("請框選較大的來車區。")
        self.camera.set_region(((left, top), (right, top), (right, bottom), (left, bottom)))
        return self.state(mode)

    def step(self, options):
        mode = self.verify(options)
        env = self.env
        if env.done:
            return self.state(mode)
        env.pedestrian_priority_s = self.priority_for(mode)
        if options.get("advisor", self.advisor) != self.advisor or (
                mode == "signal" and self.advisor == "agent" and options.get("goal") != self.goal):
            raise ValueError("交管任務或策略已變更，請重新確認建議。")
        command = options.get("command")
        camera = self.camera_evidence
        if camera and mode == "signal" and self.advisor == "agent" and command == "adopt":
            age = (datetime.now(timezone.utc) - datetime.fromisoformat(camera["observed_at"])).total_seconds()
            if (options.get("camera_sequence") != camera["sequence"] or age > STALE_SECONDS
                    or self.camera.snapshot()["status"] != "ready"):
                raise StepOutOfDate("影像觀測已更新或過期，請重新確認建議。")
        advice = self.advice(mode)
        if command == "adopt":
            target = advice["target"]
            outcome = "採用建議"
        elif command == "hold":
            target = env.green if env.green in env.allowed() else env.rule(event_priority=True)
            outcome = "略過建議"
        elif command == "manual" and mode == "manual":
            target = options.get("target")
            if type(target) is not int or target not in env.allowed():
                raise ValueError("目前時相條件不允許該操作。")
            outcome = "手動選擇"
        else:
            raise ValueError("未知或不可用的操作。")
        if env.green not in env.allowed() and command == "hold":
            outcome = "略過／依時相限制切換"
        self.agent_only &= command == "adopt" and mode == "signal" and self.advisor == "agent"
        before = self.agent.observe(env)
        motion = [] if options.get("animate") is True else None
        env.step(target, capture=motion.append if motion is not None else None)
        self.last_motion = (before["time"], motion) if motion else None
        after = self.agent.observe(env)
        plan = advice["plan"]
        labels = self.phase_labels()
        self.feedback = {"before": before, "after": after, "target": labels[target],
                         "recommended_phase": plan["target"], "goal": plan["goal"],
                         "outcome": outcome, "goal_label": plan["goal_label"]} if plan else None
        self.log.append({"time": before["time"], "mode": mode,
                         "recommendation": labels[advice["target"]],
                         "executed": labels[target], "outcome": outcome, "advisor": advice["source"],
                         "stage": before["stage"], "west_queue": before["west_queue"],
                         "waiting_pedestrians": before["pedestrians"],
                         "goal": plan["goal_label"] if plan else "",
                         "evidence": plan["reason"] if plan else "",
                         "after_time": after["time"], "after_stage": after["stage"],
                         "after_west_queue": after["west_queue"],
                         "pedestrian_wait": before["pedestrian_wait"],
                         "after_pedestrian_wait": after["pedestrian_wait"],
                         "camera_queue": camera["queue"] if plan and camera else "",
                         "camera_at": camera["observed_at"] if plan and camera else "",
                         "camera_kind": camera["kind"] if plan and camera else ""})
        return self.state(mode, motion)

    def close(self):
        if self.env is not None:
            self.env.close()

class Handler(BaseHTTPRequestHandler):
    console = None

    def respond(self, code, body, mime="application/json", attachment=None):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if attachment:
            self.send_header("Content-Disposition", f'attachment; filename="{attachment}"')
        try:
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            self.log_error("Client disconnected before receiving the response")

    def json(self, payload, code=200):
        self.respond(code, json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"))

    def do_GET(self):
        if self.path == "/api/video":
            self.json(self.console.video_import.snapshot())
            return
        if self.path.startswith("/api/video/scene/"):
            parts = self.path.removeprefix("/api/video/scene/").split("/")
            result = self.console.video_import.scene_result(parts[0])
            if result and result[1] is not None and parts[1:] == ["background"]:
                self.respond(200, result[1], "image/jpeg")
            elif result and len(parts) == 1:
                scene = result[0]
                center = [.5, .5]
                preset = scene.get("json_layout")
                csv = "csv_demand" in scene
                arms = scene["arms"] if csv or preset else suggest_arms(scene, center)
                lanes = (preset["lanes"] if preset else [[1, 1] for _ in arms] if csv
                         else suggest_lane_counts(scene, center, arms))
                self.json({"aspect": scene["aspect"], "has_background": result[1] is not None,
                           "arms": arms, "lane_counts": lanes, "source": "json" if preset else None})
            else:
                self.json({"error": "找不到影片重建資料。"}, 404)
            return
        if self.path == "/api/video/tracks":
            import io
            events = self.console.video_import.completed_events()
            if not events:
                self.json({"error": "請先完成影片分析。"}, 404)
                return
            buffer = io.StringIO()
            writer = csv.writer(buffer)
            writer.writerow((*TRACK_HEADER, "counting_rule", "junction_entry_s"))
            entries = self.console.video_import.result().entries
            writer.writerows((*event, "center_gates_v1", entry)
                             for event, entry in zip(events, entries or [None] * len(events)))
            self.respond(200, buffer.getvalue().encode("utf-8-sig"), "text/csv", "vehicle_tracks.csv")
            return
        if self.path == "/api/video/turns":
            import io
            report = self.console.video_import.completed_report()
            if report is None:
                self.json({"error": "請先完成影片分析。"}, 404)
                return
            buffer = io.StringIO()
            writer = csv.writer(buffer)
            writer.writerow(("date", "start", "end", "arm", "exit", "pcu_per_hour", "observed_count"))
            duration = report["duration"]
            end = str(timedelta(seconds=duration))
            for arm, exit_arm, count in report["turns"]:
                writer.writerow(("", "00:00:00", end, arm, exit_arm, round(3600 * count / duration), count))
            self.respond(200, buffer.getvalue().encode("utf-8-sig"), "text/csv", "video_turns.csv")
            return
        camera = self.console.camera
        if self.path == "/api/camera":
            self.json(camera.snapshot() if camera else {"status": "disabled", "preview": False})
            return
        if self.path.partition("?")[0] == "/api/camera/frame":
            frame = camera.preview if camera else None
            if frame:
                self.respond(200, frame, "image/jpeg")
            else:
                self.json({"error": "影像尚未取得。"}, 404)
            return
        files = {"/": ("web/index.html", "text/html"), "/style.css": ("web/style.css", "text/css"),
                 "/ui.js": ("web/ui.js", "application/javascript"),
                 "/scene.js": ("web/scene.js", "application/javascript"),
                 "/api/results": ("results/summary.json", "application/json"),
                 "/api/agent-results": ("results/agent_summary.json", "application/json"),
                 "/api/traces": ("results/traces.json", "application/json")}
        if self.path == "/api/log":
            import io
            buffer = io.StringIO()
            keys = ["time", "mode", "recommendation", "executed", "outcome", "advisor", "stage",
                    "west_queue", "waiting_pedestrians", "goal", "evidence", "after_time", "after_stage",
                    "after_west_queue", "pedestrian_wait", "after_pedestrian_wait",
                    "camera_queue", "camera_at", "camera_kind"]
            writer = csv.DictWriter(buffer, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self.console.log)
            self.respond(200, buffer.getvalue().encode("utf-8-sig"), "text/csv", "c04_operator_log.csv")
            return
        if self.path not in files:
            self.json({"error": "找不到頁面。"}, 404)
            return
        filename, mime = files[self.path]
        path = ROOT / filename
        if not path.exists():
            self.json({"error": "這份實驗結果尚未產生。"}, 404)
            return
        self.respond(200, path.read_bytes(), mime + "; charset=utf-8")

    def do_POST(self):
        if self.path.startswith("/api/video/scene/") and self.path.endswith("/simulate"):
            scene_id = self.path.removeprefix("/api/video/scene/").removesuffix("/simulate")
            result = self.console.video_import.scene_result(scene_id)
            if result is None:
                self.json({"error": "找不到影片重建資料。"}, 404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 1 <= length <= 32768:
                    raise ValueError("路網設定格式錯誤。")
                config = json.loads(self.rfile.read(length))
                if not isinstance(config, dict):
                    raise ValueError("路網設定格式錯誤。")
                self.json(simulate_scene(result[0], config))
            except (ValueError, OSError) as error:
                self.json({"error": str(error)}, 400)
            return
        if self.path == "/api/traffic-json":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 1 <= length <= 2 * 1024 * 1024:
                    raise ValueError("請選擇 2 MB 以內的 JSON。")
                payload = self.rfile.read(length)
                if len(payload) != length:
                    raise ValueError("JSON 上傳不完整，請重新選取。")
                layout = read_scene_json(payload)
                scene_id = self.console.video_import.register_scene({
                    "aspect": 1, "arms": CSV_ARMS, "json_layout": layout,
                })
                self.json({"status": "ready", "scene_id": scene_id})
            except (ValueError, OSError) as error:
                self.json({"error": str(error)}, 400)
            return
        if self.path == "/api/traffic-csv":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 1 <= length <= 2 * 1024 * 1024:
                    raise ValueError("請選擇 2 MB 以內的 CSV。")
                payload = self.rfile.read(length)
                if len(payload) != length:
                    raise ValueError("CSV 上傳不完整，請重新選取。")
                data = load_traffic_csv(payload)
                self.console.csv_traffic = data
                report = {"status": "ready", "duration": data.duration, "tracks": len(data.rows),
                          "source": data.source, "has_exits": bool(data.exit_times)}
                if self.headers.get("X-Video-View") == "scene":
                    report["scene_id"] = self.console.video_import.register_scene(csv_scene(data))
                self.json(report)
            except (ValueError, OSError) as error:
                self.json({"error": str(error)}, 400)
            return
        if self.path == "/api/video":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                scene_view = self.headers.get("X-Video-View") == "scene"
                if length <= 0:
                    raise ValueError("請選擇影片。")
                region, margin = None, .18
                if not scene_view:
                    region = json.loads(self.headers.get("X-Video-Region", "null"))
                    margin = float(self.headers.get("X-Entry-Margin", ".18"))
                    if (not isinstance(region, list) or len(region) != 4
                            or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in region)
                            or region[2] - region[0] < 0.08 or region[3] - region[1] < 0.08):
                        raise ValueError("請選擇影片並框出完整路口。")
                    left, top, right, bottom = region
                    dx, dy = margin * (right - left), margin * (bottom - top)
                    if not .02 <= margin <= .60 or min(left - dx, top - dy, 1 - right - dx, 1 - bottom - dy) <= 0:
                        raise ValueError("外側進場線必須完整落在影片內，請調整綠框或外框距離。")
                self.json(self.console.video_import.submit(self.rfile, length, region, margin, scene_view=scene_view), 202)
            except (ValueError, OSError) as error:
                self.json({"error": str(error)}, 400)
            return
        actions = {"/api/start": self.console.start, "/api/step": self.console.step,
                   "/api/resume": self.console.resume, "/api/mode": self.console.mode,
                   "/api/camera/region": self.console.camera_region}
        if self.path not in actions:
            self.json({"error": "未知的操作。"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != "application/json" or not 1 <= length <= 4096:
                raise ValueError("請求格式錯誤。")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("請求格式錯誤。")
            result = actions[self.path](payload)
        except StepOutOfDate as error:
            self.json({"error": str(error)}, 409)
        except (TypeError, ValueError) as error:
            self.json({"error": str(error)}, 400)
        except Exception as error:
            traceback.print_exc()
            operation = "模擬啟動" if self.path == "/api/start" else "模擬操作"
            self.json({"error": f"{operation}失敗：{error}"}, 500)
        else:
            self.json(result)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open the console in the default browser")
    camera_source = parser.add_mutually_exclusive_group()
    camera_source.add_argument("--camera", action="store_true", help="Enable TC00264 live view")
    camera_source.add_argument("--camera-gongyi", action="store_true", help="Test the TC00258 live view")
    camera_source.add_argument("--camera-video", type=Path, metavar="FILE", help="Replay a local video")
    args = parser.parse_args()
    camera = None
    if args.camera_video and not args.camera_video.is_file():
        parser.error("--camera-video 找不到影片。")
    if args.camera or args.camera_gongyi or args.camera_video:
        model = ROOT / "models" / "yolox.onnx"
        if not model.is_file():
            parser.error("找不到 models/yolox.onnx。請執行 python download_models.py，"
                         "或用 python app.py --open 開啟純模擬。")
        try:
            camera = Camera(model, video=args.camera_video, gongyi=args.camera_gongyi)
        except ImportError:
            parser.error("請先執行 python -m pip install -r requirements-camera.txt")
        except (OSError, ValueError) as error:
            parser.error(f"{error} 可執行 python download_models.py 重新驗證模型。")
    Handler.console = Console(camera)
    url = f"http://127.0.0.1:{args.port}"
    with HTTPServer(("127.0.0.1", args.port), Handler) as http:
        print(f"C04 console: {url}", flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            Handler.console.close()
            if camera:
                camera.close()

if __name__ == "__main__":
    main()
