"""Password-protected sharing server for the imported-junction dashboard."""
import asyncio
import base64
import getpass
import sys
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
import json
from pathlib import Path
import secrets
from tempfile import NamedTemporaryFile
from time import monotonic

import uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from scene_json import read_scene_json
from scene_network import CSV_ARMS, csv_scene, simulate_scene, suggest_arms, suggest_lane_counts
from traffic_csv import load_traffic_csv
from video_import import VideoImport

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "visdrone.onnx"
IDLE_SECONDS = 1800
LIMITS = {"/api/video": 95_000_000, "/api/traffic-json": 2097152, "/api/traffic-csv": 2097152}


@dataclass
class Workspace:
    video: VideoImport = field(default_factory=lambda: VideoImport(MODEL))
    last_seen: float = field(default_factory=monotonic)
    busy: bool = False
    job: str = ""
    result: Response | None = None


def error(message, status=400):
    return JSONResponse({"error": message}, status_code=status)


async def expire(sessions):
    while True:
        await asyncio.sleep(60)
        for key, state in list(sessions.items()):
            if not state.busy and monotonic() - state.last_seen > IDLE_SECONDS:
                del sessions[key]


@asynccontextmanager
async def lifespan(app):
    app.state.sessions = {}
    app.state.workers = asyncio.Semaphore(2)
    app.state.tasks = set()
    cleanup = asyncio.create_task(expire(app.state.sessions))
    try:
        yield
    finally:
        cleanup.cancel()
        with suppress(asyncio.CancelledError):
            await cleanup
        await asyncio.gather(*app.state.tasks)


class Access(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        if not secrets.compare_digest(request.headers.get("authorization", "").encode(),
                                      request.app.state.authorization):
            return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="Traffic Agent", charset="UTF-8"'})
        if request.method == "POST" and request.headers.get("x-video-view") != "scene":
            return error("請從交管頁面操作。", 403)
        response = await call_next(request)
        response.headers.update({"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff",
                                 "Referrer-Policy": "no-referrer", "X-Frame-Options": "DENY"})
        return response


async def homepage(request):
    sessions = request.app.state.sessions
    token = request.cookies.get("traffic")
    if token not in sessions:
        if len(sessions) >= 16:
            return error("目前使用人數已滿，請稍後再試。", 503)
        token = secrets.token_urlsafe(32)
        sessions[token] = Workspace()
    sessions[token].last_seen = monotonic()
    html = (ROOT / "web/index.html").read_text(encoding="utf-8")
    response = Response(html.replace("<body>", '<body data-sharing="true">'), media_type="text/html")
    response.set_cookie("traffic", token, httponly=True, samesite="strict",
                        secure=request.url.scheme == "https")
    return response


async def asset(request):
    name = request.path_params["name"]
    if name not in {"style.css", "scene.js", "ui.js"}:
        return Response(status_code=404)
    return FileResponse(ROOT / "web" / name)


def simulate(scene, config):
    try:
        return JSONResponse(simulate_scene(scene, config))
    except (ValueError, OSError) as exc:
        return error(str(exc))
    except Exception:
        return error("模擬失敗，請確認路口設定後重試。", 500)


async def run_job(app, state, work, *args):
    try:
        async with app.state.workers:
            state.result = await asyncio.to_thread(work, *args)
    finally:
        state.last_seen = monotonic()
        state.busy = False


def submit(app, state, work, *args):
    state.job = secrets.token_hex(16)
    state.result = None
    state.busy = True
    task = asyncio.create_task(run_job(app, state, work, *args))
    app.state.tasks.add(task)
    task.add_done_callback(app.state.tasks.discard)


async def upload_video(request, state, size):
    if not MODEL.is_file():
        return error("伺服器缺少影片模型，請先執行 download_models.py。", 503)
    temp_path = None
    try:
        with NamedTemporaryFile(suffix=".mp4", delete=False) as file:
            temp_path = Path(file.name)
            async for chunk in request.stream():
                size -= len(chunk)
                if size < 0:
                    return error("影片大小不符。")
                file.write(chunk)
        if size:
            return error("影片上傳不完整。")
        with state.video.lock:
            state.video.report = {"status": "analyzing", "progress": 0, "tracks": 0}
        # VideoImport.analyze takes ownership and deletes the file even on failure.
        submit(request.app, state, state.video.analyze, temp_path, None, .18, True)
        temp_path = None
        return JSONResponse(state.video.snapshot(), status_code=202)
    finally:
        if temp_path:
            temp_path.unlink(missing_ok=True)


async def api(request):
    state = request.app.state.sessions.get(request.cookies.get("traffic"))
    if not state:
        return error("連線已過期，請重新整理頁面並匯入。", 401)
    state.last_seen = monotonic()
    path = request.url.path
    if request.method == "GET":
        if path == "/api/video":
            return JSONResponse(state.video.snapshot())
        if state.job and path == "/api/jobs/" + state.job:
            return state.result or JSONResponse({"status": "running"}, status_code=202)
        match = state.video.scene_result(request.path_params.get("key"))
        if not match:
            return error("找不到場景，請重新匯入。", 404)
        scene, background = match
        if path.endswith("/background"):
            return Response(background, media_type="image/jpeg") if background else Response(status_code=404)
        layout = scene.get("json_layout")
        if layout or "csv_demand" in scene:
            arms = scene["arms"]
            lanes = layout["lanes"] if layout else [[1, 1] for _ in arms]
        else:
            arms = suggest_arms(scene, [.5, .5])
            lanes = suggest_lane_counts(scene, [.5, .5], arms)
        return JSONResponse({"aspect": scene["aspect"], "has_background": background is not None,
                             "arms": arms, "lane_counts": lanes, "source": "json" if layout else None})

    if state.busy:
        return error("本瀏覽器的上一個工作仍在處理，請稍後再試。", 409)
    length = request.headers.get("content-length", "")
    if not length.isdecimal() or len(length) > 10 or not 0 < int(length) <= LIMITS.get(path, 32768):
        return error("檔案過大或空白。MP4 上限 95 MB，CSV、JSON 上限 2 MiB。", 413)
    state.busy = True
    old_job = state.job
    try:
        async with asyncio.timeout(120):
            if path == "/api/video":
                return await upload_video(request, state, int(length))
            body = await request.body()
        if len(body) != int(length):
            return error("資料上傳不完整。")
        if path.endswith("/simulate"):
            match = state.video.scene_result(request.path_params["key"])
            if not match:
                return error("找不到場景，請重新匯入。", 404)
            config = json.loads(body)
            if not isinstance(config, dict):
                return error("路網設定格式錯誤。")
            submit(request.app, state, simulate, match[0], config)
            return JSONResponse({"job": state.job}, status_code=202)
        if path == "/api/traffic-json":
            scene = {"aspect": 1, "arms": CSV_ARMS, "json_layout": read_scene_json(body)}
        else:
            scene = csv_scene(load_traffic_csv(body))
        scene_id = state.video.register_scene(scene)
        state.job, state.result = "", None
        return JSONResponse({"status": "ready", "scene_id": scene_id})
    except TimeoutError:
        return error("上傳逾時，請重試。", 408)
    except (TypeError, ValueError, RecursionError) as exc:
        return error(str(exc))
    finally:
        if not state.job or state.job == old_job:
            state.busy = False


def create_app(password):
    routes = [
        Route("/", homepage), Route("/{name}", asset),
        Route("/api/video", api, methods=["GET", "POST"]),
        Route("/api/traffic-json", api, methods=["POST"]),
        Route("/api/traffic-csv", api, methods=["POST"]),
        Route("/api/video/scene/{key}", api),
        Route("/api/video/scene/{key}/background", api),
        Route("/api/video/scene/{key}/simulate", api, methods=["POST"]),
        Route("/api/jobs/{key}", api),
    ]
    app = Starlette(routes=routes, lifespan=lifespan, middleware=[Middleware(Access)])
    app.state.authorization = b"Basic " + base64.b64encode(("team:" + password).encode())
    return app


def choose_password():
    if sys.stdin.isatty():
        while True:
            value = getpass.getpass("設定 team 登入密碼（直接按 Enter 隨機產生）：")
            if not value:
                break
            if not value.strip():
                print("密碼不能只有空白。")
                continue
            if value == getpass.getpass("再輸入一次密碼："):
                print("帳號 team｜本次分享使用自訂密碼。", flush=True)
                return value
            print("兩次密碼不同，請重新設定。")
    value = secrets.token_urlsafe(10)
    print(f"交管 Agent 分享模式｜帳號 team ｜隨機密碼 {value}", flush=True)
    return value


if __name__ == "__main__":
    if sys.argv[1:] == ["--password-stdin"]:
        password = sys.stdin.buffer.readline().decode("utf-8").rstrip("\n")
        if not password.strip():
            sys.exit("未收到登入密碼。")
    else:
        password = choose_password()
    uvicorn.run(create_app(password), host="127.0.0.1", port=8766, access_log=False)
