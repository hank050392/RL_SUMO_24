"""Launch the dashboard and a temporary Cloudflare URL on Ubuntu x86-64."""
import errno
import json
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import threading
from queue import Empty, Queue
from urllib.request import urlopen

import qrcode
from download_models import MODELS, checksum
from scene_network import executable
from share import MODEL, choose_password, create_app
import uvicorn


def tunnel_binary():
    installed = shutil.which("cloudflared")
    if installed:
        return installed
    target = Path(sys.executable).with_name("cloudflared")
    if target.is_file():
        return target
    print("正在下載 Cloudflare 官方 Linux x86-64 版 cloudflared…")
    with urlopen("https://api.github.com/repos/cloudflare/cloudflared/releases/latest", timeout=30) as response:
        release = json.load(response)
    asset = next(item for item in release["assets"] if item["name"] == "cloudflared-linux-amd64")
    digest = asset.get("digest")
    if not digest or not digest.startswith("sha256:"):
        raise RuntimeError("無法核對 cloudflared，請先安裝官方版本。")
    with TemporaryDirectory(dir=target.parent) as folder:
        candidate = Path(folder) / "cloudflared"
        with urlopen(asset["browser_download_url"], timeout=90) as source, candidate.open("wb") as output:
            shutil.copyfileobj(source, output)
        if checksum(candidate) != digest.split(":")[1]:
            raise RuntimeError("cloudflared 完整性檢查失敗。")
        candidate.chmod(0o755)
        candidate.replace(target)
    return target


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=12)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


RETRY_DELAYS = (60, 120, 240)


def read_logs(stream, lines):
    with stream:
        for line in stream:
            lines.put(line)
    lines.put(None)


def run_tunnel(server, binary, local_url):
    tunnel = subprocess.Popen([binary, "tunnel", "--url", local_url],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace")
    lines = Queue()
    threading.Thread(target=read_logs, args=(tunnel.stdout, lines), daemon=True).start()
    url = None
    connected = False
    displayed = False
    try:
        while server.poll() is None:
            try:
                line = lines.get(timeout=1)
            except Empty:
                continue
            if line is None:
                return False
            if not displayed and re.search(r"\b429\b|too many requests", line, re.I):
                return True
            match = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com\b", line)
            if not url and match:
                url = match.group()
                print("已取得網址，等待 Cloudflare 建立連線…", flush=True)
            if "registered tunnel connection" in line.lower():
                connected = True
            if connected and url and not displayed:
                displayed = True
                qr = qrcode.QRCode(border=4)
                qr.add_data(url)
                qr.print_ascii(invert=True)
                print(f"分享網址 {url}\n請保持此視窗開啟，手機掃描本次 QR Code，登入帳號 team。按 Ctrl+C 會停止分享。", flush=True)
            elif "ERR" in line or "failed" in line.lower():
                print(line.rstrip(), flush=True)
    finally:
        stop(tunnel)
    return False


def share_online(server, binary, local_url):
    for delay in (*RETRY_DELAYS, None):
        print("正在申請 Cloudflare 分享網址…", flush=True)
        if not run_tunnel(server, binary, local_url):
            return
        if delay is None:
            print("Cloudflare 仍回傳 429，已停止自動重試。", flush=True)
            return
        print(f"Cloudflare 暫時限制建立網址（429），{delay} 秒後重試。本機網頁仍可使用。", flush=True)
        try:
            server.wait(timeout=delay)
            return
        except subprocess.TimeoutExpired:
            continue


def main():
    for name in ("netconvert", "sumo"):
        executable(name)
    if not MODEL.is_file() or checksum(MODEL) != MODELS[MODEL.name][1]:
        sys.exit("請執行 python download_models.py 重新下載影片模型。")
    password = choose_password()
    # Keep the port reserved until Uvicorn takes ownership of this exact socket.
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind(("127.0.0.1", 8766))
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            listener.bind(("127.0.0.1", 0))
            print(f"8766 使用中，本次改用 {listener.getsockname()[1]}。", flush=True)
        address = listener.getsockname()
        local_url = f"http://{address[0]}:{address[1]}"
        fd = listener.fileno()
        server = subprocess.Popen([sys.executable, __file__, "--serve", str(fd)],
                                  pass_fds=(fd,), stdin=subprocess.PIPE)
    try:
        with server.stdin:
            server.stdin.write((password + "\n").encode("utf-8"))
        del password
        for _ in range(100):
            if server.poll() is not None:
                sys.exit("交管服務啟動失敗。")
            try:
                with socket.create_connection(address, timeout=.2):
                    break
            except OSError:
                time.sleep(.1)
        else:
            sys.exit("交管服務啟動逾時。")
        print(f"本機網頁已啟動 {local_url} ｜帳號 team。按 Ctrl+C 停止。", flush=True)
        try:
            share_online(server, tunnel_binary(), local_url)
        except (OSError, RuntimeError, ValueError, StopIteration) as exc:
            print(f"無法啟動 Cloudflare：{exc}", flush=True)
        if server.poll() is None:
            print(f"目前僅限本機使用 {local_url}。按 Ctrl+C 停止。", flush=True)
            server.wait()
    finally:
        stop(server)


if __name__ == "__main__":
    try:
        if len(sys.argv) == 3 and sys.argv[1] == "--serve":
            password = sys.stdin.buffer.readline().decode("utf-8").rstrip("\n")
            if not password.strip():
                sys.exit("未收到登入密碼。")
            with socket.socket(fileno=int(sys.argv[2])) as listener:
                config = uvicorn.Config(create_app(password), access_log=False)
                uvicorn.Server(config).run(sockets=[listener])
        else:
            main()
    except KeyboardInterrupt:
        print("已停止分享。")
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"啟動失敗：{exc}")
