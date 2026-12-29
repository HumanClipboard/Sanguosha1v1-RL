"""Open the local web UI. Only explicit actions in the UI can control training."""

import argparse
import json
import socket
import webbrowser
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from threading import Thread

import uvicorn
from sgs.studio_version import STUDIO_REVISION

HOST = "127.0.0.1"
PORTS = range(8000, 8010)
ROOT = Path(__file__).resolve().parent


def existing(port):
    # The readiness probe must stay on loopback, including on occupied ports.
    connection = HTTPConnection(HOST, port, timeout=1.5)
    try:
        connection.request("GET", "/api/studio")
        response = connection.getresponse()
        return response.status == 200 and json.loads(response.read(512)) == {
            "app": "AISanguosha2",
            "remote4090": True,
            "revision": STUDIO_REVISION,
        }
    except (OSError, ValueError, HTTPException):
        return False
    finally:
        connection.close()


def show(port, browser):
    url = f"http://{HOST}:{port}/#monitor"
    print(f"演武台  {url}", flush=True)
    if browser and not webbrowser.open(url):
        print("未能自动打开浏览器，请手动打开上方网址。")


class Studio(uvicorn.Server):
    def __init__(self, config, *, browser):
        super().__init__(config)
        self.browser = browser

    async def startup(self, sockets=None):
        await super().startup(sockets=sockets)
        if self.started:
            from sgs.table_policy import prewarm
            Thread(target=prewarm, name="local-policy", daemon=True).start()
            print(
                "保留此窗口即可使用网页。按 Ctrl+C 关闭本地网页服务，服务器训练会继续。"
            )
            show(self.config.port, self.browser)


def check_roster():
    from sgs.heroes import DUEL_ROSTER
    from sgs.no_muniu import _native as reduced

    catalog = json.loads((ROOT / "crates/engine/src/heroes.json").read_text(encoding="utf-8"))
    if catalog != DUEL_ROSTER or catalog != json.loads(reduced.HEROES_JSON):
        raise SystemExit("武将表与本机引擎不一致，请关闭旧网页服务，运行 engine\\sgs.ps1 build 后重新启动。")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--no-browser", action="store_true", help="Only serve the local UI"
    )
    args = parser.parse_args(argv)
    if not (ROOT / "frontend/dist/index.html").is_file():
        raise SystemExit("缺少网页文件，请先运行 engine\\sgs.ps1 build。")
    check_roster()
    for port in PORTS:
        with socket.socket() as sock:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            try:
                sock.bind((HOST, port))
            except OSError:
                if existing(port):
                    show(port, not args.no_browser)
                    return
                continue

            # Queue probes from a second double-click while the app imports.
            sock.listen()
            config = uvicorn.Config(
                "sgs.server:app", host=HOST, port=port, access_log=False
            )
            Studio(config, browser=not args.no_browser).run(sockets=[sock])
            return
    raise SystemExit("本机端口 8000 至 8009 均无法使用，请检查端口占用。")


if __name__ == "__main__":
    main()
