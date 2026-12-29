"""One authenticated RPC. No shell interpolation and no automatic write retries."""
import gzip
import json
import os
from pathlib import Path
import shlex
import sys

import paramiko

ROOT = Path(__file__).resolve().parents[2]
# A running v3 gateway calls this script without arguments. Keep its
# protocol bound to v3 until the operator restarts the local service.
V4 = sys.argv[1:] == ["--v4"]
RL_4090 = V4 and os.environ.get("SGS_RL_4090") == "1"
LOGIN = ROOT / "服务器登录指令.txt"
HOSTS = ROOT / ".codex_tmp/autodl_known_hosts"
DEPLOYMENT = "apotheosis-v4-group1228" if V4 else "apotheosis-v3-memory6"
PYTHON = (f"cd /root/autodl-tmp/AISanguosha/{DEPLOYMENT} && "
          "PYTHONPATH=src:.python /root/miniconda3/bin/python -m ")
if RL_4090:
    LOGIN = ROOT.parent / "服务器登录指令.txt"
    HOSTS = ROOT / ".codex_tmp/rl4090_known_hosts"
    # Both releases share runs/ and its GPU lease. Resume old checkpoints
    # with the engine digest and vocabulary they were saved with.
    PRE_SKILL_RUNS = frozenset((
        "blank4_typed_4090", "blank4_compact_4090", "blank4_vs_blank4_4090",
        "check_4090_base", "check_4090_fast",
    ))
    PRE_SKILL_CONTROL = ("cd /root/autodl-tmp/AISanguosha2/v1_2_4090/engine && "
                         ". ../env.sh && /root/miniconda3/bin/python -m sgs.control | gzip -1")
    PYTHON = ("cd /root/autodl-tmp/AISanguosha2/v1_3_4090/engine && "
              ". ../env.sh && /root/miniconda3/bin/python -m ")
COMMAND = PYTHON + "sgs.control | gzip -1"
PUBLISHED = PYTHON + "sgs.published"
# The running 4090 deployment predates the 'latest' flag. Resolve the ID
# beside the weights so a PPO round can't elapse during a second SSH login.
# Keep the command fixed and delegate path validation to the publisher.
LATEST = PYTHON.removesuffix("-m ") + "-c " + shlex.quote("""
import json, sys
from sgs.published import handle
request = json.load(sys.stdin)
run = request["id"].split("@")[0]
for model in handle({"op": "models"})["models"]:
    if model["id"].split("@")[0] == run:
        sys.stdout.buffer.write(handle({"op": "policy", "id": model["id"], "latest": True}))
        break
""")
# The first v4 run pins the previous engine binary. Both releases share
# runs/ and the GPU lease. Never construct a shell path from a web request.
ORIGINAL_RUN = "wuzhugeliang_vs_wuluxun_v4_192_1227_r1"
ORIGINAL_CONTROL = ("cd /root/autodl-tmp/AISanguosha/apotheosis-v4 && "
                    "PYTHONPATH=src:.python /root/miniconda3/bin/python -m sgs.control | gzip -1")
MULTI_RUN = "wuzhugeliang_vs_wuluxun_v4_ppo_multi_782_r5"
MULTI_CONTROL = ("cd /root/autodl-tmp/AISanguosha/apotheosis-v4-multi1227 && "
                 "PYTHONPATH=src:.python /root/miniconda3/bin/python -m sgs.control | gzip -1")


def invoke(payload):
    login, password = LOGIN.read_text(encoding="utf-8-sig").strip().splitlines()
    _, _, port, address = shlex.split(login)
    user, host = address.split("@")
    with paramiko.SSHClient() as client:
        client.load_host_keys(str(HOSTS))
        client.connect(host, port=int(port), username=user, password=password.strip(),
                       allow_agent=False, look_for_keys=False, timeout=8, auth_timeout=10)
        op = payload.get("op")
        command = PUBLISHED if op in ("models", "policy") else COMMAND
        if RL_4090 and op == "policy" and payload.get("latest") is True:
            command = LATEST
        if RL_4090 and op == "resume" and payload.get("name") in PRE_SKILL_RUNS:
            command = PRE_SKILL_CONTROL
        if V4 and not RL_4090 and op == "resume" and payload.get("name") == ORIGINAL_RUN:
            command = ORIGINAL_CONTROL
        if V4 and not RL_4090 and op == "resume" and payload.get("name") == MULTI_RUN:
            command = MULTI_CONTROL
        stdin, stdout, stderr = client.exec_command(command, timeout=60 if op == "policy" else 12)
        with stdin, stdout, stderr:
            stdin.write(json.dumps(payload) + "\n")
            stdin.flush()
            stdin.channel.shutdown_write()
            limit = 96 * 1024 * 1024 if op == "policy" else 4_000_000
            if command in (PUBLISHED, LATEST):
                # Paramiko assembles a read of the requested size in memory.
                # Bound each request even for a multi-megabyte policy.
                body = bytearray()
                while len(body) <= limit and (chunk := stdout.read(64 * 1024)):
                    body.extend(chunk)
            else:
                with gzip.GzipFile(fileobj=stdout) as data:
                    body = data.read(limit + 1)
            if len(body) > limit or stdout.channel.recv_exit_status():
                raise ValueError("Invalid response")
            return body


if __name__ == "__main__":
    sys.stdout.buffer.write(invoke(json.load(sys.stdin)))
