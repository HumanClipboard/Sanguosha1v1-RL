"""Local Studio gateway. The browser never receives SSH settings or shell input."""
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from .config import Settings
from .published import MAX_POLICY

router = APIRouter()


class JobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    op: Literal["status", "start", "pause", "resume"] = "status"
    name: str | None = Field(None, pattern=r"^[a-zA-Z0-9_-]{1,56}$")
    config: Settings | None = None
    before: int | None = Field(None, ge=1, le=10**9)


def dispatch(payload):
    op = payload.get("op")
    if os.environ.get("SGS_LOCAL_MODELS") == "1":
        if op in ("models", "policy"):
            from .published import handle
            return handle(payload)
        if op == "status":
            from .control import status
            return status(payload.get("name"), payload.get("before"), local=True)
        raise ValueError("本地模式下请在终端控制训练，网页仅查看记录与导出配置")
    if os.name == "posix" and os.environ.get("SGS_HOST_RUNNER") == "1":
        if op in ("models", "policy"):
            from .published import handle
        else:
            from .control import handle
        return handle(payload)
    default = Path(r"E:\Anaconda\python.exe")
    interpreter = os.environ.get("SGS_SSH_PYTHON") or (str(default) if default.exists() else sys.executable)
    runner = Path(__file__).with_name("relay.py")
    try:
        result = subprocess.run([interpreter, "-I", "-X", "utf8", str(runner), "--v4"],
            input=json.dumps(payload).encode(), capture_output=True, timeout=90 if op == "policy" else 25, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if len(result.stdout) > (MAX_POLICY if op == "policy" else 4_000_000):
            raise ValueError("服务端响应过大")
        return result.stdout if op == "policy" else json.loads(result.stdout)
    except (subprocess.SubprocessError, OSError, ValueError) as exc:
        if op in ("models", "policy"):
            raise HTTPException(502, "模型读取失败，请检查训练机连接并刷新模型。") from exc
        raise HTTPException(502, "训练机连接中断，请核对 SSH 和主机指纹。操作结果以刷新后为准。") from exc


def check_origin(request: Request):
    if request.headers.get("x-sgs-studio") != "1":
        raise HTTPException(403, "需要演武台请求头")
    if (origin := request.headers.get("origin")) and origin != str(request.base_url).rstrip("/"):
        raise HTTPException(403, "仅允许同源访问")


@router.get("/api/models")
def models(request: Request, background: BackgroundTasks, refresh: bool = False):
    check_origin(request)
    from .policy_cache import catalog
    from .table_policy import prewarm
    result = catalog(dispatch, refresh)
    if result["models"] and result["models"][0].get("local"):
        background.add_task(prewarm, result["models"][0]["id"])
    return result


@router.post("/api/jobs")
def jobs(job: JobRequest, request: Request):
    check_origin(request)
    if job.op in ("pause", "resume") and not job.name:
        raise HTTPException(422, "请选择实验")
    if job.op != "start" and job.config is not None:
        raise HTTPException(422, "只有新建训练可以提供参数")
    if job.op == "start" and job.config is None:
        raise HTTPException(422, "缺少训练配置")
    try:
        result = dispatch(job.model_dump(mode="json", exclude_none=True))
    except (OSError, ValueError) as exc:
        raise HTTPException(409, str(exc)) from exc
    if "error" in result:
        raise HTTPException(409, result["error"])
    return result
