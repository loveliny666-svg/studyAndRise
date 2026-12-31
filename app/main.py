import json
import os
import re
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values, set_key
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .evaluation import evaluate
from .loop import Run, run
from .models import Demo, Remote
from .retrieval import INDEX, read_data
from .telemetry import build_trace

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title="studyAndRise")
DEEPSEEK_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-flash"


def configured_model() -> Remote | None:
    # 只在读取配置或启动新实验时加载，运行中的多轮请求始终使用同一份配置。
    settings = {**dotenv_values(ROOT / ".env"), **os.environ}
    base = settings.get("MODEL_BASE_URL")
    name = settings.get("MODEL_NAME")
    key = settings.get("MODEL_API_KEY")
    if not base or not name:
        return None
    if base.rstrip("/") in (DEEPSEEK_URL, DEEPSEEK_URL + "/v1") and not key:
        return None
    return Remote(base, name, key)


@app.get("/api/config")
def config():
    remote = configured_model()
    return {"remote": remote.model if remote else None, "notes": len(INDEX.notes)}


@app.post("/api/config/deepseek")
async def save_deepseek(request: Request):
    # 只接受本机同源页面的显式配置请求，避免其他页面写入本地 .env。
    if (
        request.url.hostname not in {"localhost", "127.0.0.1", "::1"}
        or request.headers.get("origin") != f"{request.url.scheme}://{request.url.netloc}"
        or request.headers.get("x-configure") != "deepseek"
    ):
        raise HTTPException(403, "请从本机实验台打开配置。")
    # 手动解析，避免默认校验错误把用户输入放进响应。
    raw = (await request.body()).strip()
    if not re.fullmatch(rb"sk-[A-Za-z0-9_-]{8,256}", raw):
        raise HTTPException(400, "请检查密钥是否完整，应以 sk- 开头且不含空格。")
    if any(name in os.environ for name in ("MODEL_BASE_URL", "MODEL_NAME", "MODEL_API_KEY")):
        raise HTTPException(409, "服务已通过环境变量配置模型，请先移除这些变量并重启。")
    path = ROOT / ".env"
    try:
        current = dotenv_values(path)
        if (current.get("MODEL_BASE_URL") or "").rstrip("/") not in (
            "",
            DEEPSEEK_URL,
            DEEPSEEK_URL + "/v1",
        ):
            raise HTTPException(409, "现有 .env 使用其他模型服务，请先在文件中确认地址。")
        path.touch(mode=0o600, exist_ok=True)
        path.chmod(0o600)
        set_key(path, "MODEL_BASE_URL", DEEPSEEK_URL)
        set_key(path, "MODEL_NAME", DEEPSEEK_MODEL)
        set_key(path, "MODEL_API_KEY", raw.decode("ascii"))
    except OSError as exc:
        raise HTTPException(500, "无法保存 .env，请检查项目目录权限。") from exc
    return config()


@app.get("/api/evaluation/{k}")
def evaluation(k: Literal["1", "3", "5"], cases: Literal["cases", "holdout"] = "cases"):
    return evaluate(int(k), f"{cases}.json")


@app.get("/api/injections")
def injections():
    return read_data("injections.json")


class TraceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    config: Run
    steps: list[dict] = Field(min_length=1, max_length=64)


@app.post("/api/trace")
def trace(req: TraceRequest):
    # 导出只重组客户端已收到的轨迹事件，不发起模型请求也不触碰密钥。
    if req.config.mode == "demo":
        model_name = "demo"
    else:
        remote = configured_model()
        model_name = remote.model if remote else "remote"
    return build_trace(req.config, req.steps, model_name)


@app.post("/api/run")
async def stream(request: Run):
    model = Demo() if request.mode == "demo" else configured_model()
    if not model:
        raise HTTPException(400, "请在服务端配置模型并刷新页面。")

    # 每个事件表示一次决策、工具结果或结束状态。空行才是 SSE 帧边界，一次网络读取可能跨帧。
    async def events():
        async for event in run(request, model):
            yield "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if (ROOT / "web/dist").is_dir():
    app.mount("/", StaticFiles(directory=ROOT / "web/dist", html=True))
