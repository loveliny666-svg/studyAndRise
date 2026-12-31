import asyncio
import json

import httpx
import pytest

from app import main
from app.loop import Run, run
from app.models import Demo, Remote
from app.tools import Toolbox

QUESTION = "机器人反复调用同一个工具，怎么让它停下来？"


def collect(model, **settings):
    config = Run(query=QUESTION, **settings)

    async def run_all():
        return [step async for step in run(config, model)]

    return asyncio.run(run_all())


def test_loop_reads_real_search_result():
    trace = collect(Demo())
    assert [(event["kind"], event["turn"]) for event in trace] == [
        ("decision", 1),
        ("tool", 1),
        ("decision", 2),
        ("tool", 2),
        ("answer", 3),
    ]
    assert trace[1]["result"]["hits"][0]["id"] == "N01"
    assert trace[3]["result"]["text"] in trace[-1]["text"]
    assert trace[-1]["tokens"] is None
    assert collect(Demo(), strategy="bm25")[-1]["sources"] == ["N17"]


def test_turn_limit_without_final_answer():
    trace = collect(Demo(), limit=2)
    assert trace[-1]["reason"] == "limit"
    assert trace[-2]["name"] == "read_note"


def test_scope_is_per_run():
    tools = Toolbox("hybrid", 1)
    tools.call("search_notes", json.dumps({"query": QUESTION}))
    assert tools.call("read_note", '{"id":"N01"}')["title"]
    assert "error" in tools.call("read_note", '{"id":"N17"}')
    assert "error" in Toolbox("hybrid", 3).call("read_note", '{"id":"N01"}')


@pytest.mark.parametrize(
    "name,args",
    [
        ("unknown", "{}"),
        ("search_notes", "{broken"),
        ("search_notes", '{"query":" " }'),
        ("search_notes", '{"query":"RRF","k":100}'),
        ("read_note", '{"id":"../"}'),
    ],
)
def test_input_errors_return_to_model(name, args):
    assert "error" in Toolbox("bm25", 3).call(name, args)


def call(name, args, key):
    return {
        "type": "function",
        "id": key,
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def reply(message):
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"role": "assistant", **message}}],
            "usage": {"total_tokens": 12},
        },
    )


def test_chat_completions_multiple_tools_error_feedback_and_repair():
    # 只替换 HTTP 响应，让真实的参数校验和消息拼接参与测试。第二轮可以检查错误有没有正确回填。
    def handler(request):
        assert request.headers["authorization"] == "Bearer test-key"
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        assert {t["function"]["name"] for t in body["tools"]} == {"search_notes", "read_note"}
        messages = body["messages"]
        if len(messages) == 2:
            return reply(
                {
                    "tool_calls": [
                        call("search_notes", {"query": "BM25"}, "a"),
                        call("read_note", {}, "b"),
                    ]
                }
            )
        if len(messages) == 5:
            assert [m["tool_call_id"] for m in messages[-2:]] == ["a", "b"]
            assert "error" in json.loads(messages[-1]["content"])
            note = json.loads(messages[-2]["content"])["hits"][0]["id"]
            return reply({"tool_calls": [call("read_note", {"id": note}, "c")]})
        assert messages[-1]["tool_call_id"] == "c"
        assert "text" in json.loads(messages[-1]["content"])
        return reply({"content": "综合两次工具结果后的回答"})

    trace = collect(
        Remote("https://mock.invalid/v1", "test", "test-key", httpx.MockTransport(handler))
    )
    assert trace[-1]["tokens"] == 36
    assert len(trace[-1]["sources"]) == 1
    assert trace[-1]["kind"] == "answer"


def test_repetition_stops_even_with_different_call_ids():
    # 特意让每次的 ID 不同，验证循环能识别换了编号的重复请求。
    def repeated(request):
        call_id = str(len(json.loads(request.content)["messages"]))
        return reply({"tool_calls": [call("search_notes", {"query": "测试"}, call_id)]})

    trace = collect(Remote("https://mock.invalid", "test", None, httpx.MockTransport(repeated)))
    assert trace[-1]["reason"] == "repeated"
    assert len([event for event in trace if event["kind"] == "tool"]) == 1


@pytest.mark.parametrize("status", [200, 401, 429])
def test_remote_error_hides_response(status):
    def handler(_):
        return httpx.Response(status, text="private detail")

    trace = collect(
        Remote("https://mock.invalid", "test", None, httpx.MockTransport(handler), backoff=0)
    )
    assert trace[-1]["reason"] == "model_error"
    assert "private detail" not in trace[-1]["text"]


def test_remote_retries_transient_503_then_succeeds():
    # 重试要在同一轮内先把等待事件推给页面，恢复后不能多扣一轮。
    attempts = 0

    def handler(_):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, text="busy")
        return reply({"content": "重试成功"})

    trace = collect(
        Remote("https://mock.invalid", "test", None, httpx.MockTransport(handler), backoff=0)
    )
    assert attempts == 2
    assert [(e["kind"], e["turn"]) for e in trace] == [("retry", 1), ("answer", 1)]
    assert trace[0]["reason"] == "HTTP 503"


def test_remote_does_not_retry_401():
    # 鉴权失败不是偶发抖动，原样重发只会空转并拖慢报错反馈。
    attempts = 0

    def handler(_):
        nonlocal attempts
        attempts += 1
        return httpx.Response(401, text="unauthorized")

    trace = collect(
        Remote("https://mock.invalid", "test", None, httpx.MockTransport(handler), backoff=0)
    )
    assert attempts == 1
    assert [e["kind"] for e in trace] == ["stop"]
    assert trace[-1]["reason"] == "model_error"


def test_remote_retries_connect_error_then_succeeds():
    # 网络闪断与 5xx 一样可恢复，恢复前同样需要发出 retry 事件。
    attempts = 0

    def handler(_):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ConnectError("x")
        return reply({"content": "连接恢复"})

    trace = collect(
        Remote("https://mock.invalid", "test", None, httpx.MockTransport(handler), backoff=0)
    )
    assert attempts == 2
    assert [(e["kind"], e["turn"]) for e in trace] == [("retry", 1), ("answer", 1)]


def test_sse_and_limits(monkeypatch):
    monkeypatch.setattr(main, "configured_model", lambda: None)

    async def verify():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app), base_url="http://local"
        ) as client:
            assert (await client.get("/api/config")).json()["remote"] is None
            assert (await client.get("/api/evaluation/3")).json()["k"] == 3
            for invalid in [{"query": "  "}, {"query": "x", "limit": 0}, {"query": "x", "k": 8}]:
                assert (await client.post("/api/run", json=invalid)).status_code == 422
            assert (
                await client.post("/api/run", json={"query": "hi", "mode": "remote"})
            ).status_code == 400
            response = await client.post("/api/run", json={"query": "qwxzy0000"})
            assert response.headers["content-type"].startswith("text/event-stream")
            events = [
                json.loads(frame.removeprefix("data: "))
                for frame in response.text.strip().split("\n\n")
            ]
            assert events[-1]["kind"] == "answer" and not events[-1]["sources"]
            assert events[1]["result"]["hits"] == []

    asyncio.run(verify())


def test_deepseek_keeps_required_tool_history_off_the_event_stream():
    def handler(request):
        assert request.url == "https://api.deepseek.com/chat/completions"
        body = json.loads(request.content)
        assert body["model"] == "deepseek-flash"
        messages = body["messages"]
        if len(messages) == 2:
            return reply(
                {
                    "reasoning_content": "mock-private-field",
                    "tool_calls": [call("search_notes", {"query": "BM25"}, "a")],
                }
            )
        assert messages[-2]["reasoning_content"] == "mock-private-field"
        assert messages[-1]["tool_call_id"] == "a"
        return reply({"content": "ok"})

    model = Remote(
        "https://api.deepseek.com", "deepseek-flash", "mock-key", httpx.MockTransport(handler)
    )
    trace = collect(model)
    assert trace[-1]["kind"] == "answer"
    assert "mock-private-field" not in json.dumps(trace)


def test_local_config_refresh_and_key_privacy(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "ROOT", tmp_path)
    for key in ("MODEL_NAME", "MODEL_BASE_URL", "MODEL_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    config = "MODEL_NAME=deepseek-flash\nMODEL_BASE_URL=https://api.deepseek.com\nMODEL_API_KEY="
    path = tmp_path / ".env"
    path.write_text(config)
    assert main.config()["remote"] is None
    path.write_text(config + "local-test-secret")
    assert main.config()["remote"] == "deepseek-flash"
    assert "local-test-secret" not in json.dumps(main.config())


def test_save_key_is_local_persistent_and_never_echoed(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "ROOT", tmp_path)
    for key in ("MODEL_NAME", "MODEL_BASE_URL", "MODEL_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    path = tmp_path / ".env"
    path.write_text("KEEP=yes\nMODEL_API_KEY=\n")
    origin = "http://127.0.0.1:8765"
    headers = {"origin": origin, "x-configure": "deepseek"}

    async def verify():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app), base_url=origin
        ) as client:
            for value, status, source in [
                ("sk-local-test-only", 403, "https://other.invalid"),
                ("sk-local-test-only\nBAD=x", 400, origin),
                ("sk-local-test-only", 200, origin),
                ("sk-local-key-updated", 200, origin),
            ]:
                result = await client.post(
                    "/api/config/deepseek", headers={**headers, "origin": source}, content=value
                )
                assert result.status_code == status
                assert "sk-local" not in result.text
                if status != 200:
                    assert not main.configured_model()
                    continue
                assert main.configured_model().headers["Authorization"] == "Bearer " + value
                config = await client.get("/api/config")
                assert config.json()["remote"] == "deepseek-flash"
                assert "sk-local" not in config.text
                assert path.stat().st_mode & 0o777 == 0o600
                assert "KEEP=yes" in path.read_text()

    asyncio.run(verify())
