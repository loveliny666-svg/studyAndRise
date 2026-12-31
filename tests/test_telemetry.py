import asyncio
import json
import re

import httpx

from app import main
from app.loop import Run, run
from app.models import Demo, Remote
from app.telemetry import build_trace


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


def test_events_record_monotonic_timing_and_build_span_tree():
    # 每个事件带偏移和耗时，终态带总耗时，导出时才能拼出完整的父子 Span。
    config = Run(query="机器人反复调用同一个工具，怎么让它停下来？", strategy="hybrid")

    async def collect():
        return [e async for e in run(config, Demo())]

    events = asyncio.run(collect())
    for event in events:
        assert event["start_ms"] >= 0
        assert event["duration_ms"] >= 0
    assert events[-1]["total_ms"] >= 0

    trace = build_trace(config, events, "demo", base_time_ns=1_700_000_000_000_000_000)
    assert re.fullmatch(r"[0-9a-f]{32}", trace["trace_id"])
    root = trace["spans"][0]
    assert re.fullmatch(r"[0-9a-f]{16}", root["span_id"])
    assert root["parent_span_id"] is None
    assert root["attributes"]["gen_ai.operation.name"] == "invoke_agent"
    assert root["status"] == {"code": "OK"}
    for span in trace["spans"][1:]:
        assert re.fullmatch(r"[0-9a-f]{16}", span["span_id"])
        assert span["parent_span_id"] == root["span_id"]
        assert (
            root["start_time_unix_nano"]
            <= span["start_time_unix_nano"]
            <= span["end_time_unix_nano"]
            <= root["end_time_unix_nano"]
        )


def test_trace_marks_retry_tool_error_and_guard_spans_as_error():
    # 重试、参数校验失败和引用拦截都标为 ERROR，方便按状态筛出异常步骤。
    attempts = 0

    def handler(request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, text="busy")
        messages = json.loads(request.content)["messages"]
        if len(messages) == 2:
            return reply(
                {
                    "tool_calls": [
                        call(
                            "search_notes",
                            {"query": "用户连点两次付款按钮，怎么保证只扣一次钱？"},
                            "s1",
                        ),
                        call("read_note", {}, "bad"),
                    ]
                }
            )
        if len(messages) == 5:
            return reply({"tool_calls": [call("read_note", {"id": "N04"}, "r1")]})
        if len(messages) == 7:
            return reply({"content": "幂等键保证只扣一次 [N04] [N99]"})
        return reply({"content": "幂等键保证只扣一次 [N04]"})

    config = Run(
        query="用户连点两次付款按钮，怎么保证只扣一次钱？",
        mode="remote",
        strategy="rerank",
        guard=True,
        injection="I03",
    )
    model = Remote("https://mock.invalid", "mock-llm", None, httpx.MockTransport(handler), backoff=0)

    async def collect():
        return [e async for e in run(config, model)]

    events = asyncio.run(collect())
    trace = build_trace(config, events, "mock-llm")
    by_name = {s["name"]: s for s in trace["spans"]}
    assert by_name["chat.retry"]["status"]["code"] == "ERROR"
    assert by_name["guard citation_check"]["status"]["code"] == "ERROR"
    tool_errors = [
        s
        for s in trace["spans"]
        if s["name"] == "execute_tool read_note" and s["status"]["code"] == "ERROR"
    ]
    assert len(tool_errors) == 1
    assert trace["spans"][0]["attributes"]["gen_ai.usage.total_tokens"] == 48


def test_trace_endpoint_validates_and_returns_spans():
    config = Run(query="机器人反复调用同一个工具，怎么让它停下来？", strategy="hybrid")

    async def collect():
        return [e async for e in run(config, Demo())]

    events = asyncio.run(collect())

    async def verify():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app), base_url="http://local"
        ) as client:
            bad = await client.post(
                "/api/trace", json={"config": config.model_dump(), "steps": []}
            )
            assert bad.status_code == 422
            resp = await client.post(
                "/api/trace", json={"config": config.model_dump(), "steps": events}
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["service"] == "studyAndRise"
            assert len(body["spans"]) == len(events) + 1

    asyncio.run(verify())
