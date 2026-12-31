"""把一次运行的事件整理成父子 Span，方便看时间花在了模型上还是工具上。"""

import secrets
import time

from .loop import Run


def build_trace(
    config: Run,
    events: list[dict],
    model_name: str,
    base_time_ns: int | None = None,
) -> dict:
    trace_id = secrets.token_hex(16)
    root_id = secrets.token_hex(8)
    end = events[-1] if events else {}
    total_ms = end.get("total_ms")
    if total_ms is None:
        total_ms = max(
            (float(e.get("start_ms", 0.0)) + float(e.get("duration_ms", 0.0)) for e in events),
            default=0.0,
        )
    total_ms = max(0.0, float(total_ms))
    total_ns = round(total_ms * 1_000_000)
    # 导出在运行结束后才点。用当前时间倒推起点，再加上每步的单调时钟偏移，时间贴近真实时刻，也不会因为系统校时让子节点跑到父节点外面。
    anchor_ns = base_time_ns if base_time_ns is not None else (time.time_ns() - total_ns)
    root_end_ns = anchor_ns + total_ns

    root_attrs = {
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.request.model": model_name,
        "study.query": config.query,
        "study.strategy": config.strategy,
        "study.top_k": config.k,
        "study.guard": config.guard,
        "study.turns": end.get("turn", 0),
    }
    if end.get("tokens") is not None:
        root_attrs["gen_ai.usage.total_tokens"] = end["tokens"]
    if config.injection:
        root_attrs["study.injection"] = config.injection

    root_status = (
        {"code": "OK"}
        if end.get("kind") == "answer"
        else {"code": "ERROR", "message": end.get("reason", "incomplete")}
    )
    root_span = {
        "trace_id": trace_id,
        "span_id": root_id,
        "parent_span_id": None,
        "name": "invoke_agent studyAndRise",
        "kind": "INTERNAL",
        "start_time_unix_nano": anchor_ns,
        "end_time_unix_nano": root_end_ns,
        "duration_ms": round(total_ms, 2),
        "status": root_status,
        "attributes": root_attrs,
    }

    def child(name: str, event: dict, status: dict, attributes: dict):
        rel_start_ms = max(0.0, float(event.get("start_ms", 0.0)))
        dur_ms = max(0.0, float(event.get("duration_ms", 0.0)))
        start_ns = min(root_end_ns, anchor_ns + round(rel_start_ms * 1_000_000))
        # 把子节点结束时间卡在父节点之内，免得四舍五入多出几纳秒把时间轴画歪。
        end_ns = max(start_ns, min(root_end_ns, start_ns + round(dur_ms * 1_000_000)))
        return {
            "trace_id": trace_id,
            "span_id": secrets.token_hex(8),
            "parent_span_id": root_id,
            "name": name,
            "kind": "INTERNAL",
            "start_time_unix_nano": start_ns,
            "end_time_unix_nano": end_ns,
            "duration_ms": round(dur_ms, 2),
            "status": status,
            "attributes": attributes,
        }

    children = []
    for event in events:
        kind = event.get("kind")
        turn = event.get("turn", 0)
        if kind == "retry":
            children.append(
                child(
                    "chat.retry",
                    event,
                    {"code": "ERROR", "message": event.get("reason", "transient_error")},
                    {
                        "gen_ai.operation.name": "chat",
                        "study.turn": turn,
                        "retry.attempt": event.get("attempt"),
                        "retry.backoff_s": event.get("delay"),
                    },
                )
            )
        elif kind == "decision":
            attrs = {
                "gen_ai.operation.name": "chat",
                "gen_ai.request.model": model_name,
                "study.turn": turn,
                "study.tool_call_count": len(event.get("calls", [])),
            }
            if event.get("tokens") is not None:
                attrs["gen_ai.usage.total_tokens"] = event["tokens"]
            children.append(child(f"chat {model_name}", event, {"code": "OK"}, attrs))
        elif kind == "tool":
            result = event.get("result") or {}
            status = (
                {"code": "ERROR", "message": str(result["error"])}
                if "error" in result
                else {"code": "OK"}
            )
            children.append(
                child(
                    f"execute_tool {event.get('name', 'unknown')}",
                    event,
                    status,
                    {
                        "gen_ai.operation.name": "execute_tool",
                        "gen_ai.tool.name": event.get("name"),
                        "gen_ai.tool.call.id": event.get("id"),
                        "study.turn": turn,
                    },
                )
            )
        elif kind == "guard":
            children.append(
                child(
                    "guard citation_check",
                    event,
                    {"code": "ERROR", "message": "unread_citation"},
                    {
                        "study.turn": turn,
                        "guard.invalid_citations": event.get("invalid", []),
                    },
                )
            )
        elif kind == "answer":
            children.append(
                child(
                    f"chat {model_name}",
                    event,
                    {"code": "OK"},
                    {
                        "gen_ai.operation.name": "chat",
                        "gen_ai.request.model": model_name,
                        "study.turn": turn,
                        "study.final_answer": True,
                        "study.sources": event.get("sources", []),
                    },
                )
            )
        elif kind == "stop" and float(event.get("duration_ms", 0.0)) > 0:
            children.append(
                child(
                    f"chat {model_name}",
                    event,
                    {"code": "ERROR", "message": event.get("reason", "stopped")},
                    {
                        "gen_ai.operation.name": "chat",
                        "study.turn": turn,
                        "study.stop_reason": event.get("reason"),
                    },
                )
            )

    return {
        "trace_id": trace_id,
        "service": "studyAndRise",
        "total_ms": round(total_ms, 2),
        "spans": [root_span, *children],
    }
