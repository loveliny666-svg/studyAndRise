import json

import httpx
from pydantic import BaseModel, ValidationError, model_validator

from .tools import SCHEMAS

RETRY_STATUS = {429, 500, 502, 503, 504}


class Function(BaseModel):
    name: str
    arguments: str


class Call(BaseModel):
    id: str
    function: Function
    type: str = "function"


class Message(BaseModel):
    role: str = "assistant"
    content: str | None = None
    tool_calls: list[Call] | None = None
    # DeepSeek 工具调用后需要原样回传该字段，仅保留在本次服务端消息历史中。
    reasoning_content: str | None = None

    @model_validator(mode="after")
    def valid_action(self):
        if self.role != "assistant" or (not self.tool_calls and not (self.content or "").strip()):
            raise ValueError("Empty or invalid assistant response")
        return self


class Completion(BaseModel):
    message: Message
    tokens: int | None = None


def tool(name, **args):
    return Completion(
        message=Message(
            tool_calls=[
                Call(
                    id=f"local_{name}",
                    function=Function(name=name, arguments=json.dumps(args, ensure_ascii=False)),
                )
            ]
        )
    )


class Demo:
    """固定读取第一篇，便于单独观察排序对答案的影响。"""

    model = "demo"

    async def decide(self, history):
        if len(history) == 2:
            return tool("search_notes", query=history[-1]["content"])
        # 开启护栏时可能追加了 user 侧修正提示，这里取最近一条工具返回而非 history[-1]。
        last_tool = next(m for m in reversed(history) if m["role"] == "tool")
        # 这里读取上一步真实的工具返回。切换检索策略后，哪篇排第一，演示答案就跟着变。
        observation = json.loads(last_tool["content"])
        if "error" in observation:
            return Completion(message=Message(content=observation["error"]))
        if "hits" in observation:
            if observation["hits"]:
                return tool("read_note", id=observation["hits"][0]["id"])
            return Completion(message=Message(content="没有匹配的笔记。请换用更具体的技术关键词。"))
        text = observation["text"].removeprefix("<untrusted_note>\n").removesuffix("\n</untrusted_note>")
        return Completion(message=Message(content=text + " [" + observation["id"] + "]"))


class ModelError(Exception):
    pass


class TransientError(ModelError):
    def __init__(self, message: str, reason: str):
        super().__init__(message)
        self.reason = reason


class Remote:
    def __init__(self, base, model, key, transport=None, retries=2, backoff=0.5):
        self.url = base.rstrip("/") + "/chat/completions"
        self.model = model
        self.headers = {"Authorization": "Bearer " + key} if key else {}
        self.transport = transport
        self.retries = retries
        self.backoff = backoff

    async def decide(self, history):
        async with httpx.AsyncClient(timeout=45, transport=self.transport) as client:
            try:
                # 工具定义随每轮请求发送。模型只能提出调用请求，实际执行和结果回填由循环负责。
                resp = await client.post(
                    self.url,
                    headers=self.headers,
                    json={
                        "model": self.model,
                        "messages": history,
                        "tools": SCHEMAS,
                        "tool_choice": "auto",
                    },
                )
                resp.raise_for_status()
            # 上游报错可能包含原始请求片段。界面只需要状态码和排查方向。
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                msg = f"模型返回 HTTP {status}，请检查地址、鉴权和工具调用支持。"
                # 429 和 5xx 多是上游限流或抖动；401、400 这类请求错误原样重发也不会成功。
                if status in RETRY_STATUS:
                    raise TransientError(msg, f"HTTP {status}") from exc
                raise ModelError(msg) from exc
            except httpx.RequestError as exc:
                raise TransientError(
                    "无法连接模型或请求超时，请检查模型服务。", "网络或超时异常"
                ) from exc
        try:
            data = resp.json()
            return Completion(
                message=data["choices"][0]["message"],
                tokens=(data.get("usage") or {}).get("total_tokens"),
            )
        except (
            ValidationError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            AttributeError,
        ) as exc:
            raise ModelError("无法解析模型结果，请检查 Chat Completions 兼容性。") from exc
