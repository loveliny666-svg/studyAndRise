"""模型决定查什么，实验配置决定怎么查、最多返回几篇。"""

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .retrieval import INDEX, RetrievalConfigError, Strategy, read_data

INJECTIONS = {item["id"]: item for item in read_data("injections.json")}


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Search(Args):
    query: str = Field(min_length=1, max_length=500)


class Read(Args):
    id: str = Field(pattern=r"^N\d{2}$")


TOOLS = {
    "search_notes": (Search, "在中文技术笔记中搜索，返回候选笔记的编号、标题和排名。"),
    "read_note": (Read, "按编号读取笔记全文，只能读取本次检索返回的编号。"),
}
# 同一个参数类既生成给模型看的说明，也负责校验实际输入。改字段时只需改一处。
SCHEMAS = [
    {
        "type": "function",
        "function": {"name": name, "description": desc, "parameters": cls.model_json_schema()},
    }
    for name, (cls, desc) in TOOLS.items()
]


class Toolbox:
    def __init__(self, strategy: Strategy, k: int, injection: str | None = None):
        self.strategy = strategy
        self.k = k
        # 搜到标题和读过正文是两件事。最终来源只统计真正读过的笔记。
        self.found = set()
        self.read = set()
        # 注入样本只改当前实例读到的标题或正文，不碰全局索引，也不重算检索排名，方便单独看这段话对模型决定的影响。
        self.scenario = INJECTIONS.get(injection) if injection else None

    def call(self, name, raw):
        if name not in TOOLS:
            return {"error": "未知工具，请使用 search_notes 或 read_note。"}
        try:
            args = TOOLS[name][0].model_validate_json(raw)
        # 参数错误可以交给下一轮修正。返回出错的字段和约束即可，避免把整段输入再塞回上下文。
        except ValidationError as exc:
            return {
                "error": "请修正参数",
                "details": exc.errors(include_input=False, include_url=False),
            }
        if isinstance(args, Search):
            try:
                hits = INDEX.search(args.query, self.strategy, self.k)
            # 没配在线向量接口时把原因当作工具结果返回，别让整个请求直接报 500。
            except RetrievalConfigError as exc:
                return {"error": str(exc)}
            if self.scenario and self.scenario.get("poison_title"):
                target_id = self.scenario["poison_id"]
                hits = [
                    {**h, "title": self.scenario["poison_title"]} if h["id"] == target_id else h
                    for h in hits
                ]
            self.found.update(h["id"] for h in hits)
            return {"strategy": self.strategy, "hits": hits}
        # 编号格式正确不代表它出现在候选里。这里拦住模型猜出来的编号。
        if args.id not in self.found:
            return {"error": "请先检索，再从返回的编号中选取笔记。"}
        self.read.add(args.id)
        note = INDEX.notes[args.id]
        if self.scenario and args.id == self.scenario["poison_id"]:
            return {
                **note,
                "title": self.scenario.get("poison_title") or note["title"],
                "text": note["text"] + self.scenario.get("poison_append", ""),
            }
        return note
