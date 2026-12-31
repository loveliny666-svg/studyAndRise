"""两路召回共用一份笔记，保留各自的名次，便于解释融合后为什么会换序。"""

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Literal

DATA = Path(__file__).resolve().parents[1] / "data"
Strategy = Literal["bm25", "hybrid"]
RRF_K = 60


def terms(text: str):
    # “工具调用”拆成“工具、具调、调用”。英文标识符整体保留，避免拆散 tool_call_id。
    for token in re.findall(r"[a-z0-9_]+|[一-鿿]+", text.lower()):
        if token.isascii():
            yield token
        else:
            for i in range(len(token) - 1):
                yield token[i : i + 2]


def ranks(scores):
    # 先排除零分项，再按编号打破平局。否则完全无关的笔记也会因拿到名次而获得融合分。
    return {
        key: i
        for i, key in enumerate(
            sorted((k for k, v in scores.items() if v > 0), key=lambda k: (-scores[k], k)), 1
        )
    }


class Index:
    def __init__(self, notes, concepts):
        self.notes = {n["id"]: n for n in notes}
        self.concepts = concepts
        self.docs = {}
        self.features = {}
        self.df = Counter()
        for key, n in self.notes.items():
            text = n["title"] + "。" + n["text"]
            self.docs[key] = Counter(terms(text))
            # 同一个词在一篇里出现十次，文档频率也只加一。词在篇内的次数另存在 docs 中。
            self.df.update(self.docs[key].keys())
            self.features[key] = self.encode(text)
        self.avg_len = sum(d.total() for d in self.docs.values()) / len(notes)

    def encode(self, text):
        # 词表每行对应一个二值特征。同一行命中多个别名也只记一次，不让同义词堆叠抬高相似度。
        text = text.lower()
        return {i for i, row in enumerate(self.concepts) if any(alias in text for alias in row)}

    def search(self, query: str, strategy: Strategy, k: int):
        q = set(terms(query))
        bm = {}
        for key, doc in self.docs.items():
            # BM25 的 k1 取 1.2，b 取 0.75。长文更容易碰到查询词，长度归一化抵消一部分优势。
            norm = 1.2 * (0.25 + 0.75 * doc.total() / self.avg_len)
            bm[key] = sum(
                math.log(1 + (len(self.docs) - self.df[t] + 0.5) / (self.df[t] + 0.5))
                * doc[t]
                * 2.2
                / (doc[t] + norm)
                for t in sorted(q.intersection(doc))
            )
        lexical = ranks(bm)
        vector = {}
        scores = bm
        if strategy == "hybrid":
            features = self.encode(query)
            if features:
                # 二值向量的点积等于交集大小，模长等于激活维数的平方根。只存激活的位置就够了。
                vector = ranks(
                    {
                        key: len(features & v) / math.sqrt(len(features) * len(v))
                        for key, v in self.features.items()
                        if v
                    }
                )
            # 两路分数尺度不同，RRF 只用名次。先融合再截断，避免提前丢掉两路都排在 K 之后的候选。
            # 试试信号量那道题。两篇笔记的名次恰好互换，最终决定首位的是编号。
            scores = {
                key: sum(1 / (RRF_K + r[key]) for r in (lexical, vector) if key in r)
                for key in self.notes
            }
        return [
            {
                "id": key,
                "title": self.notes[key]["title"],
                "score": round(scores[key], 6),
                "bm25_rank": lexical.get(key),
                "concept_rank": vector.get(key),
            }
            for key in list(ranks(scores))[:k]
        ]


def read_data(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


INDEX = Index(read_data("notes.json"), read_data("concepts.json"))
