"""四路检索共用同一份笔记，保留各自的名次，方便看清排序是在哪一步变掉的。"""

import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Literal

import httpx
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
Strategy = Literal["bm25", "hybrid", "vector", "rerank"]
STRATEGIES: tuple[Strategy, ...] = ("bm25", "hybrid", "vector", "rerank")
RRF_K = 60
# 交叉重排用固定候选池，不跟着用户选的 K 变。
# 只重排前 K 篇的话，Top 1 永远看不到第 2 篇，Top K 增大时前排顺序也会跟着跳。
RERANK_POOL = 6


class RetrievalConfigError(Exception):
    pass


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


def norm_vec(values) -> list[float]:
    norm = math.sqrt(sum(float(x) * float(x) for x in values))
    if norm == 0:
        return []
    return [float(x) / norm for x in values]


def _settings():
    return {**dotenv_values(ROOT / ".env"), **os.environ}


class Index:
    def __init__(self, notes, concepts, vectors=None, transport=None):
        self.notes = {n["id"]: n for n in notes}
        self.concepts = concepts
        self.texts = {key: n["title"] + "。" + n["text"] for key, n in self.notes.items()}
        self.docs = {}
        self.features = {}
        self.df = Counter()
        for key, text in self.texts.items():
            self.docs[key] = Counter(terms(text))
            # 同一个词在一篇里出现十次，文档频率也只加一。词在篇内的次数另存在 docs 中。
            self.df.update(self.docs[key].keys())
            self.features[key] = self.encode(text)
        self.avg_len = sum(d.total() for d in self.docs.values()) / len(notes)

        snapshot = vectors or {}
        self.embedding_model = snapshot.get("embedding_model")
        self.query_prefix = snapshot.get("query_prefix", "")
        self.rerank_model = snapshot.get("rerank_model")
        self.note_vectors = {
            key: norm_vec(vec) for key, vec in (snapshot.get("notes") or {}).items()
        }
        self.query_vectors = {
            q: norm_vec(vec) for q, vec in (snapshot.get("queries") or {}).items()
        }
        self.reranked = snapshot.get("rerank") or {}
        self.transport = transport
        # 在线结果按 (model, text) 缓存在进程里，免得同一轮循环反复去算那 18 篇笔记向量。
        self._online_notes: dict[str, dict[str, list[float]]] = {}
        self._online_queries: dict[tuple[str, str], list[float]] = {}
        self._online_rerank: dict[tuple[str, str, tuple[str, ...]], dict[str, float]] = {}

    def encode(self, text):
        # 词表每行对应一个二值特征。同一行命中多个别名也只记一次，不让同义词堆叠抬高相似度。
        text = text.lower()
        return {i for i, row in enumerate(self.concepts) if any(alias in text for alias in row)}

    def _call_embeddings(self, base: str, model: str, key: str | None, inputs: list[str]):
        headers = {"Authorization": "Bearer " + key} if key else {}
        url = base.rstrip("/") + "/embeddings"
        try:
            with httpx.Client(timeout=30, transport=self.transport) as client:
                resp = client.post(url, headers=headers, json={"model": model, "input": inputs})
                resp.raise_for_status()
            data = resp.json()["data"]
            ordered = sorted(data, key=lambda item: item["index"])
            vecs = [norm_vec(item["embedding"]) for item in ordered]
            if len(vecs) != len(inputs) or any(not v for v in vecs):
                raise ValueError("embedding count mismatch")
            return vecs
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            raise RetrievalConfigError(
                "在线向量接口调用失败，请检查 EMBED_BASE_URL、EMBED_MODEL 与鉴权。"
            ) from exc

    def _dense_vectors(self, query: str):
        cfg = _settings()
        base = (cfg.get("EMBED_BASE_URL") or "").strip()
        model = (cfg.get("EMBED_MODEL") or "").strip()
        api_key = (cfg.get("EMBED_API_KEY") or "").strip() or None

        # 换了别的向量模型就不再复用离线快照，两个不同空间的向量直接算点积没意义。
        use_snapshot = not model or model == self.embedding_model
        if use_snapshot and query in self.query_vectors and self.note_vectors:
            return self.query_vectors[query], self.note_vectors
        if not base or not model:
            raise RetrievalConfigError(
                "离线快照仅预存了示例与评测题向量；自定义问题请在 .env 配置 EMBED_BASE_URL 与 EMBED_MODEL。"
            )

        if model == self.embedding_model and self.note_vectors:
            doc_vecs = self.note_vectors
            prompt = (
                query
                if not self.query_prefix or query.startswith(self.query_prefix)
                else self.query_prefix + query
            )
        else:
            if model not in self._online_notes:
                ids = list(self.texts)
                encoded = self._call_embeddings(base, model, api_key, [self.texts[i] for i in ids])
                self._online_notes[model] = dict(zip(ids, encoded))
            doc_vecs = self._online_notes[model]
            prompt = query

        cache_key = (model, prompt)
        if cache_key not in self._online_queries:
            self._online_queries[cache_key] = self._call_embeddings(base, model, api_key, [prompt])[0]
        return self._online_queries[cache_key], doc_vecs

    def _rerank_scores(self, query: str, pool: list[str]) -> dict[str, float]:
        cfg = _settings()
        base = (cfg.get("RERANK_BASE_URL") or "").strip()
        model = (cfg.get("RERANK_MODEL") or "").strip()
        api_key = (cfg.get("RERANK_API_KEY") or "").strip() or None

        use_snapshot = not model or model == self.rerank_model
        if use_snapshot and query in self.reranked:
            return {cid: float(self.reranked[query][cid]) for cid in pool}
        if not base or not model:
            raise RetrievalConfigError(
                "离线快照仅预存了示例与评测题重排分数；自定义问题请在 .env 配置 RERANK_BASE_URL 与 RERANK_MODEL。"
            )

        cache_key = (model, query, tuple(pool))
        if cache_key in self._online_rerank:
            return self._online_rerank[cache_key]

        headers = {"Authorization": "Bearer " + api_key} if api_key else {}
        url = base.rstrip("/") + "/rerank"
        docs = [self.texts[cid] for cid in pool]
        try:
            with httpx.Client(timeout=30, transport=self.transport) as client:
                resp = client.post(
                    url,
                    headers=headers,
                    json={"model": model, "query": query, "documents": docs},
                )
                resp.raise_for_status()
            results = resp.json()["results"]
            scores = {pool[item["index"]]: float(item["relevance_score"]) for item in results}
            if len(scores) != len(pool):
                raise ValueError("rerank count mismatch")
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise RetrievalConfigError(
                "在线重排接口调用失败，请检查 RERANK_BASE_URL、RERANK_MODEL 与鉴权。"
            ) from exc
        self._online_rerank[cache_key] = scores
        return scores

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
        concept = {}
        dense = {}
        fused = {}
        scores = bm
        if strategy == "hybrid":
            features = self.encode(query)
            if features:
                # 二值向量的点积等于交集大小，模长等于激活维数的平方根。只存激活的位置就够了。
                concept = ranks(
                    {
                        key: len(features & v) / math.sqrt(len(features) * len(v))
                        for key, v in self.features.items()
                        if v
                    }
                )
            # 两路分数尺度不同，RRF 只用名次。先融合再截断，避免提前丢掉两路都排在 K 之后的候选。
            # 试试信号量那道题。两篇笔记的名次恰好互换，最终决定首位的是编号。
            scores = {
                key: sum(1 / (RRF_K + r[key]) for r in (lexical, concept) if key in r)
                for key in self.notes
            }
            ordered = list(ranks(scores))[:k]
        elif strategy in ("vector", "rerank"):
            q_vec, doc_vecs = self._dense_vectors(query)
            if q_vec:
                # 向量已归一化，点积就是余弦相似度。零分及以下的项交给 ranks() 统一去掉。
                dense = ranks(
                    {
                        key: sum(a * b for a, b in zip(q_vec, dv))
                        for key, dv in doc_vecs.items()
                        if dv
                    }
                )
            rrf_scores = {
                key: sum(1 / (RRF_K + r[key]) for r in (lexical, dense) if key in r)
                for key in self.notes
            }
            fused = ranks(rrf_scores)
            if strategy == "vector":
                scores = rrf_scores
                ordered = list(fused)[:k]
            else:
                pool = list(fused)[:RERANK_POOL]
                scores = self._rerank_scores(query, pool)
                # 在线重排接口可能返回负分，不能套用 ranks() 里只保留正分的逻辑。
                ordered = sorted(pool, key=lambda cid: (-scores[cid], cid))[:k]
        else:
            ordered = list(lexical)[:k]
        return [
            {
                "id": key,
                "title": self.notes[key]["title"],
                "score": round(scores[key], 6),
                "bm25_rank": lexical.get(key),
                "concept_rank": concept.get(key),
                "vector_rank": dense.get(key),
                "rrf_rank": fused.get(key),
            }
            for key in ordered
        ]


def read_data(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


INDEX = Index(read_data("notes.json"), read_data("concepts.json"), read_data("vectors.json"))
