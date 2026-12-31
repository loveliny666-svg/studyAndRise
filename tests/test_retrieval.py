import json

import httpx
import pytest

from app.evaluation import evaluate
from app.loop import Run, run
from app.models import Demo
from app.retrieval import INDEX, STRATEGIES, Index, read_data
from app.tools import Toolbox


def test_vocabulary_can_bridge_queries_without_lexical_matches():
    index = Index([{"id": "N01", "title": "快照", "text": "检查点"}], [["快照", "断点"]])
    assert not index.search("断点", "bm25", 1)
    hit = index.search("断点", "hybrid", 1)[0]
    assert hit["bm25_rank"] is None and hit["concept_rank"] == 1
    assert hit["score"] == pytest.approx(1 / 61, abs=1e-6)


def test_equal_rrf_breaks_ties_by_stable_id():
    # 这两篇得分完全相同。固定平局顺序，避免换个加载顺序就改变首条命中率。
    hits = INDEX.search("在并行查询中，怎样用信号量限制并发？", "hybrid", 3)
    assert [h["id"] for h in hits[:2]] == ["N11", "N12"]
    assert hits[0]["score"] == hits[1]["score"] == round(1 / 61 + 1 / 62, 6)


def test_gold_ids_exist_and_questions_are_distinct():
    cases = read_data("cases.json")
    assert len({q for _, q, _ in cases}) == len(cases)
    assert len(INDEX.notes) == len(read_data("notes.json"))
    assert all(key in INDEX.notes for _, _, key in cases)


def test_metrics_include_misses_in_denominator(monkeypatch):
    # 第三题漏召回，用它检查统计时有没有误把分母缩小到命中题数。
    data = [["test", "a", "N01"], ["test", "b", "N02"], ["test", "c", "N03"]]
    monkeypatch.setattr("app.evaluation.read_data", lambda _: data)
    monkeypatch.setattr(INDEX, "search", lambda q, mode, k: [{"id": "N01"}, {"id": "N02"}][:k])
    assert evaluate(2)["metrics"]["bm25"] == {"hits": 2, "recall": 2 / 3, "mrr": 0.5}
    assert evaluate(1)["metrics"]["hybrid"]["mrr"] == 1 / 3


def test_top_k_never_changes_previous_hits():
    # 固定候选池 RERANK_POOL 后，把 K 从 1 调到 5 只能追加候选，不能改写前排顺序。
    for filename in ("cases.json", "holdout.json"):
        for _, question, _ in read_data(filename):
            for mode in STRATEGIES:
                hits = INDEX.search(question, mode, 5)
                assert INDEX.search(question, mode, 1) == hits[:1]
                assert INDEX.search(question, mode, 3) == hits[:3]


def test_vector_and_rerank_on_tie_and_colloquial_queries():
    # 信号量这题在真向量和重排下都把 N12 放回了第一，不再靠编号打破平局。
    tie_q = "在并行查询中，怎样用信号量限制并发？"
    assert INDEX.search(tie_q, "vector", 1)[0]["id"] == "N12"
    assert INDEX.search(tie_q, "rerank", 1)[0]["id"] == "N12"
    # 留出集口语题绕开了 BM25 和手工词表，向量一路找回第 2，重排推到第 1。
    holdout_q = "刷新页面之后，之前跑到一半的流程还能找回来吗？"
    assert INDEX.search(holdout_q, "bm25", 3) == []
    assert INDEX.search(holdout_q, "hybrid", 3) == []
    assert [h["id"] for h in INDEX.search(holdout_q, "vector", 3)][1] == "N02"
    assert INDEX.search(holdout_q, "rerank", 1)[0]["id"] == "N02"


def test_missing_snapshot_returns_tool_error_without_crashing_demo(monkeypatch):
    # 快照里没有且没配在线接口时，把提示放在工具结果里返回，不让 Demo 报错崩溃。
    for key in ("EMBED_BASE_URL", "EMBED_MODEL", "RERANK_BASE_URL", "RERANK_MODEL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("app.retrieval._settings", dict)
    res = Toolbox("vector", 3).call("search_notes", json.dumps({"query": "未预存的新问题"}))
    assert "error" in res and "EMBED_BASE_URL" in res["error"]

    import asyncio

    async def run_demo():
        return [
            e async for e in run(Run(query="未预存的新问题", strategy="vector"), Demo())
        ]

    trace = asyncio.run(run_demo())
    assert trace[-1]["kind"] == "answer"
    assert "EMBED_BASE_URL" in trace[-1]["text"]


def test_online_embedding_and_negative_logit_rerank(monkeypatch):
    # 在线重排接口可能直接返回负分，不能让 ranks() 把负分全滤掉。
    env = {
        "EMBED_BASE_URL": "https://mock.invalid/v1",
        "EMBED_MODEL": "custom-embed",
        "EMBED_API_KEY": "k",
        "RERANK_BASE_URL": "https://mock.invalid/v1",
        "RERANK_MODEL": "custom-rerank",
        "RERANK_API_KEY": "k",
    }
    monkeypatch.setattr("app.retrieval._settings", lambda: env)

    def handler(request):
        body = json.loads(request.content)
        if request.url.path == "/v1/embeddings":
            assert request.headers["authorization"] == "Bearer k"
            vecs = []
            for text in body["input"]:
                vecs.append([0.0, 2.0] if "乙" in text else [1.0, 1.0])
            return httpx.Response(
                200, json={"data": [{"index": i, "embedding": v} for i, v in enumerate(vecs)]}
            )
        if request.url.path == "/v1/rerank":
            # 传入顺序是 pool = [N02, N01]，让两篇都得负分且原本排第 2 的 N01 分更高，验证负 logit 不会被过滤。
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"index": 0, "relevance_score": -3.5},
                        {"index": 1, "relevance_score": -0.2},
                    ]
                },
            )
        return httpx.Response(404)

    idx = Index(
        [
            {"id": "N01", "title": "甲", "text": "内容甲"},
            {"id": "N02", "title": "乙", "text": "内容乙"},
        ],
        [],
        transport=httpx.MockTransport(handler),
    )
    hits = idx.search("乙", "rerank", 2)
    assert [h["id"] for h in hits] == ["N01", "N02"]
    assert hits[0]["score"] == -0.2 and hits[1]["score"] == -3.5
