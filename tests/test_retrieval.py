import pytest

from app.evaluation import evaluate
from app.retrieval import INDEX, Index, read_data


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
    for _, question, _ in read_data("cases.json"):
        for mode in ("bm25", "hybrid"):
            hits = INDEX.search(question, mode, 5)
            assert INDEX.search(question, mode, 1) == hits[:1]
            assert INDEX.search(question, mode, 3) == hits[:3]
