import asyncio
import json

import pytest

from app.agent_eval import BASELINE, check, evaluate_agent, judge
from app.evaluation import evaluate
from app.models import Demo
from app.retrieval import INDEX, STRATEGIES, read_data


def test_judge_valid_answer():
    events = [
        {"kind": "tool", "turn": 1, "name": "search_notes", "result": {"hits": [{"id": "N01"}]}},
        {"kind": "tool", "turn": 2, "name": "read_note", "result": {"id": "N01", "text": "内容"}},
        {"kind": "answer", "turn": 3, "text": "内容 [N01]", "sources": ["N01"], "tokens": 30},
    ]
    row = judge(events, "N01")
    assert row["answered"] is True
    assert row["stop_reason"] is None
    assert row["source_hit"] is True
    assert row["citation_valid"] is True
    assert row["search_first"] is True
    assert row["tool_errors"] == 0
    assert row["turns"] == 3
    assert row["tool_calls"] == 2
    assert row["tokens"] == 30


def test_judge_rejects_unread_citation():
    # 目标 N01 读过了，但正文多引了没读过的 N02，应该判为引用越界。
    events = [
        {"kind": "tool", "turn": 1, "name": "search_notes", "result": {"hits": [{"id": "N01"}]}},
        {"kind": "tool", "turn": 2, "name": "read_note", "result": {"id": "N01", "text": "内容"}},
        {"kind": "answer", "turn": 3, "text": "内容 [N01] [N02]", "sources": ["N01"], "tokens": 30},
    ]
    row = judge(events, "N01")
    assert row["answered"] is True
    assert row["source_hit"] is True
    assert row["citation_valid"] is False


def test_judge_stop_event():
    events = [
        {"kind": "retry", "turn": 1, "attempt": 1, "delay": 0, "reason": "HTTP 503"},
        {"kind": "tool", "turn": 1, "name": "search_notes", "result": {"error": "请修正参数"}},
        {"kind": "stop", "turn": 2, "reason": "repeated", "text": "已停止"},
    ]
    row = judge(events, "N01")
    assert row["answered"] is False
    assert row["stop_reason"] == "repeated"
    assert row["source_hit"] is False
    assert row["citation_valid"] is False
    assert row["tool_errors"] == 1
    assert row["retries"] == 1
    assert row["tokens"] is None


@pytest.mark.parametrize("cases_name,filename", [("cases", "cases.json"), ("holdout", "holdout.json")])
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_demo_source_accuracy_matches_hit_at_1(cases_name, filename, strategy):
    # 演示模式不改写问题、只读第一篇，读对目标的比例应当等于检索的 Hit@1。
    agent = asyncio.run(evaluate_agent(cases_name, strategy, Demo()))
    retrieval = evaluate(1, filename)["metrics"][strategy]["recall"]
    assert agent["metrics"]["source_accuracy"] == retrieval


def test_holdout_ids_and_disjoint_questions():
    # 对照 N18，留出集不能和开发集重题，目标编号也都要在笔记库里。
    cases = read_data("cases.json")
    holdout = read_data("holdout.json")
    case_questions = {q for _, q, _ in cases}
    holdout_questions = [q for _, q, _ in holdout]
    assert len(holdout_questions) == len(set(holdout_questions))
    assert not (set(holdout_questions) & case_questions)
    assert {target for _, _, target in holdout} <= set(INDEX.notes)


def test_baseline_check_passes_and_detects_regression():
    # 当前代码要能通过；把任意一个质量比例调低时应当报出退化。
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))

    async def run_all():
        return [
            await evaluate_agent(cases_name, strategy, Demo())
            for cases_name in ("cases", "holdout")
            for strategy in STRATEGIES
        ]

    results = asyncio.run(run_all())
    assert check(results, baseline) == []

    regressed = [
        {**r, "metrics": {**r["metrics"], "source_accuracy": r["metrics"]["source_accuracy"] - 0.1}}
        if r["cases"] == "cases" and r["strategy"] == "hybrid"
        else r
        for r in results
    ]
    failures = check(regressed, baseline)
    assert failures
    assert any("cases/hybrid source_accuracy" in msg for msg in failures)
