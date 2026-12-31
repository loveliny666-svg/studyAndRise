"""用 python -m app.agent_eval 跑完整个循环，看看搜到之后能不能一路答对。从 judge 读起。"""

import argparse
import asyncio
import json
import re
import sys

from .loop import Run, run
from .models import Demo
from .retrieval import DATA, STRATEGIES, read_data

CITE = re.compile(r"\[(N\d{2})\]")
# N18 提到调过规则的题只能算开发集。holdout.json 是在固定词表和排序后补的留出题。
CASE_FILES = {"cases": "cases.json", "holdout": "holdout.json"}
BASELINE = DATA / "agent_baseline.json"
# 门禁只看四个质量比例，不卡轮次和 Token。模型少绕一次弯路会让轮次变少，这通常是好事。
GATED = ("answer_rate", "source_accuracy", "citation_validity", "search_first_rate")


async def trace(query, strategy, model, k=3, limit=5):
    config = Run(query=query, strategy=strategy, k=k, limit=limit)
    return [event async for event in run(config, model)]


def judge(events, target):
    end = events[-1]
    tools = [event for event in events if event["kind"] == "tool"]
    answered = end["kind"] == "answer"
    sources = end["sources"] if answered else []
    cites = set(CITE.findall(end["text"])) if answered else set()
    return {
        "answered": answered,
        "stop_reason": None if answered else end["reason"],
        "source_hit": target in sources,
        # 只在列表里看到标题不算读过。正文里引用的每个 [Nxx] 都得真正调过 read_note，防止看标题猜内容。
        "citation_valid": answered and bool(cites) and cites <= set(sources),
        "search_first": bool(tools) and tools[0]["name"] == "search_notes",
        "tool_errors": sum(1 for tool in tools if "error" in tool["result"]),
        "retries": sum(1 for event in events if event["kind"] == "retry"),
        "turns": end["turn"],
        "tool_calls": len(tools),
        "tokens": end["tokens"] if answered else None,
    }


async def evaluate_agent(cases_name, strategy, model):
    # 演示模式固定读第一篇，所以这里的 source_accuracy 一定等于检索的 Hit@1。
    # 把 Demo 改成读 hits[1] 试试：引用依然合法，读对目标的题数却会掉下来。引用守规矩不代表找对了材料。
    rows = []
    # 一题题顺序跑，免得并发打满接口触发 429，看到费用不对也随时能停。
    for group, query, target in read_data(CASE_FILES[cases_name]):
        events = await trace(query, strategy, model)
        rows.append({"group": group, "query": query, "target": target, **judge(events, target)})
    n = len(rows)
    tokens = (
        sum(row["tokens"] for row in rows)
        if all(row["tokens"] is not None for row in rows)
        else None
    )
    metrics = {
        "answer_rate": sum(row["answered"] for row in rows) / n,
        "source_accuracy": sum(row["source_hit"] for row in rows) / n,
        "citation_validity": sum(row["citation_valid"] for row in rows) / n,
        "search_first_rate": sum(row["search_first"] for row in rows) / n,
        "avg_turns": sum(row["turns"] for row in rows) / n,
        "avg_tool_calls": sum(row["tool_calls"] for row in rows) / n,
        "tool_errors": sum(row["tool_errors"] for row in rows),
        "retries": sum(row["retries"] for row in rows),
        "tokens": tokens,
    }
    return {
        "cases": cases_name,
        "strategy": strategy,
        "model": model.model,
        "metrics": metrics,
        "rows": rows,
    }


def check(results, baseline):
    # 本地演示的结果是固定的，比基线低就是代码或数据变了。真实模型每次生成会有波动，不适合写进固定基线。
    failures = []
    for result in results:
        key = f"{result['cases']}/{result['strategy']}"
        expected = baseline.get(key)
        if expected is None:
            failures.append(f"{key}: 基线中缺少该组合")
            continue
        for metric in GATED:
            actual = result["metrics"][metric]
            if actual < expected[metric]:
                failures.append(f"{key} {metric}: {actual:.4f} < 基线 {expected[metric]:.4f}")
    return failures


def main(argv=None):
    parser = argparse.ArgumentParser(description="端到端 Agent 评测与回归门禁")
    parser.add_argument("--cases", choices=("cases", "holdout", "all"), default="all")
    parser.add_argument("--strategy", choices=(*STRATEGIES, "all"), default="all")
    parser.add_argument("--remote", action="store_true")
    parser.add_argument("--write-baseline", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    if args.remote and (args.write_baseline or args.check):
        parser.error("--remote 结果有采样波动，不能用于写入或校验静态基线")

    if args.remote:
        from .main import configured_model

        model = configured_model()
        if not model:
            print("请在服务端配置模型后再使用 --remote。", file=sys.stderr)
            return 2
        print("注意：--remote 会调用模型服务并可能产生费用。", file=sys.stderr)
    else:
        model = Demo()

    cases_list = list(CASE_FILES) if args.cases == "all" else [args.cases]
    strategies = STRATEGIES if args.strategy == "all" else (args.strategy,)

    async def run_all():
        return [
            await evaluate_agent(cases_name, strategy, model)
            for cases_name in cases_list
            for strategy in strategies
        ]

    results = asyncio.run(run_all())

    if args.write_baseline:
        data = {f"{r['cases']}/{r['strategy']}": r["metrics"] for r in results}
        BASELINE.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"已写入基线：{BASELINE}")
        return 0

    for result in results:
        print(
            json.dumps(
                {
                    "cases": result["cases"],
                    "strategy": result["strategy"],
                    "model": result["model"],
                    **result["metrics"],
                },
                ensure_ascii=False,
            )
        )

    if args.check:
        baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
        failures = check(results, baseline)
        if failures:
            for line in failures:
                print(f"FAIL: {line}")
            return 1
        print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
