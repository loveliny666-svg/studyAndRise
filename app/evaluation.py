"""用 python -m app.evaluation 对比检索排名。每道题只标注一篇目标笔记。"""

import json

from .retrieval import INDEX, STRATEGIES, read_data


def evaluate(k: int, cases: str = "cases.json"):
    rows = []
    for group, query, target in read_data(cases):
        row = {
            "group": group,
            "query": query,
            "target": target,
            "title": INDEX.notes[target]["title"],
        }
        # 各路都用原始问题，不让模型改写查询。否则很难分清差异来自检索策略还是改写。
        for mode in STRATEGIES:
            hits = INDEX.search(query, mode, k)
            row[mode] = next((i for i, h in enumerate(hits, 1) if h["id"] == target), None)
        rows.append(row)
    metrics = {}
    for mode in STRATEGIES:
        # 未命中没有名次，但仍要计入分母。比如三题排第一、第二、未命中，MRR 是 (1 + 0.5 + 0) / 3。
        # 每题只有一篇相关笔记，Recall@K 才能直接用命中题数除以总题数。
        ranks = [row[mode] for row in rows if row[mode] is not None]
        metrics[mode] = {
            "hits": len(ranks),
            "recall": len(ranks) / len(rows),
            "mrr": sum(1 / r for r in ranks) / len(rows),
        }
    return {"k": k, "metrics": metrics, "rows": rows}


if __name__ == "__main__":
    for k in (1, 3, 5):
        print(json.dumps({"k": k, **evaluate(k)["metrics"]}, ensure_ascii=False))
    for k in (1, 3, 5):
        print(
            json.dumps(
                {"cases": "holdout", "k": k, **evaluate(k, "holdout.json")["metrics"]},
                ensure_ascii=False,
            )
        )
