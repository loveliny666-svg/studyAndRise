"""离线生成 data/vectors.json 快照，或用 --serve 端口 启动临时在线向量与重排服务。

复现快照：uv run --no-project --with numpy --with torch --with transformers --with safetensors --with onnxruntime --with sentencepiece --with protobuf python scripts/build_vectors.py
"""

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = Path.home() / ".cache" / "study-and-rise" / "models"

EMBED_REPO = "BAAI/bge-small-zh-v1.5"
EMBED_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
    "model.safetensors",
)
# BGE 训练时只给问题加这段前缀，笔记正文保持原样。
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

RERANK_REPO = "netease-youdao/bce-reranker-base_v1"
RERANK_FILES = (
    "config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "sentencepiece.bpe.model",
    "rerank.onnx",
)

HOMEPAGE_EXTRA = ["什么是 SSE 流式响应的缓冲？"]


def download_repo(repo: str, files: tuple[str, ...]) -> Path:
    dest = CACHE / repo.replace("/", "__")
    dest.mkdir(parents=True, exist_ok=True)
    for name in files:
        target = dest / name
        if target.exists() and target.stat().st_size > 0:
            continue
        url = f"https://modelscope.cn/models/{repo}/resolve/master/{name}"
        part = dest / f"{name}.part"
        print(f"下载 {repo}/{name} ...", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as resp, part.open("wb") as fp:
            while chunk := resp.read(1024 * 1024):
                fp.write(chunk)
        # 先写临时文件再替换，免得下载断了一半，下次运行时误以为已经下好了。
        part.replace(target)
    return dest


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return matrix / norms


def sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


class Models:
    def __init__(self):
        import onnxruntime as ort
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        embed_dir = download_repo(EMBED_REPO, EMBED_FILES)
        print(f"加载向量模型 {EMBED_REPO} ...", flush=True)
        self.embed_tok = AutoTokenizer.from_pretrained(str(embed_dir))
        self.embed_model = AutoModel.from_pretrained(str(embed_dir))
        self.embed_model.eval()

        rerank_dir = download_repo(RERANK_REPO, RERANK_FILES)
        print(f"加载重排模型 {RERANK_REPO} ...", flush=True)
        self.rerank_tok = AutoTokenizer.from_pretrained(str(rerank_dir), use_fast=False)
        self.rerank_sess = ort.InferenceSession(
            str(rerank_dir / "rerank.onnx"),
            providers=["CPUExecutionProvider"],
        )
        self.rerank_inputs = [inp.name for inp in self.rerank_sess.get_inputs()]

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        batch = self.embed_tok(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        with self.torch.no_grad():
            outputs = self.embed_model(**batch)
            # BGE 官方 1_Pooling/config.json 用 CLS 池化，归一化后点积就是余弦相似度。
            cls_vecs = outputs[0][:, 0].cpu().numpy().astype(np.float32)
        normed = l2_normalize(cls_vecs)
        return [[round(float(x), 5) for x in row] for row in normed]

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        pairs = [(query, doc) for doc in documents]
        encoded = self.rerank_tok(
            pairs,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="np",
        )
        # 按 ONNX 模型声明的输入名传值，免得 XLM-RoBERTa 没有 token_type_ids 时报错。
        feed = {
            name: np.asarray(encoded[name], dtype=np.int64)
            for name in self.rerank_inputs
            if name in encoded
        }
        logits = self.rerank_sess.run(None, feed)[0]
        flat = np.asarray(logits, dtype=np.float32).reshape(-1)
        probs = sigmoid(flat)
        return [round(float(x), 6) for x in probs]


def build_snapshot(models: Models):
    notes = json.loads((DATA / "notes.json").read_text(encoding="utf-8"))
    cases = json.loads((DATA / "cases.json").read_text(encoding="utf-8"))
    holdout = json.loads((DATA / "holdout.json").read_text(encoding="utf-8"))

    note_ids = [n["id"] for n in notes]
    note_texts = [n["title"] + "。" + n["text"] for n in notes]

    queries: list[str] = []
    for _, q, _ in [*cases, *holdout]:
        if q not in queries:
            queries.append(q)
    for q in HOMEPAGE_EXTRA:
        if q not in queries:
            queries.append(q)

    print(f"编码 {len(note_ids)} 篇笔记与 {len(queries)} 条查询 ...", flush=True)
    note_vecs = models.encode(note_texts)
    prefixed_queries = [
        q if q.startswith(QUERY_PREFIX) else QUERY_PREFIX + q for q in queries
    ]
    query_vecs = models.encode(prefixed_queries)

    print("计算交叉编码重排得分 ...", flush=True)
    rerank_scores = {}
    for idx, q in enumerate(queries, 1):
        scores = models.rerank(q, note_texts)
        rerank_scores[q] = dict(zip(note_ids, scores))
        if idx % 10 == 0 or idx == len(queries):
            print(f"  rerank {idx}/{len(queries)}", flush=True)

    payload = {
        "embedding_model": EMBED_REPO,
        "query_prefix": QUERY_PREFIX,
        "rerank_model": RERANK_REPO,
        "notes": dict(zip(note_ids, note_vecs)),
        "queries": dict(zip(queries, query_vecs)),
        "rerank": rerank_scores,
    }
    out = DATA / "vectors.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    size_kb = out.stat().st_size / 1024
    print(f"已写入 {out} ({size_kb:.1f} KB)", flush=True)


def serve(models: Models, port: int):
    import uvicorn
    from fastapi import FastAPI
    from pydantic import BaseModel

    app = FastAPI(title="studyAndRise local embedding/rerank")

    class EmbedRequest(BaseModel):
        model: str = EMBED_REPO
        input: str | list[str]

    class RerankRequest(BaseModel):
        model: str = RERANK_REPO
        query: str
        documents: list[str]

    @app.get("/health")
    def health():
        return {"ok": True, "embedding_model": EMBED_REPO, "rerank_model": RERANK_REPO}

    @app.post("/embeddings")
    def embeddings(req: EmbedRequest):
        texts = [req.input] if isinstance(req.input, str) else req.input
        vecs = models.encode(texts)
        return {
            "model": req.model,
            "data": [{"index": i, "embedding": v} for i, v in enumerate(vecs)],
        }

    @app.post("/rerank")
    def rerank(req: RerankRequest):
        scores = models.rerank(req.query, req.documents)
        return {
            "model": req.model,
            "results": [{"index": i, "relevance_score": s} for i, s in enumerate(scores)],
        }

    uvicorn.run(app, host="127.0.0.1", port=port)


def main():
    parser = argparse.ArgumentParser(description="生成离线向量快照或启动本地推理服务")
    parser.add_argument("--serve", type=int, default=0, help="指定端口启动本地 /embeddings 与 /rerank")
    args = parser.parse_args()

    models = Models()
    if args.serve:
        serve(models, args.serve)
    else:
        build_snapshot(models)


if __name__ == "__main__":
    main()
