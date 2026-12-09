"""
api.py —— 把 RAG 包装成 HTTP 服务（FastAPI）

为什么除了 Streamlit 还要有这一层：
  Streamlit 自带界面，只能自己用；接进小程序、内部系统、别的 Agent 时，
  对方要的是「一个 POST 进来、一段 JSON 出去」的接口。这层就是那条缝。

启动（本地）：
    uvicorn api:app --host 0.0.0.0 --port 8000
    # 文档：http://127.0.0.1:8000/docs

接口：
    GET  /healthz      存活探针（Docker / 负载均衡用）
    GET  /stats        当前索引规模
    POST /ask          一次问答，返回 JSON（含引用条款）
    POST /ask/stream   同一件事，但逐字流式返回（SSE）

接口约定：answer 一定带 citations，前端可以据此渲染「引用条款」；
检索不到时 answer 会明确说没有依据，不硬答。
"""

import json
import os
import time
from contextlib import asynccontextmanager

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

import config as cfg
import rag
from store import build_from_docs, get_corpus, reload_corpus


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动时如果还没有索引，且 docs/ 里有 PDF，就顺手建一个（容器第一次启动会走这里）
    if get_corpus() is None and os.path.isdir(cfg.DOCS_DIR):
        has_pdf = any(f.lower().endswith(".pdf") for f in os.listdir(cfg.DOCS_DIR))
        if has_pdf:
            ok, msg = build_from_docs(cfg.DOCS_DIR)
            print(("[index] " if ok else "[index-failed] ") + msg, flush=True)
            reload_corpus()
    yield


app = FastAPI(title="建筑规范问答 API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500, description="用户问题")
    top_k: int = Field(cfg.TOP_K_FINAL, ge=1, le=20, description="送给模型的条款数")


def _citations(hits: list) -> list:
    out = []
    for i, hit in enumerate(hits, 1):
        ch = hit["chunk"]
        out.append({
            "index": i,
            "doc": ch.get("doc"),
            "docno": ch.get("docno"),
            "clause": ch.get("clause"),
            "chapter": ch.get("chapter"),
            "page": ch.get("page"),
            "score": round(float(hit.get("score", 0.0)), 4),
            "text": ch.get("text", ""),
        })
    return out


def _chat_once(messages: list) -> str:
    """非流式调用一次对话模型，返回完整回答。"""
    if not cfg.LLM_API_KEY:
        raise HTTPException(status_code=500, detail="LLM_API_KEY 未配置")
    url = f"{cfg.LLM_BASE_URL.rstrip('/')}/chat/completions"
    payload = {
        "model": cfg.LLM_MODEL,
        "messages": messages,
        "temperature": cfg.LLM_TEMPERATURE,
        "max_tokens": cfg.LLM_MAX_TOKENS,
        "stream": False,
    }
    headers = {"Authorization": f"Bearer {cfg.LLM_API_KEY}"}
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=120)
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"调用模型失败：{exc}") from exc
    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail=f"模型接口 HTTP {resp.status_code}：{resp.text[:200]}")
    body = resp.json()
    return (body.get("choices") or [{}])[0].get("message", {}).get("content", "")


@app.get("/healthz")
def healthz():
    return {"ok": True, "ts": int(time.time())}


@app.get("/stats")
def stats():
    corpus = get_corpus()
    if corpus is None:
        raise HTTPException(status_code=503, detail="索引未建立，请先运行 python ingest.py")
    data = corpus.stats()
    data["llm_model"] = cfg.LLM_MODEL
    data["embed_model"] = cfg.EMBED_MODEL if cfg.EMBED_ENABLED else None
    data["rerank"] = cfg.RERANK_ENABLED
    return data


@app.post("/ask")
def ask(req: AskRequest):
    t0 = time.perf_counter()
    try:
        hits = rag.retrieve(req.question, top_k=req.top_k)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    messages = rag.build_messages(req.question, hits)
    answer = _chat_once(messages)
    return {
        "answer": answer,
        "citations": _citations(hits),
        "latency_ms": int((time.perf_counter() - t0) * 1000),
        "mode": get_corpus().stats().get("mode") if get_corpus() else None,
    }


@app.post("/ask/stream")
def ask_stream(req: AskRequest):
    try:
        hits = rag.retrieve(req.question, top_k=req.top_k)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    messages = rag.build_messages(req.question, hits)
    cites = _citations(hits)

    def event_gen():
        # 先把引用推过去，前端可以立刻渲染「正在查阅第 7.1.4 条」
        yield "data: " + json.dumps({"type": "citations", "data": cites}, ensure_ascii=False) + "\n\n"
        try:
            for piece in rag.stream_chat(messages):
                yield "data: " + json.dumps({"type": "delta", "data": piece}, ensure_ascii=False) + "\n\n"
        except Exception as exc:  # 流中途失败也要给前端一个明确的结束信号
            yield "data: " + json.dumps({"type": "error", "data": str(exc)}, ensure_ascii=False) + "\n\n"
        yield "data: " + json.dumps({"type": "done"}, ensure_ascii=False) + "\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")
