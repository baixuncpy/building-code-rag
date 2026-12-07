"""
embed_api.py —— 向量化 / 重排，全部走 HTTP 接口。

为什么不用本地模型？
  本地跑 BGE 需要 torch + 约 1GB 模型文件，1 核 2G 的免费云主机根本装不下，
  部署这一步就会卡住。改成调 API 之后，整个应用只有几百 KB 代码，
  任何免费空间都能跑起来。
"""

import time

import requests

import config as cfg


class APIError(RuntimeError):
    """接口调用失败，带上人话提示，方便在界面上直接显示。"""


def _post(url: str, payload: dict, api_key: str, timeout: int = 60, retries: int = 3):
    last = ""
    for attempt in range(retries):
        try:
            resp = requests.post(
                url,
                json=payload,
                timeout=timeout,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
            )
            if resp.status_code == 200:
                return resp.json()
            last = f"HTTP {resp.status_code} {resp.text[:200]}"
        except requests.RequestException as exc:
            last = str(exc)
        time.sleep(1.5 * (attempt + 1))
    raise APIError(f"调用 {url} 失败：{last}")


def embed_texts(texts: list, batch_size: int = 32) -> list:
    """把一批文本转成向量，返回 list[list[float]]。"""
    if not cfg.EMBED_API_KEY:
        raise APIError("EMBED_API_KEY 为空：请在 .env 里填写向量模型的密钥")
    vectors = []
    url = f"{cfg.EMBED_BASE_URL.rstrip('/')}/embeddings"
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        data = _post(url, {"model": cfg.EMBED_MODEL, "input": batch}, cfg.EMBED_API_KEY)
        items = sorted(data.get("data", []), key=lambda x: x.get("index", 0))
        if len(items) != len(batch):
            raise APIError(f"向量条数不一致：发出 {len(batch)} 条，返回 {len(items)} 条")
        vectors.extend(item["embedding"] for item in items)
    return vectors


def rerank(query: str, documents: list, top_n: int) -> list:
    """调用重排模型，返回 [(原始下标, 分数), ...]，按分数降序。"""
    if not cfg.RERANK_ENABLED:
        return [(i, 0.0) for i in range(len(documents))]

    data = _post(
        f"{cfg.RERANK_BASE_URL.rstrip('/')}/rerank",
        {
            "model": cfg.RERANK_MODEL,
            "query": query,
            "documents": documents,
            "top_n": top_n,
        },
        cfg.RERANK_API_KEY,
    )
    results = data.get("results") or data.get("data") or []
    out = []
    for item in results:
        idx = item.get("index")
        score = item.get("relevance_score", item.get("score", 0.0))
        if idx is not None:
            out.append((int(idx), float(score)))
    out.sort(key=lambda x: -x[1])
    return out
