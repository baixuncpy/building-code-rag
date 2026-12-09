"""
store.py —— 索引构建 + 混合检索

为什么不用 Chroma / Milvus 起步？
  这个 Demo 的规模是几百到几千条，用 numpy 算余弦相似度是毫秒级，
  少一个服务就少一个部署失败点。等数据量上来，把 Corpus.search() 里的
  向量部分换成 Milvus / Chroma 的查询即可，上层代码不用动。

混合检索 = 向量（懂语义）+ BM25（懂原词），用 RRF 融合两路排名。
两路都召回的条目，分数天然更高——这就是「混合」比单路稳的原因。
"""

import json
import os
import re
import time

import numpy as np
from rank_bm25 import BM25Okapi

import config as cfg
from embed_api import embed_texts, rerank, APIError

_CACHE = None


def tokenize(text: str) -> list:
    """中英混排的轻量分词：英文按词，中文按相邻二字切片。

    不引入 jieba 是为了少一个依赖；对「耐火极限」这类术语，
    二字切片已经能命中，够 BM25 用。
    """
    text = text.lower()
    tokens = re.findall(r"[a-z0-9]+", text)
    zh = re.findall(r"[\u4e00-\u9fff]", text)
    tokens += [zh[i] + zh[i + 1] for i in range(len(zh) - 1)]
    return tokens


def _rrf(rank_lists: list, k: int = 60) -> list:
    """倒数排名融合（Reciprocal Rank Fusion）。

    只看「谁排第几」，不看原始分数，所以向量分和 BM25 分不用也不该归一化。
    """
    scores = {}
    for ranking in rank_lists:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda item: -item[1])


def _docs_signature(docs_dir: str = None) -> dict:
    """docs/ 下每个 PDF 的「文件名 → 字节数」。

    索引里存一份，启动时比对：文档换过了就重建，否则会拿旧条文回答新文件的问题。
    """
    docs_dir = docs_dir or cfg.DOCS_DIR
    sig = {}
    if os.path.isdir(docs_dir):
        for name in sorted(os.listdir(docs_dir)):
            if name.lower().endswith(".pdf"):
                try:
                    sig[name] = os.path.getsize(os.path.join(docs_dir, name))
                except OSError:
                    continue
    return sig


class Corpus:
    """一条索引：chunks 原文 + 向量矩阵 + BM25 统计量。"""

    def __init__(self, chunks: list, vectors=None):
        self.chunks = chunks
        if vectors is None or not cfg.EMBED_ENABLED:
            # 没有向量也能检索：退化成纯 BM25（关键词匹配）
            self.vectors = None
        else:
            vec = np.asarray(vectors, dtype="float32")
            norm = np.linalg.norm(vec, axis=1, keepdims=True) + 1e-9
            self.vectors = vec / norm
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

    # ---------------- 保存 / 读取 ----------------
    def save(self, directory: str = None):
        directory = directory or cfg.INDEX_DIR
        os.makedirs(directory, exist_ok=True)
        if self.vectors is not None:
            np.save(os.path.join(directory, "vectors.npy"), self.vectors)
        with open(os.path.join(directory, "chunks.json"), "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False, indent=1)
        manifest = {
            "docs": _docs_signature(),
            "chunks": len(self.chunks),
            "embed_model": cfg.EMBED_MODEL if self.vectors is not None else None,
            "saved_at": int(time.time()),
        }
        with open(os.path.join(directory, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, directory: str = None):
        directory = directory or cfg.INDEX_DIR
        vpath = os.path.join(directory, "vectors.npy")
        cpath = os.path.join(directory, "chunks.json")
        mpath = os.path.join(directory, "manifest.json")
        if not os.path.exists(cpath) or not os.path.exists(mpath):
            return None
        with open(mpath, encoding="utf-8") as f:
            manifest = json.load(f)
        # 文档换过 / 换了向量模型 → 旧索引不能再用
        if manifest.get("docs") != _docs_signature():
            return None
        if cfg.EMBED_ENABLED and manifest.get("embed_model") not in (None, cfg.EMBED_MODEL):
            return None
        with open(cpath, encoding="utf-8") as f:
            chunks = json.load(f)
        vectors = np.load(vpath) if os.path.exists(vpath) else None
        if vectors is None and cfg.EMBED_ENABLED:
            return None  # 旧索引是纯 BM25 建的，配置已要求向量 → 让上层重建
        return cls(chunks, vectors)

    # ---------------- 检索 ----------------
    def search(self, query: str, top_k: int = None, use_dense: bool = True,
               use_rerank: bool = True) -> list:
        top_k = top_k or cfg.TOP_K_FINAL

        dense_scores, dense_rank = None, []
        if self.vectors is not None and use_dense:
            try:
                qvec = np.asarray(embed_texts([query])[0], dtype="float32")
                qvec = qvec / (np.linalg.norm(qvec) + 1e-9)
                dense_scores = self.vectors @ qvec
                dense_rank = np.argsort(-dense_scores)[: cfg.TOP_K_DENSE]
            except APIError:
                # 向量接口挂了不该让整个问答失败，退回纯 BM25
                dense_scores, dense_rank = None, []

        bm25_scores = self.bm25.get_scores(tokenize(query))
        sparse_rank = np.argsort(-bm25_scores)[: cfg.TOP_K_SPARSE]

        rank_lists = [r for r in (dense_rank.tolist() if len(dense_rank) else [], sparse_rank.tolist()) if r]
        fused = _rrf(rank_lists, cfg.RRF_K)
        pool = fused[: max(top_k * 4, 20)]
        pool_idx = [int(i) for i, _ in pool]
        pool_rrf = [float(s) for _, s in pool]

        if use_rerank and cfg.RERANK_ENABLED and len(pool_idx) > top_k:
            docs = [self.chunks[i]["text"] for i in pool_idx]
            try:
                picked = [(pool_idx[local], score) for local, score in rerank(query, docs, top_k)]
            except APIError:
                picked = list(zip(pool_idx, pool_rrf))[:top_k]
        else:
            picked = list(zip(pool_idx, pool_rrf))[:top_k]

        hits = []
        for idx, score in picked:
            hits.append({
                "chunk": self.chunks[idx],
                "score": float(score),
                "dense": float(dense_scores[idx]) if dense_scores is not None else 0.0,
                "bm25": float(bm25_scores[idx]),
            })
        return hits

    def stats(self) -> dict:
        docs = {c["doc"] for c in self.chunks}
        return {
            "docs": len(docs),
            "chunks": len(self.chunks),
            "dim": int(self.vectors.shape[1]) if self.vectors is not None else 0,
            "mode": "混合检索" if self.vectors is not None else "BM25 关键词检索",
        }


def get_corpus():
    """进程内缓存，避免每次问问题都从磁盘读一遍索引。"""
    global _CACHE
    if _CACHE is None:
        _CACHE = Corpus.load()
    return _CACHE


def reload_corpus():
    global _CACHE
    _CACHE = Corpus.load()
    return _CACHE


def build_from_docs(docs_dir: str = None) -> tuple:
    """解析 docs/ 下全部 PDF → 向量化 → 存档。返回 (成功?, 提示语)。"""
    from pdf_parse import parse_pdf

    docs_dir = docs_dir or cfg.DOCS_DIR
    if not os.path.isdir(docs_dir):
        return False, f"目录不存在：{docs_dir}"

    pdfs = sorted(f for f in os.listdir(docs_dir) if f.lower().endswith(".pdf"))
    if not pdfs:
        return False, f"{docs_dir} 里没有 PDF 文件"

    all_chunks, failed = [], []
    for name in pdfs:
        try:
            chunks = parse_pdf(os.path.join(docs_dir, name),
                               cfg.MAX_CHUNK_CHARS, cfg.MIN_CHUNK_CHARS)
            all_chunks.extend(chunks)
        except Exception as exc:  # 单个文件坏了不该拖垮整个索引
            failed.append(f"{name}: {exc}")

    if not all_chunks:
        return False, "没有解析出任何内容，检查 PDF 是否为扫描件（扫描件需要 OCR）"

    vectors = None
    if cfg.EMBED_ENABLED:
        try:
            vectors = embed_texts([c["text"] for c in all_chunks])
        except APIError as exc:
            return False, f"向量化失败（检查 EMBED_API_KEY / EMBED_BASE_URL，或把 EMBED_ENABLED 设为 false）：{exc}"
    corpus = Corpus(all_chunks, vectors)
    corpus.save()

    global _CACHE
    _CACHE = corpus

    msg = f"索引完成：{len(pdfs)} 份文件、{len(all_chunks)} 个条目"
    if vectors is None:
        msg += "（纯 BM25 检索）"
    if failed:
        msg += f"；{len(failed)} 份失败：" + "；".join(failed)
    return True, msg
