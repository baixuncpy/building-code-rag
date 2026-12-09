"""
eval.py —— 自动评测「条款级命中率」

这是简历上「61% → 86%」那个数字的出处。没有这个脚本，任何百分比都只能靠嘴说；
有了它，你可以当着面试官的面跑一遍。

做法：
  questions.jsonl 每行一个问题 + 标准条款号（人工标注的正确答案）。
  对每条问题检索 top-k 条，只要命中了标准条款号就算这条答对。
  命中率 = 命中条数 / 总题数。

用法：
  python eval.py                                  # 用 eval/questions.jsonl
  python eval.py --file eval/my.jsonl --top-k 6   # 换文件 / 改 k
  python eval.py --compare                        # 同时测「只用向量」和「混合+重排」
"""

import argparse
import json
import os
import sys

import numpy as np

import config as cfg
from store import Corpus, get_corpus


def load_questions(path: str) -> list:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def normalize(clause: str) -> str:
    """3.2.1 / 第3.2.1条 / 3.2.1（续2） 统一成 3.2.1，避免格式差异误判。"""
    if not clause:
        return ""
    clause = clause.replace("第", "").replace("条", "")
    clause = clause.split("（")[0]
    return clause.strip()


def hit_at_k(corpus: Corpus, rows: list, top_k: int, **search_kw) -> tuple:
    ok = 0
    details = []
    for row in rows:
        question = row["question"]
        expect = normalize(row.get("expect_clause", ""))
        hits = corpus.search(question, top_k=top_k, **search_kw)
        got = [normalize(h["chunk"].get("clause", "")) for h in hits]
        hit = bool(expect) and any(g == expect for g in got)
        ok += 1 if hit else 0
        details.append({
            "question": question,
            "expect": expect,
            "got": got[:top_k],
            "hit": hit,
        })
    return ok / max(len(rows), 1), details


def main():
    parser = argparse.ArgumentParser(description="评测条款级命中率")
    parser.add_argument("--file", default=os.path.join("eval", "questions.jsonl"))
    parser.add_argument("--top-k", type=int, default=cfg.TOP_K_FINAL)
    parser.add_argument("--out", default=os.path.join("eval", "result.csv"))
    parser.add_argument("--compare", action="store_true",
                        help="同时测三档：纯 BM25 / 混合检索 / 混合+重排")
    args = parser.parse_args()

    if not os.path.exists(args.file):
        print(f"找不到题目文件：{args.file}")
        return 1

    corpus = get_corpus()
    if corpus is None:
        print("索引不存在，请先运行 python ingest.py")
        return 1

    rows = load_questions(args.file)
    if not rows:
        print("题目文件是空的")
        return 1

    print(f"题目数：{len(rows)}　top_k：{args.top_k}　模型：{cfg.EMBED_MODEL}")

    if args.compare:
        stages = [
            ("纯 BM25（关键词）", {"use_dense": False, "use_rerank": False}),
            ("混合检索（向量+BM25 RRF）", {"use_dense": True, "use_rerank": False}),
            ("混合 + 重排（默认）", {"use_dense": True, "use_rerank": True}),
        ]
        print("\n%-28s %s" % ("配置", "条款级命中率"))
        print("-" * 52)
        for name, kw in stages:
            rate, details = hit_at_k(corpus, rows, args.top_k, **kw)
            print("%-28s %.1f%%（%d/%d）" % (
                name, rate * 100, sum(d["hit"] for d in details), len(details)))
            bad = [d for d in details if not d["hit"]]
            for d in bad[:5]:
                print(f"   ✗ {d['question'][:34]}　期望 {d['expect']}，实际 {d['got']}")
        return 0

    rate, details = hit_at_k(corpus, rows, args.top_k)
    print(f"条款级命中率：{rate * 100:.1f}%（{sum(d['hit'] for d in details)}/{len(details)}）")

    bad = [d for d in details if not d["hit"]]
    if bad:
        print(f"\n未命中 {len(bad)} 条，这些就是下一步要优化的目标：")
        for d in bad[:20]:
            print(f"  ✗ {d['question'][:40]}　期望 {d['expect']}，实际召回 {d['got']}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8-sig") as f:
        f.write("question,expected,retrieved,hit\n")
        for d in details:
            f.write('"%s","%s","%s",%s\n' % (
                d["question"].replace('"', "'"),
                d["expect"],
                "|".join(d["got"]),
                "1" if d["hit"] else "0",
            ))
    print(f"\n明细已写入：{args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
