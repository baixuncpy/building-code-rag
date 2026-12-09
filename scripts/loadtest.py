"""
scripts/loadtest.py —— 并发压测：测真实 P95 延迟

为什么要 P95 而不是平均值：
  平均 1.8s 可能是「9 次 1.2s + 1 次 7s」拉出来的。用户骂的永远是那一次 7s，
  P95 就是「100 次里最慢那 5 次的门槛」，比平均值诚实。

用法：
    # 先起服务：uvicorn api:app --port 8000
    python scripts/loadtest.py --n 20 --concurrency 10
    python scripts/loadtest.py --n 20 --concurrency 10 --question "多层住宅的疏散楼梯最小净宽是多少"

注意：每一次请求都会真的调用一次对话模型，会产生 token 费用。
"""

import argparse
import statistics
import sys
import threading
import time

import requests

QUESTIONS = [
    "多层住宅的疏散楼梯最小净宽是多少",
    "一类高层民用建筑防火分区的最大允许建筑面积是多少",
    "电动车充电位和停车位怎么配比",
    "消防设施多久检查一次",
]


def one_request(url: str, question: str, out: list, lock: threading.Lock, stream: bool = False):
    """一次请求。

    stream=False：等完整回答，测「完整回答延迟」。
    stream=True ：数到第一个字就停，测「首字延迟（TTFT）」——用户实际感知的快慢。
    """
    t0 = time.perf_counter()
    try:
        if stream:
            with requests.post(f"{url}/ask/stream", json={"question": question},
                               timeout=180, stream=True) as resp:
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code}")
                ttft = None
                for raw in resp.iter_lines(decode_unicode=True):
                    if raw and '"type": "delta"' in raw:
                        ttft = time.perf_counter() - t0
                        break
                cost = time.perf_counter() - t0
                with lock:
                    out.append({"ok": ttft is not None, "latency": ttft or cost,
                                "answer_len": 1, "status": resp.status_code})
                return
        resp = requests.post(f"{url}/ask", json={"question": question}, timeout=180)
        cost = time.perf_counter() - t0
        ok = resp.status_code == 200
        text = resp.json().get("answer", "") if ok else resp.text[:120]
        with lock:
            out.append({"ok": ok, "latency": cost, "answer_len": len(text), "status": resp.status_code})
    except Exception as exc:  # 网络错误也要记成一次失败，否则会低估失败率
        cost = time.perf_counter() - t0
        with lock:
            out.append({"ok": False, "latency": cost, "answer_len": 0, "err": str(exc)[:120]})


def pct(values: list, p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, int(round((p / 100.0) * len(ordered) + 0.5)) - 1))
    return ordered[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=20, help="总请求数")
    ap.add_argument("--concurrency", type=int, default=10, help="并发数")
    ap.add_argument("--question", default=None, help="固定问题（默认轮换 4 个问题）")
    ap.add_argument("--stream", action="store_true", help="用 /ask/stream 测首字延迟（TTFT）")
    args = ap.parse_args()

    try:
        health = requests.get(f"{args.url}/healthz", timeout=10)
        health.raise_for_status()
    except Exception as exc:
        print(f"服务没起来或不可达：{exc}")
        return 2

    stats = requests.get(f"{args.url}/stats", timeout=30).json()
    print(f"索引：{stats.get('docs')} 份 / {stats.get('chunks')} 条；模式：{stats.get('mode')}；模型：{stats.get('llm_model')}")
    print(f"开始：{args.n} 个请求，并发 {args.concurrency}\n")

    results, lock = [], threading.Lock()
    t_start = time.perf_counter()
    idx = 0
    while idx < args.n:
        batch = []
        for _ in range(min(args.concurrency, args.n - idx)):
            q = args.question or QUESTIONS[idx % len(QUESTIONS)]
            t = threading.Thread(target=one_request, args=(args.url, q, results, lock, args.stream))
            t.start()
            batch.append(t)
            idx += 1
        for t in batch:
            t.join()
    wall = time.perf_counter() - t_start

    oks = [r for r in results if r["ok"]]
    lat = [r["latency"] for r in oks]
    fail = len(results) - len(oks)

    print("=" * 46)
    print(f"总数 {len(results)}   成功 {len(oks)}   失败 {fail}   总耗时 {wall:.1f}s")
    if lat:
        print(f"平均 {statistics.mean(lat):.2f}s   P50 {pct(lat,50):.2f}s   "
              f"P95 {pct(lat,95):.2f}s   最慢 {max(lat):.2f}s")
        print(f"吞吐 ≈ {len(oks)/wall:.2f} 请求/秒")
    print("=" * 46)
    for r in results:
        if not r["ok"]:
            print("失败样例：", r.get("err") or f"HTTP {r.get('status')}")

    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
