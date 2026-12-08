"""
ingest.py —— 命令行建索引

用法：
    python ingest.py              # 解析 docs/ 下所有 PDF
    python ingest.py --docs D:/规范 # 指定别的目录
"""

import argparse
import sys

import config as cfg
from store import build_from_docs


def main():
    # Windows 控制台默认是 GBK，打印 ✅/❌ 会抛 UnicodeEncodeError（索引其实建好了，看起来却像失败）
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

    parser = argparse.ArgumentParser(description="把 docs/ 下的 PDF 建成检索索引")
    parser.add_argument("--docs", default=cfg.DOCS_DIR, help="PDF 所在目录，默认 ./docs")
    args = parser.parse_args()

    print(f"读取目录：{args.docs}")
    ok, msg = build_from_docs(args.docs)
    print(("✅ " if ok else "❌ ") + msg)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
