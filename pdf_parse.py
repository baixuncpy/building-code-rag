"""
pdf_parse.py —— PDF 解析 + 章节感知切分

建筑规范不是普通文章，它的最小语义单位是「条」（如 3.2.1）。
按固定字数切会把一条拆成两半：前半条没有条号，后半条没有前提，
检索出来谁也看不懂。所以这里按「条」切，并把 章 / 条号 / 页码 存进元数据，
回答时才能回链到原文。

表格是另一个坑。pdfplumber 的 extract_tables() 能把表格还原成二维数组，
但单元格里会有 None、换行、合并单元格残留，这里先清洗再拼成 Markdown 表。
"""

import os
import re

import pdfplumber

# 条号：3.2.1 / 3.2 / 第3.2.1条
_CLAUSE_RE = re.compile(r"^\s*(?:第\s*)?(\d{1,2}(?:\.\d{1,3}){1,3})\s*[条、.．:：]?\s*")
# 章标题：第3章 基本规定
_CHAPTER_RE = re.compile(r"^\s*第\s*([一二三四五六七八九十百零〇\d]{1,6})\s*章\s*(.*)$")
# 规范编号：GB 50011-2010 / JGJ/T 3-2010
_DOCNO_RE = re.compile(r"(?:GB|JGJ|CJJ|DBJ|CECS)\s*/?\s*T?\s*\d+[\d.\-—]*")


def _clean_line(line: str) -> str:
    line = line.replace("\u3000", " ")
    line = re.sub(r"[ \t]+", " ", line)
    return line.strip()


def _table_to_md(table) -> str:
    """把 pdfplumber 的二维表格洗成 Markdown 表格。"""
    rows = []
    for row in table or []:
        cells = [("" if c is None else re.sub(r"\s+", " ", str(c)).strip()) for c in row]
        if not any(cells):
            continue
        rows.append(cells)
    if len(rows) < 2:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    out = ["| " + " | ".join(rows[0]) + " |",
           "| " + " | ".join(["---"] * width) + " |"]
    for r in rows[1:]:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def _split_long(text: str, max_chars: int) -> list:
    """超长条款按句末标点切开，再按 max_chars 合并。"""
    if len(text) <= max_chars:
        return [text]
    parts = re.split(r"(?<=[。；;])", text)
    out, buf = [], ""
    for part in parts:
        if not part:
            continue
        if len(buf) + len(part) <= max_chars:
            buf += part
        else:
            if buf:
                out.append(buf)
            buf = part
    if buf:
        out.append(buf)
    return out


def parse_pdf(path: str, max_chars: int = 500, min_chars: int = 60) -> list:
    """解析一个 PDF，返回 chunk 列表。

    每个 chunk 是 dict：
        {doc, docno, chapter, clause, page, kind, text}
        kind = "clause"（条文） 或 "table"（表格）
    """
    doc = os.path.basename(path)
    chunks = []
    state = {"chapter": "", "clause": "", "page": 0, "lines": []}
    docno = ""

    def flush():
        if not state["lines"]:
            return
        text = "\n".join(state["lines"]).strip()
        state["lines"] = []
        if text:
            chunks.append({
                "doc": doc,
                "docno": docno,
                "chapter": state["chapter"],
                "clause": state["clause"],
                "page": state["page"],
                "kind": "clause",
                "text": text,
            })

    with pdfplumber.open(path) as pdf:
        for pno, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            for raw in text.splitlines():
                line = _clean_line(raw)
                if not line:
                    continue
                if not docno:
                    m = _DOCNO_RE.search(line)
                    if m:
                        docno = m.group(0)

                m_ch = _CHAPTER_RE.match(line)
                if m_ch:
                    flush()
                    state["chapter"] = f"第{m_ch.group(1)}章 {m_ch.group(2)}".strip()
                    state["clause"] = ""
                    continue

                m_cl = _CLAUSE_RE.match(line)
                if m_cl and len(line) > m_cl.end() + 1:
                    flush()
                    state["clause"] = m_cl.group(1)
                    state["page"] = pno
                    state["lines"] = [line[m_cl.end():]]
                    continue

                if not state["lines"]:
                    state["page"] = pno
                state["lines"].append(line)

            # 表格单独成块，正文里保留「见表 X」，检索表时能对上
            for table in page.extract_tables() or []:
                md = _table_to_md(table)
                if md:
                    chunks.append({
                        "doc": doc,
                        "docno": docno,
                        "chapter": state["chapter"],
                        "clause": state["clause"],
                        "page": pno,
                        "kind": "table",
                        "text": md,
                    })

        flush()

    # 超长块切开、过短块并入上一条，保证每块语义完整又不臃肿
    expanded = []
    for c in chunks:
        if c["kind"] == "table":
            expanded.append(c)
            continue
        parts = _split_long(c["text"], max_chars)
        for i, part in enumerate(parts):
            item = dict(c)
            item["text"] = part
            if len(parts) > 1:
                item["clause"] = c["clause"] + (f"（续{i + 1}）" if i else "")
            expanded.append(item)

    merged = []
    for c in expanded:
        same_doc = merged and merged[-1]["doc"] == c["doc"] and merged[-1]["page"] == c["page"]
        if (same_doc and c["kind"] == "clause" and merged[-1]["kind"] == "clause"
                and len(c["text"]) < min_chars):
            merged[-1]["text"] += "\n" + c["text"]
        else:
            merged.append(c)
    return merged


if __name__ == "__main__":
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else os.path.join("docs", "sample.pdf")
    result = parse_pdf(target)
    print(f"共解析出 {len(result)} 个 chunk")
    for item in result[:5]:
        print("-" * 60)
        print(item["doc"], item["clause"], item["kind"], f"第{item['page']}页")
        print(item["text"][:200])
