"""
rag.py —— 检索 + 拼 Prompt + 流式生成

生成的约束只有一条最重要：**只许用资料，不许用记忆**。
建筑规范里数字错一位就是安全事故，模型"凭印象补全"比答不出来危险得多。
所以 System Prompt 里明确要求：没有资料就说没有，并且每条结论都要带 [n] 引用。
"""

import json

import requests

import config as cfg
from store import get_corpus

SYSTEM_PROMPT = """你是建筑规范问答助手。请严格遵守以下规则：

1. 只依据下面「参考资料」回答，不得使用资料之外的知识，也不要推测和补全。
2. 每条结论后面标注来源编号，格式如 [1]、[2]。没有资料支撑时直接说“资料中没有相关规定”，不要编造。
3. 涉及数字（宽度、高度、面积、耐火极限、间距等）必须逐字对照原文，不得改写单位，不得四舍五入。
4. 回答结构：先给结论 → 再摘录依据原文 → 最后一句注意事项。
5. 用中文回答，控制在 300 字以内。

参考资料：
{context}
"""


def retrieve(question: str, top_k: int = None) -> list:
    corpus = get_corpus()
    if corpus is None:
        raise RuntimeError("索引不存在：请先把 PDF 放进 docs/，再运行 python ingest.py")
    return corpus.search(question, top_k=top_k)


def _cite_head(chunk: dict) -> str:
    head = f"《{chunk.get('doc', '未知文件')}》"
    if chunk.get("clause"):
        head += f" 第 {chunk['clause']} 条"
    if chunk.get("chapter"):
        head += f"（{chunk['chapter']}）"
    if chunk.get("page"):
        head += f" 第 {chunk['page']} 页"
    return head


def build_messages(question: str, hits: list, history: list = None) -> list:
    blocks = []
    for i, hit in enumerate(hits, 1):
        blocks.append(f"[{i}] {_cite_head(hit['chunk'])}\n{hit['chunk']['text']}")
    context = "\n\n".join(blocks) if blocks else "（无可用资料）"

    messages = [{"role": "system", "content": SYSTEM_PROMPT.format(context=context)}]
    for turn in (history or [])[-4:]:  # 只带最近两轮，控制 token 成本
        if turn.get("role") in ("user", "assistant") and turn.get("content"):
            messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": question})
    return messages


def stream_chat(messages: list):
    """调用 /chat/completions 并逐字吐出（SSE）。"""
    if not cfg.LLM_API_KEY:
        raise RuntimeError("LLM_API_KEY 为空：请在 .env 里填写对话模型的密钥")

    url = f"{cfg.LLM_BASE_URL.rstrip('/')}/chat/completions"
    payload = {
        "model": cfg.LLM_MODEL,
        "messages": messages,
        "temperature": cfg.LLM_TEMPERATURE,
        "max_tokens": cfg.LLM_MAX_TOKENS,
        "stream": True,
    }
    headers = {"Authorization": f"Bearer {cfg.LLM_API_KEY}",
               "Content-Type": "application/json"}

    with requests.post(url, json=payload, headers=headers, stream=True, timeout=120) as resp:
        if resp.status_code != 200:
            raise RuntimeError(f"模型接口返回 HTTP {resp.status_code}：{resp.text[:200]}")
        for raw in resp.iter_lines(decode_unicode=True):
            if not raw or not raw.startswith("data:"):
                continue
            data = raw[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            piece = delta.get("content")
            if piece:
                yield piece


def stream_answer(question: str, hits: list, history: list = None):
    yield from stream_chat(build_messages(question, hits, history))
