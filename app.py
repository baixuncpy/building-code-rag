"""
app.py —— Streamlit 网页界面

本地运行：  streamlit run app.py
部署：      推到 GitHub 后，在 Streamlit Community Cloud / 魔搭创空间里指向 app.py
"""

import os

import streamlit as st

import config as cfg
import rag
from store import build_from_docs, get_corpus, reload_corpus

st.set_page_config(page_title="建筑规范智能问答", page_icon="📐", layout="wide")

EXAMPLES = [
    "多层住宅的疏散楼梯最小净宽是多少？",
    "一类高层民用建筑防火分区的最大允许建筑面积是多少？",
    "二级耐火等级柱的耐火极限要求？",
    "地下室顶板作为嵌固部位时，板厚有什么要求？",
]

# ---------------------------------------------------------------------------
# 侧边栏：知识库状态 + 参数
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("📐 建筑规范问答")
    st.caption("检索增强（RAG）· 答案必带条款号")

    corpus = get_corpus()
    if corpus is None:
        has_pdf = os.path.isdir(cfg.DOCS_DIR) and any(
            f.lower().endswith(".pdf") for f in os.listdir(cfg.DOCS_DIR))
        if has_pdf:
            # 线上第一次打开时自动建索引：访客不用先跑命令行
            with st.spinner("首次启动，正在为 docs/ 下的文件建立索引……"):
                ok, msg = build_from_docs()
            (st.success if ok else st.error)(msg)
            corpus = reload_corpus() if ok else None
        else:
            st.error("还没有索引。请把 PDF 放进 docs/，然后运行 `python ingest.py`。")
    if corpus is not None:
        info = corpus.stats()
        st.success(f"知识库：{info['docs']} 份规范 / {info['chunks']} 个条目")

    top_k = st.slider("送给模型的条款数", min_value=3, max_value=12, value=cfg.TOP_K_FINAL)
    show_debug = st.toggle("显示检索细节", value=False)

    if st.button("重建索引", use_container_width=True):
        with st.spinner("解析 docs/ 下的 PDF 并建立索引……"):
            ok, msg = build_from_docs()
        (st.success if ok else st.error)(msg)
        reload_corpus()
        st.rerun()

    st.divider()
    st.caption(f"对话模型：{cfg.LLM_MODEL}")
    st.caption(f"向量模型：{cfg.EMBED_MODEL}")
    st.caption(f"重排：{'开' if cfg.RERANK_ENABLED else '关'}")

# ---------------------------------------------------------------------------
# 主区域：对话
# ---------------------------------------------------------------------------
st.title("建筑规范智能问答")
st.caption("示例问题：" + " ｜ ".join(EXAMPLES[:2]))

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("hits"):
            with st.expander(f"引用条款（{len(message['hits'])} 条）"):
                for i, hit in enumerate(message["hits"], 1):
                    chunk = hit["chunk"]
                    st.markdown(
                        f"**[{i}]** {rag._cite_head(chunk)}　"
                        f"<span style='color:#888'>融合分 {hit['score']:.3f}</span>",
                        unsafe_allow_html=True,
                    )
                    st.caption(chunk["text"][:300] + ("…" if len(chunk["text"]) > 300 else ""))

question = st.chat_input("输入你的问题，例如：疏散楼梯的最小净宽是多少？")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            hits = rag.retrieve(question, top_k=top_k)
            if show_debug:
                st.caption("检索命中：" + "、".join(
                    f"{h['chunk'].get('clause') or h['chunk']['doc']}" for h in hits))

            placeholder = st.empty()
            answer = ""
            for piece in rag.stream_answer(question, hits, st.session_state.messages[:-1]):
                answer += piece
                placeholder.markdown(answer + "▌")
            placeholder.markdown(answer)

            if hits:
                with st.expander(f"引用条款（{len(hits)} 条）"):
                    for i, hit in enumerate(hits, 1):
                        chunk = hit["chunk"]
                        st.markdown(
                            f"**[{i}]** {rag._cite_head(chunk)}　"
                            f"<span style='color:#888'>融合分 {hit['score']:.3f}　"
                            f"向量 {hit['dense']:.3f}　BM25 {hit['bm25']:.2f}</span>",
                            unsafe_allow_html=True,
                        )
                        st.caption(chunk["text"][:300] + ("…" if len(chunk["text"]) > 300 else ""))

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "hits": hits})

        except Exception as exc:
            st.error(f"出错了：{exc}")
            st.info("常见原因：① .env 里没填 API Key；② 还没建立索引；③ 网络连不上模型接口。")
