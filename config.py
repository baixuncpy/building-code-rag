"""
config.py —— 全部配置集中在这里，从 .env / 环境变量读取。

原则：代码里不出现任何密钥，换模型只改 .env，不动代码。
"""

import os

from dotenv import load_dotenv

# 读取项目根目录下的 .env（文件不存在也不会报错）
load_dotenv()


def _bridge_streamlit_secrets() -> None:
    """部署到 Streamlit Community Cloud 时，密钥填在它的 Secrets 面板里，
    不会自动变成环境变量，这里把它们搬进来（本地没有 secrets 就静默跳过）。"""
    try:
        import streamlit as st  # 只有跑在 Streamlit 里才有
        for key, value in st.secrets.items():
            os.environ.setdefault(key, str(value))
    except Exception:
        pass


_bridge_streamlit_secrets()


def _get(key: str, default: str = "") -> str:
    value = os.getenv(key)
    if value is None or not value.strip():
        return default
    return value.strip()


# ---------------------------------------------------------------------------
# 对话模型：任何 OpenAI 兼容接口都能用
#   DeepSeek   https://api.deepseek.com/v1                        deepseek-chat
#   阿里百炼    https://dashscope.aliyuncs.com/compatible-mode/v1  qwen-plus
#   硅基流动    https://api.siliconflow.cn/v1                      Qwen/Qwen2.5-7B-Instruct
# ---------------------------------------------------------------------------
LLM_BASE_URL = _get("LLM_BASE_URL", "https://api.deepseek.com/v1")
LLM_API_KEY = _get("LLM_API_KEY")
LLM_MODEL = _get("LLM_MODEL", "deepseek-chat")
LLM_TEMPERATURE = float(_get("LLM_TEMPERATURE", "0.2"))
LLM_MAX_TOKENS = int(_get("LLM_MAX_TOKENS", "1024"))

# ---------------------------------------------------------------------------
# 向量模型：OpenAI 兼容的 /v1/embeddings 接口
# ---------------------------------------------------------------------------
EMBED_BASE_URL = _get("EMBED_BASE_URL", "https://api.siliconflow.cn/v1")
EMBED_API_KEY = _get("EMBED_API_KEY") or LLM_API_KEY
EMBED_MODEL = _get("EMBED_MODEL", "BAAI/bge-m3")

# 没有向量 Key 时把这里设成 false：检索退化为纯 BM25，仍然能问答，只是召回差一点。
# 适用情况：手上只有对话模型的 Key（比如 DeepSeek，它没有 /v1/embeddings 接口）。
EMBED_ENABLED = _get("EMBED_ENABLED", "true").lower() in ("1", "true", "yes", "on")

# ---------------------------------------------------------------------------
# 重排模型：可选，不配也能跑（只是效果差一点）
# ---------------------------------------------------------------------------
RERANK_ENABLED = _get("RERANK_ENABLED", "false").lower() in ("1", "true", "yes", "on")
RERANK_BASE_URL = _get("RERANK_BASE_URL", "https://api.siliconflow.cn/v1")
RERANK_API_KEY = _get("RERANK_API_KEY") or EMBED_API_KEY
RERANK_MODEL = _get("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")

# ---------------------------------------------------------------------------
# 检索参数：调效果先动这里，不用改代码
# ---------------------------------------------------------------------------
TOP_K_DENSE = int(_get("TOP_K_DENSE", "20"))    # 向量召回多少条
TOP_K_SPARSE = int(_get("TOP_K_SPARSE", "20"))  # BM25 召回多少条
TOP_K_FINAL = int(_get("TOP_K_FINAL", "6"))     # 最终送给大模型多少条
RRF_K = int(_get("RRF_K", "60"))                # 倒数排名融合常数，一般不用改
MAX_CHUNK_CHARS = int(_get("MAX_CHUNK_CHARS", "500"))
MIN_CHUNK_CHARS = int(_get("MIN_CHUNK_CHARS", "60"))

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(BASE_DIR, "docs")
DATA_DIR = os.path.join(BASE_DIR, "data")
INDEX_DIR = os.path.join(DATA_DIR, "index")
