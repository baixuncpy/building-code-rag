# 服务镜像：只跑 HTTP 接口（Streamlit 那套界面不在这个镜像里）
FROM python:3.12-slim

WORKDIR /app

# 先装依赖，代码改动时能复用这一层缓存
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8000

# 单个 worker：索引只在进程内建一次，多 worker 会各建一份、互相覆盖
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
