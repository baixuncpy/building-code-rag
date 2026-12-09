# 建筑规范智能问答（RAG）

**在线演示：[building-code-rag.streamlit.app](https://building-code-rag.streamlit.app)** ——打开就能提问，不需要注册。
（库里是 3 部公开的消防/建筑规范：GB 55037-2022《建筑防火通用规范》、GB 55036-2022《消防设施通用规范》、
DB41/T 2362-2022《电动自行车停放充电场所消防安全管理规范》，共 517 条切分块。）

面向设计与施工场景的**规范条文查询**工具。输入一个口语化的问题，返回带**条款号引用**的答案，
而不是一段无法核实的 AI 总结。

> 之所以做这个方向：建筑规范的最小语义单位是「条」（如 3.2.1），
> 一条写错就是安全问题。所以本项目的核心目标不是「答得像人」，而是**每个数字都能回链到原文**。

---

## 效果

| 指标 | 数值 | 怎么测的 |
|---|---|---|
| 条款级命中率 | 待填 | `python eval.py`，60 题自建评测集 |
| 表格类问题正确率 | 待填 | 同上，单独分组 |
| 单次问答耗时 | 待填 | 记录 20 次取中位数 |

> 数字留空是有意的：**没实测过就不写**。跑完 `eval.py` 再把真实数字填进来。

---

## 架构

```mermaid
flowchart LR
    A[规范 PDF] --> B["pdfplumber 解析<br/>按条切分 · 表格还原"]
    B --> C[向量化 API]
    B --> E[(BM25 索引)]
    C --> D[(向量索引 .npy)]

    Q[用户提问] --> F["向量召回 Top20<br/>（懂语义）"]
    Q --> G["BM25 召回 Top20<br/>（懂原词）"]
    D --> F
    E --> G
    F --> H[RRF 倒数排名融合]
    G --> H
    H --> I["重排模型（可选）"]
    I --> J["拼 Prompt<br/>每条资料编号 [1][2]"]
    J --> K[大模型流式生成]
    K --> L["带 [n] 引用的答案"]
```

## 三个关键设计

**1. 章节感知切分，而不是固定字数切分**

普通文档按 500 字切没问题，建筑规范不行：一条被切成两半，前半条没有条号，后半条没有前提。
本项目按「条」切分，每条携带 `文档名 / 章 / 条号 / 页码` 四个元数据，回答时可以精确回链。
见 `pdf_parse.py`。

**2. 表格单独成块**

规范里大量关键数据在表格中（防火分区面积、耐火极限），而 PDF 解析后表格结构基本丢失。
用 `pdfplumber.extract_tables()` 拿到二维数组，清洗掉 `None`、多行、合并单元格残留后
转成 Markdown 表格单独建索引——否则「表 5.3.1」永远检索不到。
见 `pdf_parse.py` 的 `_table_to_md()`。

**3. 混合检索 + RRF 融合**

向量检索懂「疏散楼梯」≈「安全出口」，但会漏掉「3.2.1」这种精确编号；
BM25 正好相反。两路各召回 20 条，用倒数排名融合（RRF）合并——
只看排名不看分数，所以两种分数量纲不同也不需要归一化。
见 `store.py` 的 `_rrf()`。

---

## 快速开始

```bash
# 1. 装依赖（建议先建虚拟环境）
pip install -r requirements.txt

# 2. 配置密钥
copy .env.example .env      # Mac/Linux 用 cp
# 打开 .env，填 LLM_API_KEY 和 EMBED_API_KEY

# 3. 放规范 PDF
#    把 PDF 放进 docs/ 目录

# 4. 建索引
python ingest.py

# 5. 启动
streamlit run app.py
```

浏览器打开 `http://localhost:8501` 即可。

### 只想验证代码能不能跑，没有 PDF？

把任意一个 PDF 丢进 `docs/`，`python ingest.py` 能跑通就行。

---

## HTTP 接口（FastAPI + Docker）

Streamlit 那套是给人用的界面；要接进小程序、内部系统或别的 Agent，用这一层：

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
# 交互式文档：http://127.0.0.1:8000/docs
```

| 接口 | 用途 |
|---|---|
| `GET /healthz` | 存活探针（Docker / 负载均衡用） |
| `GET /stats` | 索引规模、检索模式、模型名 |
| `POST /ask` | `{"question": "...", "top_k": 6}` → 回答 + 引用条款 + latency_ms |
| `POST /ask/stream` | 同上，SSE 逐字返回：先推引用、再推正文 |

Docker：

```bash
docker build -t code-rag .
docker run -p 8000:8000 --env-file .env code-rag
```

### 压测（本机实测数字）

```bash
python scripts/loadtest.py --n 20 --concurrency 10           # 完整回答延迟
python scripts/loadtest.py --n 10 --concurrency 10 --stream # 首字延迟 TTFT
```

环境：DeepSeek `deepseek-chat` + 硅基流动 `bge-m3` / `bge-reranker-v2-m3`，517 条索引。

| 场景 | 结果 |
|---|---|
| 10 并发 × 20 次 | 20/20 成功，**P50 4.55s，P95 5.30s**，吞吐 ≈ 2.0 请求/秒 |
| 10 并发首字 | 10/10 成功，P95 **5.53s** |
| 单请求首字 | 3.0s |
| 其中检索段 | **≈1.7s**（query 向量化约 1.1s + 20 条重排约 0.6s） |

**瓶颈在生成，不在检索。** 要提速优先换更快的对话模型或压 `max_tokens`；
去优化检索那 1.7s 收益很小——这也是压测的意义：先量，再改。

---

## 评测

`eval.py` 是简历上那个百分比数字的唯一合法出处。

```bash
# 1. 复制示例题库，改成你自己的 60 题
copy eval\questions.example.jsonl eval\questions.jsonl

# 2. 每题对照规范原文，人工标注正确答案的条款号
#    格式：{"question": "...", "expect_clause": "6.3.2"}

# 3. 跑评测
python eval.py
```

输出：条款级命中率 + 未命中清单（未命中的就是下一步优化的目标）。
`eval/result.csv` 是逐题明细，截图可以直接放简历附件。

> 为什么用「条款级命中率」而不是 BLEU / 相似度？
> 因为这个业务的正确答案是唯一的（就那一条），
> 检索有没有把那条捞出来，是一个非黑即白的判断，人工标注成本低、结论可信。

---

## 部署

推荐 **Streamlit Community Cloud**（免费、连 GitHub 一键部署）：

1. 打开 <https://share.streamlit.io>，用 GitHub 账号登录，点 **Create app**，选 `building-code-rag` 仓库
2. 主文件填 `app.py`，点 **Advanced settings → Secrets**，把 `.env` 的内容粘贴进去（TOML 格式，一行一个 `KEY = "value"`）
3. 点 Deploy，等两分钟，拿到一个 `https://xxx.streamlit.app` 的公网链接

**这个仓库里已经带了三份公开规范的 PDF**（见 `docs/`），所以第一次打开会自动建索引、马上就能提问，
不需要先跑命令行。（`config.py` 会把 Secrets 搬进环境变量，所以线上和本地读的是同一套配置。）

**三个要提前知道的坑：**

- 仓库里的 PDF 是**官方公开渠道发布的文本**，只用于学习与演示；正式使用请以纸质/官方正版为准，也不要再分发。
  要换成你自己的库：把 PDF 放进 `docs/`，在 `.gitignore` 的 PDF 例外区加一行 `!docs/你的文件.pdf`（默认禁止提交 PDF，因为多数规范有版权）。
- 免费实例没有持久磁盘：休眠后重启会**重新建一次索引**，500 多条条文只花几分钱的 embedding 额度。
- 密钥不要写进代码或提交进仓库，只放 Secrets 面板。

**只有一个 Key 也能跑**：如果在 Secrets 里写 `EMBED_ENABLED = "false"`，检索会退化成纯 BM25（关键词匹配）——
问答照常、不需要第二个 Key，只是召回差一点（演示够用）。补上向量 Key 后把它改回 `"true"`，
删掉 `data/index/` 再重启，应用会自动重建混合索引。（DeepSeek 这类对话接口**没有** `/v1/embeddings`，
所以向量 Key 只能另配，硅基流动的免费额度就够。）

**如果 Streamlit 被墙**，备选是魔搭创空间（ModelScope）或 HuggingFace Spaces，代码不用改，只是 Secrets 换成本地环境变量。

---

## 演示库里的三份规范

| 文件 | 名称 | 来源（官方公开发布页） |
| --- | --- | --- |
| `GB55037-2022_建筑防火通用规范.pdf` | GB 55037-2022 建筑防火通用规范 | [河南省消防救援总队 · 法律法规](https://ha.119.gov.cn/2025/04-16/3491624.html) |
| `GB55036-2022_消防设施通用规范.pdf` | GB 55036-2022 消防设施通用规范 | [河南省消防救援总队 · 法律法规](https://ha.119.gov.cn/2025/04-16/3491625.html) |
| `DB41T2362-2022_电动自行车停放充电场所管理规范.pdf` | DB41/T 2362-2022 河南省地方标准 | [河南省消防救援总队 · 法律法规](https://ha.119.gov.cn/2025/04-16/3491626.html) |

解析结果：3 份文件 → **517 个条文块**（按条号切分 + 表格单独成块）。
GB 55037 / GB 55036 是住建部发布的强制性工程建设规范，正文全公开；
DB41/T 2362 是河南省地方标准。三份都只用于学习与演示，最终以官方正版为准。

---

## 目录结构

```
building-code-rag/
├── app.py            # Streamlit 界面
├── rag.py            # 检索 + 拼 Prompt + 流式生成
├── store.py          # 索引构建、向量 + BM25 混合检索、RRF
├── pdf_parse.py      # PDF 解析、章节感知切分、表格还原
├── embed_api.py      # 向量化与重排（走 HTTP，不依赖本地 GPU）
├── ingest.py         # 命令行建索引
├── eval.py           # 条款级命中率评测
├── config.py         # 所有配置，从 .env 读取
├── docs/             # 放规范 PDF（不进仓库）
├── data/index/       # 生成的索引
└── eval/             # 题库与评测结果
```

---

## 已知限制

- **扫描版 PDF 不支持**：需要先 OCR，本项目没做。
- **表格识别依赖 PDF 本身是电子版**；纯图片表格会失败。
- **跨条推理弱**：一条规范引用另一条时，目前不会自动跳转展开。
- **没有多轮上下文记忆**：只带最近两轮对话，防止 token 膨胀。

## 后续计划

- [ ] 接入 OCR，支持扫描版图集
- [ ] 条款引用自动展开（答 3.2.1 时把引用的 3.1.5 一起带出）
- [ ] 用户反馈按钮，把「答得不对」的样本收进评测集
- [ ] 索引换成 Milvus，支持 10 万级条文
