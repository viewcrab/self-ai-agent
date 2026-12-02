# RAG 知识库（自 learnai 合并）

本文说明从 `learnai/app.py`（Flask）合并进本服务的文档知识库与图片向量搜索。
实现按本仓分层落在：

```
app/api/endpoints/rag.py      # 路由（FastAPI）
app/api/schemas.py            # 请求模型 + 宽松入参解析（parse_top_k 等）
app/services/rag/
├── documents.py              # 文档解析 / 切分 / 写入 / 检索
├── images.py                 # 图片 SQLite 元数据 + 以图搜图 / 文字搜图
├── milvus.py                 # Milvus Lite 客户端 + 三个集合
├── embeddings.py             # 文档向量模型 + CLIP 单例
└── captions.py               # 图片描述（直接调用 DeepSeek 看图）
```

## 与 learnai 的差异

| 项目 | learnai | 本服务 |
| :--- | :--- | :--- |
| 框架 | Flask | FastAPI（与主服务一致） |
| 健康检查 | `GET /health`（文档分块数） | `GET /rag/health`（`/health` 已被 AI 服务占用） |
| 错误响应体 | `{"error": ...}` | 相同（`RagError` 处理器），状态码 400/404/413/500/503 |
| 其余路径 / 请求体 / 响应字段 | — | **完全保持不变**，教程前端可直接复用 |
| 启动时 dHash 回填 | Flask import 时执行 | FastAPI lifespan 启动时执行（失败只记日志） |

## 接口

### 文档知识库

| 方法 | 路径 | 入参 | 说明 |
| :--- | :--- | :--- | :--- |
| POST | `/upload` | multipart：`file`、`replace`（默认 true） | PDF / DOCX / TXT → 512 字符切分 → 向量化写入 `documents` |
| POST | `/search` | JSON：`{"query": "...", "top_k": 5}` | 余弦检索 top_k（1~50） |

`POST /upload` 返回示例：

```json
{"filename":"资料.pdf","file_type":"pdf","chars":1024,"chunks":2,
 "replaced_old_chunks":0,"chunk_size":512,"elapsed_seconds":0.35}
```

`POST /search` 返回示例：

```json
{"query":"向量数据库是什么","top_k":5,
 "hits":[{"score":0.8123,"source":"资料.pdf","file_type":"pdf",
          "chunk_index":0,"text":"..."}]}
```

### 图片知识库

| 方法 | 路径 | 入参 | 说明 |
| :--- | :--- | :--- | :--- |
| POST | `/images` | multipart：`id`、`file`、可选 `width/height/original_size/phash` | 同 id 替换；文件进 `uploaded_images/`，元数据进 SQLite，CLIP 向量进 `image_vectors`，DeepSeek 描述进 `image_captions` |
| POST | `/images/search` | JSON `{"id": "..."}` 或 `?id=` | 按 id 精确查询 |
| POST | `/images/search-by-image` | multipart：`file`（或旧接口的 `hash`/`threshold`）、可选 `top_k`/`min_cosine` | CLIP 以图搜图；`score` 按 0.5 基线归一化 |
| POST | `/images/search-by-text` | JSON：`{"query": "...", "top_k": 10, "min_cosine": 0.3}` | **文字搜描述**：query 与 DeepSeek 描述走同一文本模型，检索 `image_captions` |
| POST | `/images/reindex` | 无 | 重建所有图片的 CLIP 向量 |
| POST | `/images/reindex-captions` | 可选 `?recreate=true` | 用 DeepSeek 看图重新生成所有图片描述；`recreate` 先删除旧描述集合再重建 |
| GET | `/images?limit=20` | `limit`（1~100） | 最近入库图片 |
| GET | `/images/{id}/file` | — | 读取原图（路径允许带 `/`） |

图片记录字段：`id / filename / url / mime / width / height / size / original_size /
phash / caption / created_at`；上传响应额外含 `replaced`、失败时的 `caption_error`。

## 数据文件

默认都落在项目根目录（可用环境变量覆盖）：

| 文件 | 用途 |
| :--- | :--- |
| `milvus_demo.db` | Milvus Lite：`documents` / `image_vectors` / `image_captions` 三个集合 |
| `images.db` | 图片元数据（SQLite） |
| `uploaded_images/` | 图片原文件（uuid 命名） |

从 learnai 平滑迁移：把 `learnai/milvus_demo.db`、`learnai/images.db`、`learnai/uploaded_images/`
复制到本目录即可延续已有数据（或设置 `RAG_DB_PATH` / `RAG_IMAGE_DB` / `RAG_IMAGE_DIR` 指向旧路径）。

⚠️ 迁移旧库的注意点：旧 `image_captions` 集合存的是 CLIP 文本向量（512 维），现在描述向量
改用与 `documents` 相同的文本模型（默认 384 维）——**直接复用旧库会在描述写入 / 检索时提示维度不兼容**。
执行一次 `POST /images/reindex-captions?recreate=true` 即可：先删除旧的 `image_captions` 集合，
再按新维度重建并为所有图片重新生成描述；`documents` 与 `image_vectors`（CLIP 以图搜图）不受影响。

## 依赖与降级

`requirements.txt` 已包含 RAG 依赖（pymilvus / milvus-lite / sentence-transformers /
pypdf / python-docx / Pillow / torch）。图片描述走 DeepSeek 看图（openai SDK，无需本地
视觉模型）。它们全部在函数内
**懒加载**：

- 未安装时服务照常启动，AI 对话与账单识别不受影响；调用 RAG 接口返回 503 + 依赖提示
- 缺失 Pillow 时图片 dHash 计算跳过，不影响其他字段
- 图片描述失败不阻断入库：响应带 `caption_error`，可稍后调 `reindex-captions` 补齐

## 配置

见 `app/config.py` 的 `RAG_*` 段（默认值即 learnai 的原常量），常用项：

- `RAG_CHUNK_SIZE=512` / `RAG_CHUNK_OVERLAP=0`：切分长度 / 重叠
- `RAG_EMBED_MODEL` / `RAG_IMAGE_EMBED_MODEL`：向量模型
- `RAG_IMAGE_MIN_COSINE=0.55`：以图搜图阈值
- `RAG_IMAGE_TEXT_MIN_COSINE=0.3`、`RAG_IMAGE_TEXT_COSINE_BASELINE=0.2`、`RAG_IMAGE_TEXT_COSINE_TOP=0.8`：文字搜描述（文本-文本）的阈值与归一化区间
- `RAG_CAPTION_MODEL`：图片描述模型（默认沿用 `DEEPSEEK_VISION_MODEL`）
- `RAG_CAPTION_TIMEOUT=20`：描述请求超时（秒，不重试）
- `HF_ENDPOINT` / `RAG_HF_ENDPOINT`：Hugging Face 镜像（默认 hf-mirror.com）

## 测试

`tests/test_rag/` 覆盖文本解析 / 切分与端点入参契约（不依赖 Milvus 与向量模型）：

```bash
.venv/Scripts/python -m pytest tests/test_rag -q
```
