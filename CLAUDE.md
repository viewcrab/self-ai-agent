- - # AI API 架构功能索引

    ## 一、项目定位

    **aiapi** 是独立于 nestjs 的 AI 微服务，接收 nestjs 转发的用户请求，调用 DeepSeek 大模型执行账单统计等智能任务。另含**「记一笔」的图片/语音识别**（拍照走 DeepSeek 看图，语音走腾讯云 ASR + DeepSeek 抽字段，规则解析器负责算日期与补空），密钥也只在这里。
  
    ------
  
    ## 二、请求链路
  
    text

    ```
    前端 → nestjs（JWT鉴权）→ 转发 X-User-* 头 → aiapi:8000
    ```

    

    ------
  
    ## 三、核心模块速查

    ### 0. 目录结构（对齐 `index.md` 分层）

    ```text
    app/
    ├── main.py                 # 纯入口：创建 app，挂载路由，配置中间件
    ├── config.py               # 全局配置 (Settings)
    ├── dependencies.py         # 全局依赖：LLM 单例 get_chat_model()
    ├── core/                   # 日志 / 异常映射 / 内存限流
    ├── api/
    │   ├── deps.py             # API 专用依赖（用户身份 / 权限 / 限流）
    │   ├── schemas.py          # 请求/响应 Pydantic 模型（对话 + 账单识别）
    │   └── endpoints/
    │       ├── chat.py         # POST /aiapi/ai/chat
    │       ├── bill.py         # POST /aiapi/bill/parse-image|parse-voice
    │       ├── rag.py          # POST /upload、/search、/images/*、GET /rag/health
    │       └── system.py       # GET /health
    ├── agent/                  # Agent 核心逻辑（与 API 无关）
    │   ├── graph.py            # LangGraph 状态图接线 + 执行入口
    │   ├── nodes.py            # 节点逻辑 call_model / tools_node / too_many
    │   ├── state.py            # 内部状态 AgentState + MAX_ROUNDS
    │   ├── service.py          # 意图路由 → 工具 → LangGraph
    │   ├── router.py           # 关键字意图识别 + 消息文本抽取
    │   ├── sanitize.py         # Prompt Injection 净化
    │   ├── prompts/            # system prompt 与路由规则文档
    │   └── tools/              # AiTool 接口 / 账单统计工具 / LangChain 适配
    ├── models/                 # 表结构 dataclass（仅类型提示）
    └── services/               # 业务服务层（数据库 + 外部 API）
        ├── billing_repo.py     # MySQL 聚合查询
        ├── bill/               # 账单识别领域（解析 / ASR / 看图 / 编排）
        └── rag/                # RAG 知识库（自 learnai/app.py 合并）
            ├── milvus.py       # Milvus Lite 客户端 + 三个集合
            ├── embeddings.py   # 文档向量模型 + CLIP 单例
            ├── documents.py    # 文档解析 / 切分 / 写入 / 检索
            ├── images.py       # 图片 SQLite 元数据 + 以图搜图 / 文字搜图
            └── captions.py     # 图片描述（直接调用 DeepSeek 看图模型）
    ```

    ### 1. 入口层 (`main.py`)
  
    | 路由                        | 功能                          |
    | :-------------------------- | :---------------------------- |
    | `POST /aiapi/ai/chat`       | 对话主入口（流式响应）        |
    | `POST /aiapi/bill/parse-image`| 账单图片识别 → 预填字段（见 6） |
    | `POST /aiapi/bill/parse-voice`| 记账语音识别 → 预填字段（见 6） |
    | `POST /upload`、`POST /search` | RAG 文档上传 / 检索（见 9）    |
    | `POST /images/*`、`GET /images` | RAG 图片知识库（见 9）        |
    | `GET /rag/health`           | RAG 状态（分块数量 / 模型维度） |
    | `GET /health`               | 健康检查                      |
  
    ### 2. 依赖层 (`api/deps.py` + `dependencies.py`)
  
    **`api/deps.py`** —— API 专用依赖（FastAPI Depends）：
  
    | 函数                  | 功能                                |
    | :-------------------- | :---------------------------------- |
    | `get_current_user`    | 解析转发头 + 校验 `AI_INTERNAL_KEY` |
    | `require_active_user` | 检查用户 `enabled='Y'`              |
    | `rate_limit`          | 每用户 10次/分钟                    |
  
    **`dependencies.py`** —— 全局单例：`get_chat_model()`（DeepSeek 对话模型，懒加载）

    ### 3. 核心基础设施 (`core/`)
  
    | 文件              | 功能                                                     |
    | :---------------- | :------------------------------------------------------- |
    | `exceptions.py`   | `InvalidInternalKeyError`(401)、`UserDisabledError`(403) |
    | `rate_limiter.py` | 内存限流（每分钟10次，5分钟清理）                        |
    | `logger.py`       | 统一日志配置                                             |
  
    ### 4. AI 对话模块 (`agent/` + `api/endpoints/chat.py`)
  
    **① `api/endpoints/chat.py`** — HTTP 控制器
  
    - 空消息 → `"消息不能为空"`
    - 异常尾部 → `"[AI 服务暂时不可用，请稍后重试]"`
  
    **② `agent/service.py`** — 核心服务
  
    - 入口：`stream_chat_auto(messages, user_id)`
    - 路由：`match_tool()` 按注册顺序匹配工具（支持多轮追问回看）
    - 未命中任何工具 → 直接返回"暂不支持该功能"
  
    **③ `agent/sanitize.py`** — Prompt Injection 净化
  
    - `sanitize_user_input()`：伪系统角色前缀 / 越狱短语 / 分隔符注入
    - 对话链路与账单识别链路的待抽取文本共用
  
    **④ `agent/router.py`** — 意图路由
  
    - `is_billing_intent(text)`：关键字匹配（账单/统计/平台/分类/金额/本月每天...）
    - `extract_last_user_text()`：提取最后一条 user 消息
  
    **⑤ `agent/graph.py` + `nodes.py` + `state.py`** — LangGraph 智能体编排
  
    - `graph.py`：`_build_graph()` 接线 + `stream_agent_graph()` 执行入口
    - `nodes.py`：`call_model` → `tools_node` → `END` / 回喂继续（+ `too_many` 轮数上限）
    - `state.py`：`AgentState` 与 `MAX_ROUNDS = 5`
    - `replyText` 直出 → 不让 AI 改写金额/label/图表
  
    **⑥ `api/schemas.py`** — 请求格式
  
    - 兼容 AI SDK v4（`parts` 数组）和 v3（`content` 字符串）
    - 单条消息 ≤ 5000 字符，单次 ≤ 50 条
  
    ### 5. 工具系统 (`agent/tools/`)
  
    **base.py** — 工具抽象接口

    | 方法                     | 功能                                     |
    | :----------------------- | :--------------------------------------- |
    | `is_match(text)`         | 关键字路由                               |
    | `load_system_prompt()`   | 注入 system prompt（日期占位符实时替换） |
    | `build_tool_schema()`    | OpenAI function schema                   |
    | `execute(args, user_id)` | 执行业务逻辑                             |
  
    **billing_stats.py** — 账单统计工具（当前唯一工具）
  
    - 关键字：见 `router.py` 的 `BILLING_KEYWORDS`
    - 维度：`platform` / `billingType` / `month` / `day` / `type`
    - 图表：`bar` / `line` / `pie`
    - 颜色：`color`（整体）、`colors`（分类映射）、`colorRules`（数值区间着色）
    - 时间：`dateRange`（today/thisWeek/thisMonth/thisYear）优先于 `year`+`month`
    - 返回：`replyText`（含 `<<<chart>>>{JSON}<<<end>>>`）+ `chartOption`
  
    **langchain_adapter.py** — 将 `AiTool` 包装为 LangChain `StructuredTool`
  
    ### 6. 账单识别模块 (`services/bill/`)
  
    「记一笔」的拍照 / 语音识别（nestjs 只做代理，详细契约见 `docs/AI_API.md` 第五节）。
  
    | 文件                      | 功能                                                                  |
    | :------------------------ | :-------------------------------------------------------------------- |
    | `api/endpoints/bill.py`   | `POST /aiapi/bill/parse-image` / `parse-voice`（multipart，10/min 限流）|
    | `api/schemas.py`          | `CategoryRef` / `BillParseVo`；`categories`·`now` 的解析与 400 校验     |
    | `services/bill/service.py`| 编排：体积格式校验 → 识别/看图 → 规则补空 → 合并成 VO                  |
    | `services/bill/formats.py`| 图片格式**按字节嗅探**（白名单闸门与 data URL 的 mime 共用一份） |
    | `services/bill/parser.py` | 账单文本解析（TS 版逐条移植）：金额 / 中文数词 / 日期 / 分类 / 收支方向 |
    | `services/bill/keywords.py`| 收入·支出·日期·分类词表（**顺序即优先级**，不要排序、不要去重）        |
    | `services/bill/tencent.py`| 只剩 ASR `SentenceRecognition` 封装 + 错误文案映射（OCR 已不用）  |
    | `services/bill/llm.py`    | DeepSeek：**看图（主解析器）** + 语音抽字段；校验 / 合并                |

    **两条链路主次不同**（改之前先确认自己在改哪一条）：

    - **图片**：`suggest_from_image` 是**主解析器**，腾讯云 OCR 已不用。每张图都必须过模型，没有规则兜底；模型侧无结果就是 502，模型说图里没文字才是 400，缺 key/开关关是 503。格式白名单（JPG/PNG/GIF/WebP）按字节嗅探，**不信请求头**（相册原图 HEIC 会被前端改名成 `.jpg`）
    - **语音**：腾讯云 ASR 转写 → 规则跑一遍 → `suggest_bill_fields` 抽字段 → 模型优先合并。模型整个不可用时由规则给出完整结果
    - `type` 是**三分法**：规则只命中一侧方向词时不让步（挡住小票上「退款说明：7 天无理由」把符号翻了），规则自己承认在猜（冲突/无方向词）才听模型的；`billingTime` **永不用模型的日期**
  
    **四条铁律**：
  
    - `amount` 识别不到时**整个键省略**（不是 `null` 不是 `0`）—— 实现靠 `response_model_exclude_unset=True`，**别换成 `exclude_none`**（会连 `categoryId: null` 一起抹掉）。组装只允许在 `_finish_vo` 一处
    - 错误文案是给用户看的，改动等于 UX 回归；体积/格式上限与 `nestjs-api/src/modules/billing/billing-ai.constants.ts` 必须同步
    - 密钥只在 `.env`（gitignored）：缺 DeepSeek 两条链路都 503，缺腾讯云只让语音 503，**都不影响服务启动**
    - **小票正文不进日志**：看图链路的模型输出就是用户票据全文，只记 `rawLen=`（`_brief` 只给语音链路用）
  
    ### 7. 数据访问层 (`services/billing_repo.py`)
  
    | 函数                        | 功能                                       |
    | :-------------------------- | :----------------------------------------- |
    | `query_billing_stats()`     | 聚合查询（GROUP BY + SUM），走白名单防注入 |
    | `fetch_quick_code_labels()` | 查 `quick_code` 表的 value→label 映射      |
  
    **关键参数**：
  
    - `MAX_GROUPS = 200`（防止结果集过大）
    - `QUERY_TIMEOUT = 5.0` 秒
  
    ### 8. 提示词 (`agent/prompts/`)
  
    **billing_stats.py** — 账单统计 system prompt
  
    - 实时替换：`{CURRENT_YEAR}`、`{CURRENT_MONTH}`、`{TODAY}`、`{CURRENT_YEAR_LAST}`
    - 铁律：label 必须原样使用工具返回值（`allowedLabels` 白名单约束）
    - `replyText` 必须一字不改直接输出
  
    ### 9. RAG 知识库 (`services/rag/`，自 learnai/app.py 合并)
  
    两套能力，都托管在本地 Milvus Lite（`milvus_demo.db`），**重依赖全部懒加载**：
    没装 pymilvus / sentence-transformers / torch 不影响 AI 对话与账单识别启动，
    只让对应接口返回 503。接口路径与 learnai 完全一致（教程前端可直接复用），
    唯一的改名是 `GET /health` → `GET /rag/health`（根路径 /health 已被占用）。
  
    | 能力 | 接口 | 说明 |
    | :--- | :--- | :--- |
    | 文档入库 | `POST /upload` | PDF / DOCX / TXT → 512 字符切分 → 多语言 MiniLM 向量 → `documents` 集合；同名默认先删后插（`replace=false` 保留） |
    | 文档检索 | `POST /search` | 余弦相似度 top_k（1~50），返回 chunk 文本与来源 |
    | 图片入库 | `POST /images` | 绑定用户 id（同 id 替换）；文件存 `uploaded_images/`，元数据进 SQLite `images.db`，CLIP 向量进 `image_vectors`，DeepSeek 描述进 `image_captions` |
    | id 查询 | `POST /images/search` | 精确查询图片记录 |
    | 以图搜图 | `POST /images/search-by-image` | CLIP 向量相似度；score 按 0.5 基线归一化；兼容旧 dHash（hash/threshold） |
    | 文字搜图 | `POST /images/search-by-text` | **检索 DeepSeek 生成的图片描述**（文本 embedding，与 documents 同模型）；0.2→0%、0.8→100%，默认丢弃 <0.3 的命中 |
    | 重建 | `POST /images/reindex`、`/images/reindex-captions` | 重建 CLIP 向量 / 用 DeepSeek 重新生成描述（`?recreate=true` 先删旧描述集合再建） |
    | 列表 / 文件 | `GET /images?limit=`、`GET /images/{id}/file` | 最近入库 / 读取原图 |
    | 状态 | `GET /rag/health` | 文档分块数量、模型与维度 |
  
    **关键约定**：
  
    - 错误响应体是 `{"error": ...}`（不是 `{"detail": ...}`），由 `RagError` 处理器统一输出；
      400 入参 / 404 图片不存在 / 413 文件过大（50MB）/ 500 内部失败 / 503 依赖未安装
    - 图片描述失败**不阻断入库**：返回 `caption_error`，可稍后调 `reindex-captions` 补齐
    - 文字搜图 = **搜描述**：query 与 DeepSeek 描述走同一文本模型（与 documents 共用），
      检索 `image_captions`；以图搜图仍走 CLIP（`image_vectors`）
    - 从 learnai 迁移的旧 `image_captions` 是 CLIP 512 维，与新文本模型维度不兼容：
      调用一次 `POST /images/reindex-captions?recreate=true` 自动删除旧集合并重建
    - `main.py` 的 lifespan 启动时会给历史图片回填 dHash（Pillow 不可用则跳过）
    - 这条线路由**不要求 X-User-*** 转发头（沿用 learnai 的开放设计），与 AI/账单链路的鉴权相互独立
  
    ------
  
    ## 四、配置项 (`config.py`)
  
    | 配置                  | 说明                                        |
    | :-------------------- | :------------------------------------------ |
    | `AIAPI_PORT`          | 服务端口（默认 8000）                       |
    | `DB_*`                | MySQL 连接                                  |
    | `AI_INTERNAL_KEY`     | 内部密钥（防外部伪造用户头）                |
    | `DEEPSEEK_MODEL`      | 聊天模型（默认 deepseek-chat）              |
    | `DEEPSEEK_VISION_MODEL` | 拍照识别看图模型（默认 deepseek-flash，**独立于聊天**） |
    | `TENCENT_SECRET_ID`   | 腾讯云凭据（**只剩语音 ASR**，只在本机 .env） |
    | `TENCENT_SECRET_KEY`  | 同上                                        |
    | `TENCENT_REGION`      | 地域（默认 ap-guangzhou）                   |
    | `TENCENT_ASR_ENGINE`  | 一句话识别引擎（默认 16k_zh）               |
    | `BILL_LLM_FALLBACK`   | **语音**转写是否交给 DeepSeek 抽字段（默认开；置 0 退回纯规则） |
    | `BILL_VISION_ENABLED` | **拍照**开关（默认开；置 0 = 该接口 503，拍照没有规则兜底） |
    | `RAG_DB_PATH`         | Milvus Lite 数据文件（默认 ai-agent/milvus_demo.db）          |
    | `RAG_EMBED_MODEL`     | 文档向量模型（默认 paraphrase-multilingual-MiniLM-L12-v2）    |
    | `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | 切分长度（512）/ 重叠（0）                    |
    | `RAG_MAX_FILE_SIZE`   | 单文件上限（默认 50MB，文档与图片共用）                        |
    | `RAG_IMAGE_DIR` / `RAG_IMAGE_DB` | 图片文件目录 / SQLite 元数据库                     |
    | `RAG_IMAGE_MIN_COSINE` / `RAG_IMAGE_COSINE_BASELINE` | 以图搜图阈值 / 归一化基线    |
    | `RAG_IMAGE_TEXT_MIN_COSINE` | 文字搜描述的最小余弦（默认 0.3）                         |
    | `RAG_CAPTION_MODEL`   | 图片描述模型（默认沿用 `DEEPSEEK_VISION_MODEL`）              |
    | `RAG_CAPTION_TIMEOUT` | 描述请求超时（默认 20s，不重试）                              |
    | `HF_ENDPOINT` / `RAG_HF_ENDPOINT` | Hugging Face 镜像（默认 hf-mirror.com）            |
  
    ------
  
    ## 五、关键数据流
  
    ### 账单统计请求完整链路
  
    text
  
    ```
    用户消息 → router.is_billing_intent() 命中
        → BillingStatsTool.is_match() 确认
        → stream_agent_graph()
            → 注入 billing_stats.py system prompt
            → call_model 节点（LLM 决定调用 queryBillingStats）
            → tools_node 节点（执行 BillingStatsTool.execute）
                → billing_repo.query_billing_stats()
                → build_chart_option() 生成 echarts option
                → 返回含 replyText 的 JSON
            → 图结束，输出 replyText（含 <<<chart>>> 标记）
    ```
  
    ### 账单识别请求完整链路（记一笔）
  
    text
  
    ```
    weiapp 传图/录音 → nestjs /api/billings/ai/*（JWT + 限流 + 查分类表）
        → aiapi /api/bill/parse-image|parse-voice
            → service 校验体积/mime/格式（400 文案给用户看）
            ├─ 图片：formats.sniff_image_format → llm.suggest_from_image（DeepSeek 看图，主解析器）
            │        rawText 为空 → 400；模型侧无结果 → 502；缺 key/开关关 → 503
            └─ 语音：tencent.recognize_speech（同步 SDK 走 run_in_threadpool）
                     → parser.parse_bill_text()（规则算日期/分类）
                     → 闸门通过 → llm.suggest_bill_fields()（校验不过整包丢弃）
            → _merge_fields（模型优先、规则补空；type 三分法）
            → _finish_vo() 组 VO + 重算 warnings/confidence + amount 缺省语义
        → 裸 JSON（无信封）→ nestjs 白名单映射成 BillAiParseVo → weiapp 预填表单
    ```
  
    
  
    ------
  
    ## 六、SQL 注入防护
  
    | 位置               | 措施                                            |
    | :----------------- | :---------------------------------------------- |
    | `billing_repo.py`  | `group_expr` 从 `DIMENSION_GROUP_EXPR` 白名单取 |
    | `billing_stats.py` | 变量名用 `%s` 占位符 + 参数化查询               |
    | 未命中工具         | 直接返回"暂不支持"，不调用 AI                   |
  
    ------
  
    ## 七、快速定位指南
  
    | 想改什么             | 去哪里找                                                      |
    | :------------------- | :------------------------------------------------------------ |
    | 新增工具             | 实现 `AiTool` → 注册到 `agent/service.py` 的 `REGISTERED_TOOLS`|
    | 修改路由关键字       | `agent/router.py` 的 `BILLING_KEYWORDS`                       |
    | 修改限流             | `core/rate_limiter.py` 的 `MAX_REQUESTS`/`WINDOW_SEC`         |
    | 修改 system prompt   | `agent/prompts/billing_stats.py` 的 `BILLING_SYSTEM_PROMPT`   |
    | 修改图表样式         | `agent/tools/billing_stats.py` 的 `build_chart_option()`      |
    | 修改图节点/轮数      | `agent/nodes.py` / `agent/state.py` 的 `MAX_ROUNDS`           |
    | 修改 SQL 查询        | `services/billing_repo.py`                                    |
    | 改识别金额/日期解析  | `services/bill/parser.py`（**先改测试**：`tests/test_bill/`）  |
    | 改识别词表           | `services/bill/keywords.py`（顺序即优先级）                   |
    | 换看图模型           | `.env` 的 `DEEPSEEK_VISION_MODEL`                             |
    | 换语音识别引擎       | `.env` 的 `TENCENT_ASR_ENGINE`                                |
    | 改看图 prompt/校验   | `services/bill/llm.py` 的 `_VISION_SYSTEM_PROMPT` / `_quote_supports` |
    | 语音退回纯规则       | `.env` 的 `BILL_LLM_FALLBACK=0`（不影响拍照识别）             |
    | 停用拍照识别         | `.env` 的 `BILL_VISION_ENABLED=0`（该接口 503）               |
    | 改识别错误文案/上限  | `services/bill/service.py`（上限与 nestjs 常量需同步）         |
    | 改 RAG 切分/入库     | `services/rag/documents.py`（`chunk_text` / `upload_document`）|
    | 改以图搜图阈值       | `.env` 的 `RAG_IMAGE_MIN_COSINE` / `RAG_IMAGE_COSINE_BASELINE` |
    | 改图片描述模型       | `.env` 的 `RAG_CAPTION_MODEL`（默认沿用 `DEEPSEEK_VISION_MODEL`）|
    | 改 RAG 错误文案      | `services/rag/*`（抛 `RagError`，响应体是 `{"error": ...}`）   |