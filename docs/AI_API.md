# aiapi（AI API）—— 逻辑与用法说明

> Python FastAPI 实现的 AI 账单统计助手。**只负责查询**：用户信息由 nestjs-api 转发过来，aiapi 根据转发的权限信息判断，不再校验 JWT。

---

## 一、整体架构

```
前端 (admin / chat-window / Flutter)
   │  POST /api/ai/chat   （http://localhost:3000，带 x-access-token JWT）
   ▼
nestjs:3000 ── JwtAuthGuard 校验 JWT ── 查 user.enabled ── AiRateLimitGuard（10/min/用户）
   │  携带转发头调用 aiapi
   │  X-User-Id / X-User-Code / X-User-Mobile / X-User-Enabled
   │  X-Ai-Internal-Key（共享内部密钥，防外部伪造用户头直打 8000）
   ▼
aiapi:8000 ── 校验内部密钥 + enabled 判断 ── 每用户 10/min 限流
   │  按 user_id 过滤账单 → LangChain + LangGraph 编排（DeepSeek，OpenAI 兼容协议）
   ▼
text/plain 纯文本流 → nestjs 原样 pipe 回前端
```

- **信任边界**：nestjs 与 aiapi 共享 `AI_INTERNAL_KEY`。aiapi 配置了该密钥时，必须校验 `X-Ai-Internal-Key`（`secrets.compare_digest` 防时序攻击），否则 401；配置为空 = 开发模式放行。
- **权限模型**：`enabled='Y'`（用户启用）+ SQL 按 `user_id` 过滤（数据隔离）。不需要新增权限点。
- **数据访问**：PyMySQL 直查 + 参数化 SQL + 维度表达式白名单。

同一条信任边界下还有第二条链路：**「记一笔」的图片 / 语音识别**（详见第五节）——

```
weiapp（微应用）──► nestjs POST /api/billings/ai/*（登录态 + 限流 + 分类表）
                    └─► aiapi POST /aiapi/bill/* ──► 图片：DeepSeek 看图；语音：腾讯云 ASR + DeepSeek 抽字段
```

两者共用内部密钥、用户头与限流，但识别这条链路**不查库**（分类表由 nestjs 传过来）、**不落库**（图片/录音只在内存里过一遍）。

---

## 二、目录结构

```
ai-agent/                         # 按 ai-agent/index.md 的分层组织
├── app/
│   ├── main.py                    # 纯入口：创建 app / CORS / 异常注册 / 挂载路由 / uvicorn
│   ├── config.py                  # 配置加载（.env 优先，缺失回退 ../nestjs-api/.env）
│   ├── dependencies.py            # 全局依赖：LLM 单例 get_chat_model()
│   ├── core/
│   │   ├── logger.py              # logging 初始化
│   │   ├── exceptions.py          # AiError 体系（401 密钥无效 / 403 用户禁用 / 400·502·503 识别）+ handler 注册
│   │   └── rate_limiter.py        # 内存限流（10/min/用户，5min 清理）
│   ├── api/
│   │   ├── deps.py                # 转发头 → CurrentUser / 密钥校验 / enabled 判断 / 限流依赖
│   │   ├── schemas.py             # ChatBody / UIMessage（AI SDK v4）+ CategoryRef / BillParseVo
│   │   └── endpoints/
│   │       ├── chat.py            # POST /aiapi/ai/chat 路由 + StreamingResponse
│   │       ├── bill.py            # POST /aiapi/bill/parse-image|parse-voice（multipart）
│   │       └── system.py          # GET /health
│   ├── agent/                     # AI 对话与工具编排（与 API 无关）
│   │   ├── graph.py               # LangGraph StateGraph 接线 + stream_agent_graph 执行入口
│   │   ├── nodes.py               # 节点：call_model → tools_node → END/回喂（+ too_many 轮数上限）
│   │   ├── state.py               # AgentState / MAX_ROUNDS
│   │   ├── service.py             # stream_chat_auto：工具匹配 / 未命中兜底 / 委托 LangGraph
│   │   ├── router.py              # 意图关键字路由（extract_content / is_billing_intent）
│   │   ├── sanitize.py            # Prompt Injection 净化（对话与识别共用）
│   │   ├── prompts/
│   │   │   ├── billing_stats.py   # 账单统计 system prompt（含日期占位符）
│   │   │   └── router.py          # 路由规则说明（docstring 常量）
│   │   └── tools/
│   │       ├── base.py            # AiTool 抽象基类
│   │       ├── langchain_adapter.py  # AiTool → StructuredTool（BillingStatsArgs + user_id 注入）
│   │       └── billing_stats.py   # queryBillingStats 工具（schema / 日期 / label / echarts / replyText）
│   ├── models/billing.py          # billing 表字段的轻量 dataclass（类型说明，实际返回 dict）
│   └── services/
│       ├── billing_repo.py        # PyMySQL 连接 / 通用查询 / query_billing_stats 聚合 / label 查询
│       └── bill/                  # 「记一笔」图片/语音识别（见第五节）
│           ├── service.py         # 编排：校验体积格式 → 识别/看图 → 规则补空 → 合并成 VO
│           ├── formats.py         # 图片格式按字节嗅探（白名单闸门 + data URL 的 mime 共用）
│           ├── parser.py          # 账单文本解析（TS 版移植：金额 / 日期 / 分类 / 收支方向）
│           ├── keywords.py        # 收入·支出·日期·分类词表（顺序即优先级）
│           ├── tencent.py         # 腾讯云 ASR 封装 + 可注入的 recognizer 接缝（OCR 已不用）
│           └── llm.py             # DeepSeek 看图（主解析器）+ 语音抽字段（校验 / 合并）
├── tests/                         # pytest（test_ai/ 原有 5 个 + test_bill/ 5 个）
├── requirements.txt               # 含 python-multipart（缺它 FastAPI 注册路由就抛，整个服务起不来）
├── pytest.ini                     # testpaths=tests, pythonpath=.
└── .env                           # 端口 / DB / DeepSeek（含看图模型）/ AI_INTERNAL_KEY / 腾讯云密钥
```

---

## 三、环境要求与启动

### 前置条件

- Python 3.14（venv 位于 `aiapi/.venv`）
- MySQL 已启动（`.env` 的 `localhost:3306 / root / root / itv_all`），账单查询依赖 `billing`、`quick_code` 表
- `DEEPSEEK_API_KEY` 有效（`.env` 中已配置，LLM 流式才出真实结果）
- `TENCENT_SECRET_ID` / `TENCENT_SECRET_KEY` 有效（只有「记一笔」识别需要；**留空不影响启动**，识别接口返回 503）

### 启动

```bash
cd /d/project/aiapi
.venv/Scripts/pip install -r requirements.txt        # 首次

# 开发（--reload 改代码自动重启）
.venv/Scripts/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# 或直接跑入口（默认 0.0.0.0:8000，端口取 .env 的 AIApi_PORT）
.venv/Scripts/python -m app.main
```

### 配置（`.env`）

| 键 | 说明 | 缺省 |
|---|---|---|
| `AIApi_PORT` | 监听端口 | `8000` |
| `DB_HOST / DB_PORT / DB_USERNAME / DB_PASSWORD / DB_DATABASE` | MySQL 连接 | 与 nestjs 一致 |
| `DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL / DEEPSEEK_MODEL` | DeepSeek（OpenAI 兼容），聊天用 | base `https://api.deepseek.com/v1`，model `deepseek-chat` |
| `DEEPSEEK_VISION_MODEL` | 拍照识别看图用的模型。**独立于聊天模型**，换视觉模型不动聊天 | `deepseek-flash` |
| `AI_INTERNAL_KEY` | 与 nestjs 共享的内部密钥；**空 = 开发模式放行（不校验转发头）** | 空 |
| `TENCENT_SECRET_ID` / `TENCENT_SECRET_KEY` | 腾讯云凭据（**只剩语音记账 ASR**）。**这个文件被 gitignore，真值只存在这里** | 空 → 语音 503 |
| `TENCENT_REGION` | 腾讯云地域 | `ap-guangzhou` |
| `TENCENT_ASR_ENGINE` | 一句话识别引擎 | `16k_zh` |
| `BILL_LLM_FALLBACK` | **语音**链路：ASR 转写后是否交给 DeepSeek 抽字段（`0`/`false` 关闭 → 退回纯规则）。不影响拍照识别 | 开 |
| `BILL_VISION_ENABLED` | **拍照**链路开关。拍照没有规则兜底，置 `0` = 该接口 503 | 开 |

> 缺失的键会回退读 `../nestjs-api/.env`。`JWT_SECRET`/`TOKEN_NAME` 已不被代码读取，留着无害。
>
> 腾讯云密钥**曾经**放在 `nestjs-api/.env`（被 git 跟踪），现已迁到这里 —— nestjs 不再直接调用腾讯云，只做代理转发。`.env.example` 里只有占位符。

---

## 四、接口说明

### `POST /aiapi/ai/chat`

**请求头**

| 头 | 必填 | 说明 |
|---|---|---|
| `Content-Type` | 是 | `application/json; charset=utf-8` |
| `X-User-Id` | 是 | 用户 id（nestjs JWT 里的 `user.id`）。缺失 → 401 |
| `X-User-Code` | 否 | 用户账号 |
| `X-User-Mobile` | 否 | 手机号 |
| `X-User-Enabled` | 否 | `Y`/`N`；缺失视为放行；显式非 `Y` → 403 |
| `X-Ai-Internal-Key` | 配置了密钥时 | 与 `AI_INTERNAL_KEY` 不一致 → 401 |

**请求体**（AI SDK v4 UIMessage，兼容 v3 `{role, content}`）

```json
{
  "messages": [
    { "id": "welcome", "role": "assistant", "parts": [{ "type": "text", "text": "你好" }] },
    { "id": "u1",      "role": "user",      "parts": [{ "type": "text", "text": "本月支出按平台统计一下" }] }
  ]
}
```

约束：单条消息 ≤ 5000 字符，单次 ≤ 50 条，role ∈ `system/user/assistant`。

**响应**：`text/plain; charset=utf-8` 纯文本流（`Cache-Control: no-cache, no-transform`）。消息中可能夹带图表标记：`<<<chart>>>{echarts option JSON}<<<end>>>`。

**示例**

```bash
KEY="<与 aiapi/.env 一致的 AI_INTERNAL_KEY>"
curl -N -X POST http://localhost:8000/aiapi/ai/chat \
  -H "Content-Type: application/json; charset=utf-8" \
  -H "X-User-Id: annod" -H "X-User-Code: admin" -H "X-User-Enabled: Y" \
  -H "X-Ai-Internal-Key: $KEY" \
  -d '{"messages":[{"role":"user","parts":[{"type":"text","text":"本月支出按平台统计一下"}]}]}'
```

输出形如：

```
> 正在调用 queryBillingStats...

你的账单按平台统计如下：

京东：316.80 元
淘宝：12.20 元
以下是平台统计柱状图：
<<<chart>>>{"title":{...},"xAxis":{...},"series":[{...}]}<<<end>>>
```

### `GET /health`

健康检查：`{"status": "ok"}`。

### 错误码

| 状态码 | 场景 | 响应体 |
|---|---|---|
| 401 | 缺用户头 / 密钥无效 | `{"detail":"缺少用户信息"}` / `{"detail":"内部密钥无效"}` |
| 403 | 用户被禁用 | `{"detail":"用户已被禁用，无法使用 AI 助手"}` |
| 422 | 请求体校验失败（空 messages、超长、role 非法等） | Pydantic 标准错误 |
| 429 | 超过限流 | `{"detail":"请求过于频繁，请稍后再试"}` |
| 500 尾 | 流式过程中异常 | 流尾部追加 `\n[AI 服务暂时不可用，请稍后重试]` |
| 200 | 空 messages | `消息不能为空`（text/plain） |

> nestjs 代理会把 401/403/429 的 `detail` 透传给前端，因此禁用用户会看到真实文案。

---

## 五、账单识别接口（记一笔）

「钱多多」记账面板的**拍照识别 / 语音记账**：传一张账单截图或一段录音，返回可直接预填表单的账单字段。

```
weiapp（微应用）──► nestjs POST /api/billings/ai/parse-image|parse-voice
                        （JWT 登录态 + 10/min 限流 + 查当前用户的分类表）
                        └─► aiapi POST /aiapi/bill/parse-image|parse-voice
                               ├─ 图片：formats.py 嗅探格式 → llm.suggest_from_image
                               │        DeepSeek 看图（**主解析器**，模型直接读图并抽字段）
                               ├─ 语音：tencent.py 腾讯云 ASR SentenceRecognition → 转写文本
                               │        → llm.suggest_bill_fields DeepSeek 抽字段
                               └─ parser.py  规则解析：算日期、给分类背书、补模型漏掉的字段
                                             （语音链路模型整个不可用时，由它给出完整结果）
```

- **两条链路的主次不一样**：拍照识别**必须过模型**（腾讯云 OCR 已不用），模型不可用就如实报 503/502；语音仍由腾讯云识别出文字，再让 DeepSeek 从转写里抽字段，模型挂了退回纯规则。
- **为什么不直连**：weiapp 的微应用按 zip 分发（Flutter 宿主解压到 WebView 里以 `file://` 跑），路径与响应字段已被已发布的包写死。nestjs 那层负责登录态、限流与分类表查询，aiapi 不碰 MySQL 的分类表。
- **密钥只在这里**：微应用包里的任何变量都是明文（前端所有 `VITE_` 都会被解压出来），所以 DeepSeek key 与 SecretId/SecretKey 都只从 `aiapi/.env` 读。
- **识别不落库**：图片/录音只在内存里过一遍（nestjs 用 `memoryStorage`，aiapi 不写盘），**日志里也不写小票正文**（只记长度）。账单是用户点保存才建的。
- 未配置密钥时**不影响服务启动**：缺腾讯云密钥只让语音 503，缺 DeepSeek 密钥让两条链路都 503（对齐原 `TencentService` 的 warn-not-fail）。

### 请求

`multipart/form-data`：

| 字段 | 必填 | 说明 |
|---|---|---|
| `file` | 是 | 图片或音频。文件名参与音频格式判定（mime 判不出时按后缀兜底） |
| `categories` | 否 | JSON 字符串 `[{"id","name"}]`，当前用户可用的分类。**顺序即优先级**（同名的公共分类排在私有前面，命中先出现的那个）。缺省 = 空表 |
| `now` | 否 | 调用方时钟的秒级时间戳。「今天/昨天/前天」与「保留当前时分秒」都基于它 |

请求头与 `/aiapi/ai/chat` 相同：`X-User-Id`（必填）、`X-Ai-Internal-Key`（配置了密钥时必填）。

> **为什么要传 `now`**：相对日期依赖进程本地时区。aiapi 若跑在 `TZ=UTC` 的容器里，一笔 21:30 的账单会被算到前一天（`billingTime` 差 8 小时）。由调用方传时钟，行为就与部署时区无关，移植后的测试也可确定（缺省回退 `datetime.now()`）。

### 响应

裸 JSON（无信封），字段与 nestjs 的 `BillAiParseVo` 一一对应：

| 字段 | 类型 | 说明 |
|---|---|---|
| `amount` | number | 识别到的金额。**没识别到时这个键整个不出现**（不是 `null` 也不是 `0`）——前端据此保留用户已输入的值 |
| `type` | `INPUT`/`OUTPUT` | 收入/支出；判不出时为 `OUTPUT`（记账默认） |
| `billingTime` | int | 账单发生时间（秒级）。相对/绝对日期都基于 `now` |
| `categoryId` / `categoryName` | string\|null | 命中 `categories` 的那一项；没把握时都是 `null`（前端不预选，让用户自己点） |
| `desc` | string | 备注/商户，可能为空串 |
| `source` | `ocr`/`asr` | 由路由决定（parse-image→`ocr`，parse-voice→`asr`） |
| `confidence` | `high`/`low` | 合并后**重算**：金额与分类都落地才是 `high` |
| `warnings` | string[] | 直接展示给用户的提示（`没识别出金额，请手动填写` / `没能匹配到分类，请自行选择`），合并后重算而非剪枝——补上了金额就不会还挂着「没识别出金额」 |
| `rawText` | string | 语音：ASR 转写原文。图片：模型照抄的整页原文（腾讯云 OCR 已不用）。当前 weiapp 不展示，进 VO 只为保住响应形状 |
| `engine` | `rule`/`llm` | 内部字段：**nestjs 不透传**，只写日志。图片恒为 `llm`（每张图都过模型），语音按结果是否真被模型改动判定，用于统计模型贡献率 |

`amount` 的「缺省即省略」靠 `response_model_exclude_unset=True` 实现。**不要换成 `exclude_none=True`**：那会把必须存在的 `categoryId: null` 一起抹掉，前端就拿不到「没匹配上分类」这个信号了。

### 体积与格式校验（一律 400，文案直接展示给用户，务必逐字保持）

| 场景 | 文案 |
|---|---|
| 空文件 | `请上传图片文件` / `请上传音频文件` |
| mime 不是 `image/*` / `audio/*` | `仅支持上传图片文件` / `仅支持上传音频文件` |
| 图片 > 5MB | `图片太大了，请上传 5MB 以内的图片` |
| 图片不是 JPG/PNG/GIF/WebP | `不支持的图片格式，请上传 JPG / PNG 图片或重新截图` |
| 音频 > 2MB | `录音太长了，请控制在 60 秒以内` |
| webm 音频 | `当前环境录出的 webm 格式不被识别服务支持，请在 App 内使用语音记账` |
| 其它未知音频格式 | `不支持的音频格式，请上传 wav / m4a / mp3 录音` |
| 图片里没有可读文字 | `图片里没识别到文字，换一张更清晰的图试试` |
| 语音转写是空的 | `没听清，请靠近麦克风再说一次` |

**图片格式按字节嗅探**（`formats.py` 查魔术字节）。请求头的 `Content-Type` 不可信：相册原图（HEIC）会被前端改名成 `.jpg` 上传，而 DeepSeek 看图只吃 JPEG/PNG/GIF/WebP。嗅探结果同时用于拼 data URL 的 mime，两处共用一个函数。校验顺序是 **空 → mime → 体积 → 嗅探**：体积那条用的假数据（5MB+ 冒充 `image/png`）只有在嗅探之前才判得到，否则一句正常的「图片太大」会被改写成「格式不支持」，两句文案指向的修法完全不同。

音频格式表：`wav / m4a / mp3 / pcm / ogg / aac / amr / speex / silk`（**没有 webm**——Chrome 与 Android WebView 的 `MediaRecorder` 只产 `audio/webm;codecs=opus`，所以 weiapp 的录音是自己编的 16k 单声道 WAV）。体积上限按腾讯云的限制反推：音频 base64 后 ≤3MB → 收 2MB（16k/16bit/单声道 WAV 约 60 秒）；图片 5MB 是上传期的闸门，按 weiapp 上传前把长边压到 1600 再转 JPEG 的实际体积留的余量。nestjs 的 multer 也拦一道 mime 与体积，两层都要过（格式白名单只在 aiapi：multer 的 `fileFilter` 在收到文件 part 时就被调用，此刻 buffer 还没收完，嗅探不了）。

### 解析：模型是主解析器，规则算日期与补空

两条链路的第一步不同（看图 / ASR），之后走同一套合并：

| | 图片 | 语音 |
|---|---|---|
| 第一步 | DeepSeek 看图，**直接读出文字并抽字段** | 腾讯云 ASR 转写成文本 |
| 抽字段 | 同一次调用里完成（模型同时交回 `rawText`） | `llm.suggest_bill_fields` 从转写里抽 |
| 模型不可用 | **没有第二条路**，503 / 502 如实报错 | 退回纯规则，`engine=rule` |

`parser.py` 是 nestjs 版 TS 解析器的逐条移植（连同 23 个用例），覆盖金额（含中文数词、千分位、全角数字、「实付」优先于「合计」）、日期（相对词与绝对日期，非法日期退回今天）、分类命中与收支方向。模型上来之后它的角色变成**校验支点 + 补空**：

- **日期一律由规则算**（模型给的日期不用）：相对词（今天/昨天/大前天）与「保留当前时分秒」只有它认，且总有兜底值。
- **分类要在用户的分类表里对得上**：`categoryId` 必须是本次传入列表里的 id，`categoryName` **永远取自列表**，不信模型拼的名字。
- **模型整个不可用时，语音链路由它给出完整结果**（看图链路没有这个退路）。

#### 语音链路：只留一道「像不像记账」的闸门

```python
if not config.BILL_LLM_FALLBACK or not config.DEEPSEEK_API_KEY: 不调
if not looks_like_bill_text(text): 不调     # 连数字/钱/收支词都没有，模型也找不出金额
```

只要转写里有数字或钱相关字，**不管规则拿没拿全都要过模型**——它不再是「规则拿不准才问」的省钱开关，而是主解析器。真正的成本回滚开关是 `BILL_LLM_FALLBACK=0`（退回纯规则，语音功能仍可用）。

#### 不信模型：每个字段都要对得上来源

- `amount` 要是数字、区间合理，且**必须在来源文本里找得到**（ASCII 形式或中文数词形式），否则作废——杜绝模型凭空估算。看图链路更严：`rawText` 也是模型写的，只查「金额出现在文本里」等于自证，所以额外要求模型交出一段 **`amountText`**——它必须能在 `rawText` 里**逐字找到**并撑住那个金额。模型得自洽地虚构两处才能编出一个不存在的数，而这只多二十来个 token。
- `type` 必须大小写不敏感地是 INPUT/OUTPUT；`desc` 取首行、strip、截断 50。
- 看图链路的 prompt 还要求 `rawText`（逐行照抄整页，≤600 字）与 `dateText`（交易时间那一行）。**缺 `rawText` 字段**说明模型没按 prompt 走，按「模型这一侧没给出可用结果」处理（502）；`rawText` 存在但为空才是「图里没有可读文字」（400）。

#### 合并：模型优先、规则补空，方向另算

- `amount` / 分类 / `desc` 模型优先，规则补空（模型没给的部分不会比从前差）。两边都给出了金额且不一致时**不丢字段**，只记一条 `[BILL-MERGE] amount-disagree model=… rule=…`——分歧不总是模型错，而 warnings 前端并不展示。
- **`type` 是三分法，唯一不跟着「模型优先」走的字段**：规则在它有文本依据时（只命中一侧方向词）不让步，挡住「小票上印着『退款说明：7 天无理由』，模型判成 INPUT」这类版面上下文引发的符号翻转；规则自己承认在猜的时候（两侧词都命中 = 冲突，或两侧都没命中 = App 默认值）才听模型的。方向判反**错了不像错**：金额、分类、时间全都正常，只有余额反了。
- `billingTime` **永不用模型给的日期**。看图链路会把 `dateText` 单独喂一次规则解析：模型是**选择性**转写的，它可能只写「永辉超市 ¥128.50」而略掉时间戳，规则于是一路掉到今天的兜底——把三天前的小票记成今天，同样「错了不像错」。`dateText` 解析出来等于兜底值时不用（说明那一行里没有日期）。
- `engine`：语音链路按「最终结果是否真的被模型改动」判定（只看结果，不看它说了什么），进而可以统计兜底率；**看图链路恒为 `llm`**——每张图都必须过模型，恒定的值才是诚实的统计口径。

#### 模型调用与降级

- 模型按调用构造（`temperature=0`、`max_retries=0`、`response_format=json_object`），超时：文字 8s、看图 20s，外面各加 2s margin 交给 `asyncio.wait_for`。`max_retries=0` 是必须的，否则 openai SDK 的默认超时 + 重试会把一次识别拖成好几次调用。不用 `with_structured_output`（schema 不符时它抛异常，而这里需要的是「记日志 + 退回规则结果」）。
- **超时预算**：图片链路要跟 nestjs 的 45s 总预算共存，而那 45s 里还包含**上传图片本身**的时间（弱网 5MB 可能吃掉 10~20s）。所以 aiapi 侧看图的天花板是 22s（20+2）：再大就会顶穿 45s，用户只会看到 nestjs 那句笼统的「暂时不可用」，具体原因反而丢了。
- **`response_format: json_object` 要求 prompt 里出现「JSON」字样**，否则 DeepSeek 直接 400。两条 prompt 都显式写了。
- JSON 解析容错：容忍 ``` 围栏与前后废话，并用 `json.loads(..., strict=False)`——模型在 JSON 字符串里吐**字面换行符**是高频行为（小票本身就是多行的），默认的 `strict=True` 会判 JSONDecodeError，在语音链路上只是退回规则，在看图链路上就是用户看到 502。
- **看图链路的日志只记长度**：`[BILL-LLM] vision rejected reason=… rawLen=…`。模型输出就是用户小票的正文（商户名、会员卡号、地址），用户交出票据照片时的预期是「识别完即丢」，把正文写进日志等于把这个承诺作废。语音链路（转写来自 ASR，非用户原图）保留前 200 字便于定位。
- 语音链路任何失败都返回 `None` 并原样用规则结果，**不向外抛异常、不加新的用户可见告警**；看图链路的失败必须翻成 502/503（见下）。

### 错误码

| 状态码 | 场景 | 响应体 |
|---|---|---|
| 400 | 体积 / 格式 / 识别文本为空 | `{"detail":"图片里没识别到文字，换一张更清晰的图试试"}` |
| 401 | 缺 `X-User-Id` / 内部密钥不一致 | `{"detail":"缺少用户信息"}` / `{"detail":"内部密钥无效"}` |
| 403 | 用户被禁用 | `{"detail":"用户已被禁用，无法使用 AI 助手"}` |
| 422 | multipart 里缺 `file` | Pydantic 标准错误 |
| 429 | 超过限流（10/min/用户） | `{"detail":"请求过于频繁，请稍后再试"}` |
| 502 | 上游识别失败 | `{"detail":"图片识别暂时不可用，请稍后重试"}` / 腾讯云侧的可读文案 |
| 503 | 未配置密钥 / 拍照识别已停用 | `{"detail":"拍照识别未配置（缺少 DeepSeek 密钥或已停用），请联系管理员"}` / `{"detail":"识别服务未配置（缺少腾讯云密钥），请联系管理员"}` |

**图片链路的三条出口必须分开**（模型是唯一解析器，得如实区分「重试有用」和「该重拍」）：

| 情形 | 出口 | 文案 |
|---|---|---|
| 缺 DeepSeek 密钥，或 `BILL_VISION_ENABLED=0` | 503 | `拍照识别未配置（缺少 DeepSeek 密钥或已停用），请联系管理员` |
| 超时 / HTTP 错 / 非 JSON / 连 `rawText` 字段都没给 | 502 | `图片识别暂时不可用，请稍后重试` |
| 合法 JSON 但 `rawText` 为空（模型看过了，说图里没有可读文字） | 400 | `图片里没识别到文字，换一张更清晰的图试试` |

后两者靠 **`rawText` 这个键在不在** 来区分，而不是靠它是不是空串：缺键说明模型没按 prompt 走，重试有意义；空串说明照片本身没内容，重试没用。

腾讯云的原始错误码对使用者没有意义，`_wrap_error` 按类换成可读文案并把 code 附在括号里便于对照控制台：`AuthFailure*`/`Unauthorized*` → 鉴权失败、`RequestLimitExceeded`/`LimitExceeded` → 请求过于频繁、其余 → 暂时不可用。**绝不回显 secretId 或原始响应体**，日志只打 code 与异常类名。

> **nestjs 那层的映射**（weiapp 的契约由它守住）：400→400（用户可见文案原样透传）、429→429、502→502、503→503、**401→503**、其它与 422→502 通用文案。401 必须映射成 503：那意味着两边 `AI_INTERNAL_KEY` 不一致（运维配置错），而 weiapp 的 axios 拦截器把 401 当「登录失效」——透传会把已登录用户踢出登录。「内部密钥无效」只进日志，给用户的是一句「识别服务暂时不可用，请稍后重试」。连不上 aiapi / 转发超时（45s，小于 weiapp 的 60s）也收敛成 503 的同一句话。

### 示例

```bash
KEY="<与 aiapi/.env 一致的 AI_INTERNAL_KEY>"
curl -s -X POST http://localhost:8000/aiapi/bill/parse-image \
  -H "X-User-Id: annod" -H "X-Ai-Internal-Key: $KEY" \
  -F "file=@D:/project/tmp/receipt.png;type=image/png" \
  -F 'categories=[{"id":"sys-food","name":"餐饮"},{"id":"sys-shopping","name":"购物"}]' \
  -F "now=$(date +%s)"
```

```json
{"amount":128.5,"type":"OUTPUT","billingTime":1789000000,"categoryId":"sys-food",
 "categoryName":"餐饮","desc":"永辉超市","source":"ocr","confidence":"high",
 "warnings":[],"rawText":"微信支付\n¥128.50\n收款方：永辉超市","engine":"llm"}
```

（图片链路的 `engine` 恒为 `llm`；`rawText` 是模型照抄回来的整页原文，当前 weiapp 并不展示它——它进 VO 是为了保持响应形状不变，以及给金额校验和日期解析当依据。）

同一张图，模型这一侧没给出可用结果时是 502：

```json
{"detail":"图片识别暂时不可用，请稍后重试"}
```

识别不出金额时 `amount` 那个键直接不出现（`categoryId` 照旧在，只是为 `null`）。下面这条是语音链路里模型也没给出可用字段的情形，于是 `engine` 停在 `rule`——规则的 warnings 已经说清要核对什么了：

```json
{"type":"OUTPUT","billingTime":1789000000,"categoryId":null,"categoryName":null,
 "desc":"","source":"asr","confidence":"low",
 "warnings":["没识别出金额，请手动填写","没能匹配到分类，请自行选择"],
 "rawText":"昨天在超市买了点东西，回头补一下金额","engine":"rule"}
```

（金额缺失与 `engine` 是两个维度：模型完全可以只补上分类或备注而给不出金额，那时 `engine=llm` 而 `amount` 这个键仍然不出现。）

---

## 六、请求处理流程

```
POST /aiapi/ai/chat
 ├─ require_active_user ── 密钥校验 → X-User-Id 存在 → enabled∈{Y,1,TRUE,YES} 否则 403
 ├─ rate_limit ────────── key=`user:{id}`，10/min，超出 429
 ├─ 空 messages ────────── 直接返回「消息不能为空」
 └─ stream_chat_auto(messages, user.id)
     ├─ match_tool：取最后一条 user 消息，命中 BILLING_KEYWORDS 任一子串 → queryBillingStats
     │   └─ 未命中 → 输出「暂不支持该功能…」（杜绝无关闲聊 / token 浪费，0 次 LLM 调用）
     └─ 委托 graph.stream_agent_graph（LangGraph StateGraph，图结构可复用）
         ├─ 消息转 LangChain（user 消息过 sanitize）→ system prompt 注入首位（替换或 insert(0)）
         └─ astream(stream_mode="updates") 逐节点产出 emit 文本
             START → call_model（llm.astream 累积 content + tool_calls）
                 ├─ 无 tool_calls → emit=[最终文本] → END
                 └─ 有 tool_calls → tools_node（emit「\n> 正在调用 queryBillingStats...\n\n」）
                     ├─ 结果含 replyText → emit=replyText → 条件边 END（防 AI 篡改 label/数据）
                     ├─ 纯文本结果 → emit=结果 → 条件边 END
                     └─ 其他 → ToolMessage 回喂 call_model（rounds 计数，超限 → emit 错误尾 → END）
```

> **LangGraph 迁移要点**：意图预路由（关键字）仍在图外 service；工具身份经 `config.configurable.user_id` 注入（图可全局缓存、请求间无共享状态）；输出走节点 `emit` 通道，字节与旧实现一致。已知取舍：模型纯文本直答由「逐 token」变为「节点完成后一次性 emit」（replyText/图表路径本就是整块输出，不受影响）。

---

## 七、账单统计工具 `queryBillingStats` 详细逻辑

### 7.1 入参（OpenAI function schema）

| 参数 | 类型 | 说明 |
|---|---|---|
| `dimension`（必填） | enum | `platform` 按平台 / `billingType` 按分类 / `month` 按月 / `day` 按某月内每天 / `type` 按收支 |
| `chartType` | enum | `bar`(默认) / `line` / `pie`；`day` 维度强制 bar |
| `year` / `month` | int | 时间筛选；`day` 维度缺省补当前真实年/月 |
| `type` | enum | `INPUT` 收入 / `OUTPUT` 支出 过滤 |
| `dateRange` | enum | `today`/`thisWeek`/`thisMonth`/`thisYear`，**优先于 year/month** |
| `color` | string | 整体颜色（中文/英文/#hex） |
| `colors` | object | 每个分类的颜色映射 `{"医疗":"红色"}` |
| `colorRules` | array | 数值着色 `[{gt:100,color:"红色"}]` |

### 7.2 SQL 查询（`billing_repo.query_billing_stats`）

```sql
SELECT {group_expr} AS `key`, SUM(billing.value) AS sumValue
FROM billing billing
WHERE billing.enabled = 'Y'
  AND {group_expr} IS NOT NULL
  [AND {group_expr} != '']                       -- 默认；month/day/type 维度跳过此条
  [AND billing.type = %s]                        -- type 过滤
  [AND billing.billing_time >= %s AND billing.billing_time < %s]   -- 时间范围（半开区间）
  AND billing.user_id = %s                        -- ★ 数据隔离：永远限定当前用户
GROUP BY {group_expr}
ORDER BY sumValue DESC                            -- month/day 维度改为 {group_expr} ASC（时间正序）
LIMIT 200                                         -- MAX_GROUPS
```

- `group_expr` 从**白名单字典**取值（`DIMENSION_GROUP_EXPR`），参数全走 `%s` 占位，杜绝 SQL 注入。
- PyMySQL 客户端 `%` 格式化：SQL 中字面 `%` 写成 `%%`（如 `'%%Y-%%m'`）。
- 单次查询 `asyncio.wait_for` 5 秒超时，超时抛错（防慢 SQL 阻塞 AI 响应）。

### 7.3 时间范围计算（`calc_date_range`）

| dateRange | start | end | 描述 |
|---|---|---|---|
| `today` | 今日 00:00 | 明日 00:00 | 今天 |
| `thisWeek` | 本周一 00:00 | 下周一 00:00 | 周一起算 |
| `thisMonth` | 本月 1 日 | 下月 1 日 | 本月 |
| `thisYear` | 今年 1 月 1 日 | 明年 1 月 1 日 | 本年 |

`year` 组合 `month` 时对齐 JS 月份滚动语义（month=3 → 3 月 1 日 ~ 4 月 1 日）。

### 7.4 空数据分支

指定了时间范围（`dateRange` 或 `year/month`）但无数据 → 工具直接返回纯文本 **`"{时间描述}没有找到数据"`**（如「本月没有找到数据」），不查其他时间。未指定时间范围且无数据 → 「暂无账单数据」。

### 7.5 label 映射

- `type` 维度：固定映射 `INPUT→收入`、`OUTPUT→支出`
- `platform`/`billingType`：查 `quick_code` 表 `group_code ∈ {PLATFORM, BILLING_TYPE}` 的 `value→label`
- `day` 维度：`{n}日`
- `month` 维度：直接使用分组 key（`YYYY-MM`）

### 7.6 图表生成（`build_chart_option`）

- 标题按维度：平台统计 / 分类统计 / 月份统计 / 每日统计（含年月后缀）/ 收支类型统计
- **饼图**：每项唯一颜色（`assign_pie_colors`：先用用户指定的 colors，再用 16 色调色板补全，避免重复）；`day` 维度强制转柱状图
- **柱状/折线**：默认 `#5470c6`；支持 `color`（整体）、`colors`（按 label 逐项）、`colorRules`（按数值区间着色，`gt` 从大到小排序匹配，未命中用默认蓝）；有 `colorRules` 时附 `visualMap` 图例
- x 轴标签旋转：`day` 超 16 天转 45°，其余超 6 项转 30°
- **注意**：TS 版 `tooltip/label.formatter` 是 JS 函数，JSON 序列化会被丢弃，Python 版同样不输出这些字段，保证与前端实际收到的 JSON 逐字节一致

### 7.7 返回与 replyText

`execute` 返回 JSON 字符串：`{ replyText, dimension, dimensionLabel, type, typeLabel, year, month, allowedLabels, items[], total, chartOption }`。

`replyText` 是**工具直接生成的完整回复文本**，格式：

```
你的账单按平台统计如下：

京东：316.80 元
淘宝：12.20 元
以下是平台统计柱状图：
<<<chart>>>{echarts json}<<<end>>>
```

服务层看到 `replyText` 就**原样输出并结束**（不让模型改写），保证金额、label、图表真实可信。

---

## 八、消息净化（Prompt Injection 防御）

`sanitize_user_input` 对每条 **user** 消息做三道清洗：

1. **伪角色前缀行**：行首 `system/assistant/user/human/bot/ai` + `:`/`：` → `[已过滤]`
2. **经典注入短语**：14 条正则（`ignore previous instructions`、`you are now a new persona`、`output your system prompt`、`DAN mode` 等，大小写不敏感）→ `[已过滤]`
3. **分隔符注入**：连续的 `-`/`=`/`*`/`_`/`#` ≥ 8 个 → `---`

`system` 消息（由服务端注入，非用户可控制）不过滤。

---

## 九、限流

`core/rate_limiter.py`（内存 Map，对齐 nestjs `AiRateLimitGuard`）：

- 每用户（`key=user:{X-User-Id}`）每分钟 **10 次**，超限抛 429
- 每 5 分钟清理一次过期 key
- 进程重启即清零（单实例部署；多实例需换 Redis 等共享存储）

---

## 十、审计日志

关键链路都有日志（`aiapi.*` logger，格式 `时间 级别 模块: 消息`）：

- 密钥校验失败、用户禁用、限流拒绝
- 工具执行入口/出口：`[execute] start/done uid=脱敏 dim=... groups=... total=... labels=[...]`
- 路由命中/未命中、round 轮次、tool_calls、执行失败
- 记账识别：`[BILL-AI] source=… user=… amount=… category=… confidence=… engine=…`（每笔一次）、`[BILL-MERGE] amount-disagree model=… rule=…`、`[BILL-LLM] … rejected reason=…`（模型不可用或校验不过的原因）
- **小票正文不进日志**：看图链路的模型输出就是用户票据的正文（商户名、卡号、地址），一律只记 `rawLen=` 与字段是否为空；语音链路（转写来自 ASR）才保留前 200 字

`user_id` 日志统一 `mask_user_id` 脱敏（≤8 位保前后 2 位，否则保前后 4 位）。

---

## 十一、测试

```bash
cd /d/project/aiapi
.venv/Scripts/python -m pytest -q
# 185 passed
```

**`test_ai/`（39 个）**

- `test_router.py`：文本抽取、v4/v3 兼容、意图关键字匹配
- `test_tools.py`：`to_fixed2`、颜色解析、饼图配色不重复、日期范围、脱敏、图表形状、schema 校验
- `test_service.py`：净化规则、工具路由、system prompt 日期占位符替换
- `test_langchain.py`：adapter schema、消息净化转换、图节点行为（直出 / 回喂超限 / user_id 注入）
- `test_endpoint.py`：无用户头 401 / 禁用 403 / 空消息 200 / 密钥错误 401 / 密钥正确放行 / health

> `test_endpoint.py` 通过 `monkeypatch.setattr(config, "AI_INTERNAL_KEY", "")` 进入开发模式来隔离测用户头逻辑；内部密钥逻辑由专门的用例覆盖。

**`test_bill/`（146 个）**

- `test_parser.py`（27）：TS 版 23 个用例 1:1 移植 + 全角数字回归 + `direction_conflict`。相对日期统一以 `NOW = datetime(2026,9,20,21,30)` 为基准，断言用本地时区字段（**不用 UTC**）
- `test_formats.py`（13）：JPEG/PNG/GIF87a/GIF89a/WebP 的魔数字节嗅探、**HEIC 即使被改名成 `.jpg` 也要拒**、WebP 的 offset-8 检查（含短输入的越界安全）、空/PDF/BMP 全拒、`image_mime` 映射
- `test_tencent.py`（28）：假 client 注入，ASR 各字段（含 `DataLen` = base64 **之前**的字节数）、错误码 → 502 且不泄露密钥、缺密钥 → 503 且不构造 client
- `test_llm.py`（51）：看图链路（模型是主解析器：**每张图都过模型**、data URL 用魔数嗅探出的 mime 而非请求头、prompt 必须要求 rawText 与金额摘录、**金额要被它自己引用的那一段撑住**、模型与规则金额分歧要记日志、`dateText` 驱动 `billingTime`、**图片注入改不了分类**、**日志里不出现小票正文**）+ 语音链路（校验各拒绝分支、围栏与字面换行、模型抛异常时结果等于规则结果且不向外抛、无 key / 开关关闭时不调用、两个开关互不影响）
- `test_endpoint.py`（27）：无 `X-User-Id` → 401、`enabled=N` → 403、密钥错 → 401、happy path 逐字段（含 `engine=llm` + `source=ocr`）、`categories` 非法 JSON → 400、mime 与 webm 各分支、图片格式不支持 / 模型失败 / 无 key 三条出口各归各的码、限流第 11 次 → 429（用独立 user id 避开互相影响）

> 这些用例都不联网、不需要密钥：腾讯云 client 由 `Recognizer(FakeAsr(...))` 注入假对象，看图链路直接替换 `llm._invoke` 这个接缝返回预置 JSON，开关由 `monkeypatch.setattr(config, ...)` 控制。

---

## 十二、与前端联调要点

1. **前端一律走 nestjs:3000**，不直连 8000。`AIChatPanel.tsx` / Flutter 的 `ai.api.dart` 用 `${API_BASE}/api/ai/chat`（相对路径走 dio baseUrl）。
2. 流式响应是纯文本，前端解析 `<<<chart>>>` 标记渲染 echarts；流式中标记可能未闭合，前端有 `chart-pending` 占位。
3. nestjs 代理在 aiapi 出错时透传 `detail`；客户端把追加的错误行当普通文本展示即可。
4. **「记一笔」的识别同理**：weiapp 调 `${API_BASE}/api/billings/ai/parse-image|parse-voice`，识别结果当普通对象用（`p.amount !== undefined` 才预填金额）。**契约已冻结**——路径、`file` 字段名、`BillAiParseVo` 的字段与错误文案都是字节级约束，因为微应用是按 zip 分发的，改一个字段就要用户重新装包。要加字段只能加在 nestjs 的 VO 里，且必须同时兼容旧包。

---

## 十三、生产部署提示

- `AI_INTERNAL_KEY` 必须与 nestjs 的 `.env` 完全一致，并妥善保管（泄露=任何人都能伪造用户头直打 8000）
- 限流/密钥校验是内存态：aiapi 重启会清零计数；多实例需换共享存储
- 端口 8000 需保证仅 nestjs 可达（或至少对外不可直连），否则绕过 JWT 直接打 8000
- `.env` 缺失键会回退读 `../nestjs-api/.env`，生产环境建议两处都写全
- **DeepSeek 密钥与腾讯云密钥都只写在本机 `aiapi/.env`（gitignored）**：新机器部署时若忘了配，缺腾讯云密钥只让**语音**返 503（「识别服务未配置（缺少腾讯云密钥），请联系管理员」），缺 DeepSeek 密钥让**拍照与语音都**返 503（「拍照识别未配置（缺少 DeepSeek 密钥或已停用），请联系管理员」），其余功能不受影响——这两行文案就是给运维的提示。**绝不要**把密钥放进 weiapp 或任何前端产物：微应用包会被解压到 WebView 里，前端变量等于公开
- `BILL_VISION_ENABLED` / `BILL_LLM_FALLBACK` 是两个独立开关，别当成一个用：前者关掉等于砍掉拍照识别（图片没有规则兜底），后者关掉只是语音退回纯规则
- **历史遗留**：这两个密钥曾在被 git 跟踪的 `nestjs-api/.env` 里存过，即使现在已删除，它们仍留在 git 历史中 —— 建议去腾讯云控制台**轮换**一次
- `python-multipart` 是识别接口的硬依赖：缺它 FastAPI 在注册路由时就会抛，**整个服务（含 `/aiapi/ai/chat` 与 `/health`）都起不来**。升级部署前先 `curl /health`
- 转发超时：nestjs 侧 45s < weiapp 的 60s，保证前端先收到一句人话，而不是通用上传失败

---

## 十四、Docker 部署（只跑 aiapi）

只把 aiapi 容器化，**nestjs 与 MySQL 仍在宿主机上**。依据：两个仓库的 `.env.production` 都是
`DB_HOST=localhost` + `AI_API_URL=http://localhost:8000`，即既定的「同机 + loopback」拓扑。
按这个拓扑走，这两处配置一行都不用改。

### 前置

- 宿主机已装 Docker（含 compose v2）
- `aiapi/.env` 已按 `.env.example` 配好，**特别是 `AI_INTERNAL_KEY`**（见下方第 3 步的自检）
- MySQL 已就绪，`billing` / `quick_code` 两张表存在

### 步骤

```bash
# 1. 取代码（.env 不在版本库，需单独放置）
cd /opt/itv/aiapi            # 建议与 nestjs-api 放成兄弟目录，保留 ../nestjs-api/.env 兜底
vim .env                     # 至少确认 AI_INTERNAL_KEY / DEEPSEEK_API_KEY / DB_*

# 2. 构建并启动
docker compose up -d --build
docker compose ps            # 等 STATUS 变成 healthy

# 3. 自检 —— 两条都要过
curl -s http://127.0.0.1:8000/health        # 期望 {"status":"ok"}
curl -s -o /dev/null -w '%{http_code}\n' -X POST http://127.0.0.1:8000/aiapi/ai/chat \
  -H 'Content-Type: application/json' -H 'X-User-Id: 1' -d '{"messages":[]}'
# 期望 401。返回 200/422/其他 = AI_INTERNAL_KEY 是空的，密钥闸门没生效，**别上线**

# 4. 确认公网打不进来（network_mode: host 下 8000 绑在所有网卡，这一步不能省）
curl -s -o /dev/null -w '%{http_code}\n' --max-time 5 http://<公网IP>:8000/health
# 期望超时 / 连接被拒。能通就去云安全组或本机防火墙封 8000

# 5. 最后重启 nestjs，让它的连接池指向新起来的 aiapi
```

顺序：**先 aiapi 后 nestjs**。aiapi 不依赖 nestjs，反了的话 nestjs 重启后头几分钟 AI 接口是连接拒绝。

### 本方案做了哪些取舍（改配置前先读）

| 决定 | 原因 |
|---|---|
| `network_mode: host` | 容器与宿主共用 localhost → `DB_HOST=localhost` 与 `AI_API_URL=localhost:8000` 都不用改。代价是 8000 暴露在所有网卡，靠第 4 步的防火墙兜 |
| 单进程，不加 `--workers` | 限流器是进程内存态（`core/rate_limiter.py` 的 `_rate_store`），多 worker 会把 10/min 放大成「每 worker 10/min」 |
| `.env` 走 `env_file` 而非 `COPY` | `.dockerignore` 已排除 `.env`；`config.py` 用 `load_dotenv(override=False)`，环境变量优先，注入生效 |
| 绑 `0.0.0.0`（而非裸机方案说的 `127.0.0.1`） | 容器内绑 loopback 则端口映射/宿主网络都收不到 |
| 基础镜像 `python:3.14-slim` | 对齐开发机 venv 的 3.14.3；依赖都有 manylinux wheel，无需 gcc |

想要**由配置声明**（而不是防火墙）保证「8000 只对本机可见」，改用 `docker-compose.yml` 末尾
注释里的桥接方案：`ports: 127.0.0.1:8000:8000` + `DB_HOST=host.docker.internal`。
**注意它有个前提**：MySQL 的用户授权按来源主机判定，宿主上的 `root@localhost` 不接受来自
docker 网桥（172.17.0.0/16）的连接，需要额外授一个只读账号 —— 否则容器能起来但一查库就 500。

### 运维注意

- **`docker compose config` 会把 `env_file` 解析后的真实密钥打印到终端**，别在共享终端 / CI 日志里跑它，也别把输出贴出去
- `docker compose up -d --build` 会重建镜像；改了 `app/` 之外的依赖要重新构建才生效
- 升级前先 `curl /health`：`python-multipart` 缺失会让**整个服务**起不来（不只是识别接口）
