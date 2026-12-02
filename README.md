# AI API（Python / FastAPI）

AI 账单统计助手（**LangChain + LangGraph** 编排 DeepSeek 工具循环 + echarts 图表）。**aiapi 只负责查询**：用户信息由 `nestjs-api` 转发过来（`X-User-*` 头 + 共享 `AI_INTERNAL_KEY`），aiapi 根据转发的权限信息判断，**不再校验 JWT**。

📖 完整逻辑与用法说明见 **[docs/AI_API.md](docs/AI_API.md)**。

## 请求流

```
前端 (admin / chat-window / Flutter)
  → POST /api/ai/chat (nestjs:3000)     JWT 鉴权 + 查 user.enabled + 10/min 限流
  → 转发 X-User-Id/X-User-Code/X-User-Mobile/X-User-Enabled + X-Ai-Internal-Key
  → POST /aiapi/ai/chat (aiapi:8000)    校验密钥 + enabled + 按 user_id 过滤账单 + DeepSeek 流式
  → text/plain 纯文本流 → nestjs 原样 pipe 回前端
```

## 接口

- `POST /aiapi/ai/chat`：`text/plain` 流式对话（请求体 AI SDK v4 `{messages:[{role,parts:[{type,text}]}]}`，≤50 条、单条 ≤5000 字符）。图表以 `<<<chart>>>{echarts json}<<<end>>>` 标记内嵌。
- `POST /aiapi/bill/parse-image|parse-voice`：记一笔的拍照 / 语音识别（multipart，10/min 限流）。
- `GET /health`：健康检查 `{"status":"ok"}`。

错误：401 缺用户头/密钥无效、403 用户被禁用、429 限流（10/min/用户）、空消息 → 200「消息不能为空」。

## 启动

```bash
cd aiapi
.venv/Scripts/pip install -r requirements.txt
# 开发（--reload 自动重启）
.venv/Scripts/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
# 或
.venv/Scripts/python -m app.main
```

## 配置（`.env`）

`AIApi_PORT`（默认 8000）、`DB_*`、`DEEPSEEK_API_KEY`/`DEEPSEEK_BASE_URL`/`DEEPSEEK_MODEL`、`AI_INTERNAL_KEY`（与 nestjs `.env` 一致；**空 = 开发模式放行**，生产必须配置）。缺失键回退读 `../nestjs-api/.env`。

## 测试

```bash
.venv/Scripts/python -m pytest -q   # 39 passed
```


# 部署构建指南

```bash
docker build -t aiapi:latest .

# 运行（密钥用 --env-file 注入，绝不写进镜像）
#   AIApi_PORT=8000 时端口映射与容器内一致；
#   若 .env 里 AIApi_PORT 是别的值，-p 和容器端口都要跟着改

  docker run -d \
  --name aiapi \
  -p 8000:8000 \
  --add-host host.docker.internal:host-gateway \
  -v /var/www/.env:/app/.env:ro \
  --restart unless-stopped \
  aiapi:latest

# 验证（健康检查 + 一次真请求）
curl -s http://localhost:8000/health
# {"status":"ok"}

KEY="<与 nestjs 一致的 AI_INTERNAL_KEY>"
curl -N -X POST http://localhost:8000/aiapi/ai/chat \
  -H "Content-Type: application/json; charset=utf-8" \
  -H "X-User-Id: annod" -H "X-User-Enabled: Y" \
  -H "X-Ai-Internal-Key: $KEY" \
  -d '{"messages":[{"role":"user","parts":[{"type":"text","text":"本月支出按平台统计一下"}]}]}'
  ```
