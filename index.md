```
├── app/
│   ├── __init__.py
│   ├── main.py                 # 纯入口：创建 app，挂载路由，配置中间件
│   ├── config.py               # 全局配置 (Settings)
│   ├── dependencies.py         # 全局依赖 (如 Agent 单例, 数据库连接池)
│   │
│   ├── api/                    # 👈 【新增】API 接口层
│   │   ├── __init__.py
│   │   ├── deps.py             # API 专用依赖 (如获取当前用户, 分页参数)
│   │   ├── schemas.py          # API 请求/响应 Pydantic 模型
│   │   └── endpoints/          # 路由拆分
│   │       ├── __init__.py
│   │       ├── chat.py         # 对话接口 (/api/v1/chat)
│   │       ├── agent.py        # Agent 管理接口 (/api/v1/agents)
│   │       └── system.py       # 系统接口 (/health, /metrics)
│   │
│   ├── agent/                  # Agent 核心逻辑 (与 API 无关)
│   │   ├── __init__.py
│   │   ├── graph.py            # LangGraph 状态图
│   │   ├── nodes.py            # 节点逻辑
│   │   ├── state.py            # 内部状态定义
│   │   └── tools.py            # 工具定义
│   │
│   └── services/               # 业务服务层 (数据库操作, 外部 API 调用)
│       ├── __init__.py
│       └── memory.py           # 记忆管理
│
├── tests/                      # 测试用例
├── .env                        # 环境变量
├── requirements.txt            # 依赖列表
└── README.md
```