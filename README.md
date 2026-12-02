# Zorvex

[![PyPI](https://img.shields.io/pypi/v/zorvex-cli)](https://pypi.org/project/zorvex-cli/)
[![CI](https://github.com/opendesign-os/zorvex/actions/workflows/ci.yml/badge.svg)](https://github.com/opendesign-os/zorvex/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://www.apache.org/licenses/LICENSE-2.0)

Zorvex 是 [LangGraph](https://github.com/langchain-ai/langgraph) 智能体的自托管服务器。它提供与 LangSmith Agent
Server 相同的 HTTP API，LangGraph SDK 以及基于它构建的客户端无需改动即可接入；数据存放在你自己的 PostgreSQL 中，
不需要许可证密钥。

- **Agent Server API**：assistant 及其版本，thread 及其状态与历史，后台、流式、阻塞等待三种 run，cron 与 store，
  行为与 `langgraph-api` 0.19 一致。
- **流式输出**：通过 SSE 提供 SDK 的全部流模式（含 `tools` 与 `lifecycle`）；可续流（`stream_resumable`、
  `Last-Event-ID`、`checkpoint_id`）；可只看某一段对话（`namespace`）；thread 流；以及基于 SSE 和 WebSocket 的
  Agent Protocol v2 事件流。
- **人机协作**：interrupt，用 `Command` 恢复（`strict_resume` 会拒绝回答已不在等待的 interrupt），修改状态，
  从任意 checkpoint 发起 run。
- **互操作**：把部署内的 assistant 作为 MCP 服务器（`/mcp`）和 A2A 智能体（`/a2a/{assistant_id}`）对外提供。
- **运维能力**：自定义鉴权、自定义路由、webhook、thread 与 store 的 TTL、store 语义检索（pgvector）、run 优先级、
  静态数据加密、自带 checkpointer 与 store、OpenTelemetry 链路追踪和 Prometheus 指标。
- **横向扩展**：配置 Redis 后，run 交给 worker 执行，worker 可与 API 分开部署。正在停止的 worker 会在 step 边界
  把 run 交给其他 worker，异常退出的 worker 上的 run 会被重新领取；两种情况都从最近的 checkpoint 继续执行。

## 快速开始

需要 Python 3.12 及以上版本，以及用于本地 PostgreSQL 的 Docker 或 Podman。

```bash
uv tool install zorvex-cli            # 或：pip install zorvex-cli
zorvex new ./my-agent -t react-agent
cd my-agent
uv sync
uv run zorvex dev
```

`zorvex dev` 会在 PostgreSQL 未运行时用容器启动它，然后在 <http://127.0.0.1:2026> 提供项目中的图，代码改动后自动
重载。API 文档位于 <http://127.0.0.1:2026/docs>。首次运行会从 `.env.example` 生成 `.env`，在其中填写
`OPENAI_API_KEY` 或你所用模型服务商的密钥。

用 LangGraph SDK 调用（`pip install langgraph-sdk`）：

```python
import asyncio

from langgraph_sdk import get_client


async def main() -> None:
    client = get_client(url="http://127.0.0.1:2026")
    thread = await client.threads.create()
    async for part in client.runs.stream(
        thread["thread_id"],
        "my_agent",  # zorvex.json 中图的名字
        input={"messages": [{"role": "user", "content": "12.5 乘以 4 再加 7 等于多少？"}]},
        stream_mode="updates",
    ):
        print(part.event, part.data)


asyncio.run(main())
```

## `zorvex` 命令

`zorvex new`、`dev`、`serve`、`up`、`down`、`validate` 和 `db` 各自的用途与选项见
[zorvex-cli README](libs/zorvex-cli/README.md)，也可以用 `zorvex <command> --help` 查看。

## 配置

项目由 `zorvex.json` 描述。它采用 LangGraph `langgraph.json` 中与运行相关的键，不包含 `python_version`、
`dockerfile_lines` 这类构建镜像用的键：

```json
{
  "dependencies": ["./src"],
  "graphs": {
    "my_agent": "./src/my_agent/graph.py:graph"
  },
  "env": ".env",
  "auth": { "path": "./src/my_agent/auth.py:auth" },
  "http": { "cors": { "allow_origins": ["https://app.example.com"] } },
  "store": { "index": { "dims": 1536, "embed": "openai:text-embedding-3-small" } },
  "checkpointer": { "ttl": { "strategy": "delete", "default_ttl": 10080 } }
}
```

| 键 | 作用 |
|---|---|
| `graphs` | 每个图的名字和 `file.py:variable`：已编译的图，或构建图的工厂函数 |
| `dependencies` | 加载图之前加入 `sys.path` 的目录 |
| `env` | 一个 `.env` 文件，或直接写出的变量 |
| `auth.path` | 一个 `langgraph_sdk.Auth`：识别调用方，并决定其可读写的内容 |
| `http` | 自定义路由（`app`）、CORS、run 可见的请求头、各项 `disable_*` 开关、`mount_prefix` |
| `store` | 语义检索索引（需要 pgvector）、条目 TTL、按用户属性共享的命名空间（`scopes`）；或用 `path` 指定自己的 `BaseStore` |
| `checkpointer` | thread TTL（分钟）、序列化器、durability；或用 `path` 指定自己的 `BaseCheckpointSaver` |
| `encryption.path` | 对静态数据加密的 LangGraph `CipherProtocol`，例如内置的 `zorvex_api.core.encryption:aes_gcm` |
| `webhooks` | 允许 run 回调的 URL，以及回调携带的请求头 |
| `priority.path` | 为每个 thread 给出 run 优先级的回调 |
| `ui` | 图的生成式 UI 组件 |

每个对象都拒绝未知的键，拼错的键会让服务器无法启动；可以先用 `zorvex validate` 检查。

服务器从环境变量读取设置，常用的有：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `DATABASE_URI` | `postgresql://postgres:postgres@localhost:5432/zorvex` | PostgreSQL，libpq URL 格式 |
| `DATABASE_POOL_SIZE` | `20` | 服务器两个连接池（自身数据表、LangGraph 的 checkpointer 与 store）各自的最大连接数 |
| `REDIS_URI` | 未设置 | Redis 5.0 及以上；设置后可运行多个实例，run 交给 worker 执行 |
| `ZORVEX_CONFIG` | `zorvex.json` | 项目配置文件 |
| `RUN_MIGRATIONS_ON_STARTUP` | `true` | 启动时执行数据库迁移；为 `false` 时等待迁移完成 |
| `STARTUP_TIMEOUT_SECONDS` | `270` | 启动时等待其他实例迁移或 `zorvex db upgrade` 的最长时间 |
| `WORKER_COUNT` | `3` | 本实例的 worker 循环数；`0` 表示只提供 API，run 由其他实例执行 |
| `N_JOBS_PER_WORKER` | `10` | 每个 worker 循环同时执行的 run 数 |
| `WORKER_DRAIN_TIMEOUT` | `30` | 实例停止时等待 run 到达 step 边界的秒数 |
| `BG_JOB_TIMEOUT_SECS` | `3600` | 单个 run 的最长执行时间 |
| `HTTP_MAX_REQUEST_BODY_BYTES` | 300 MiB | 超过该大小的请求体返回 413；`0` 表示不限制 |
| `LANGGRAPH_API_URL` | 未设置 | 部署的公开地址，用于 A2A agent card 与 OpenAPI 文档 |
| `ZORVEX_ENCRYPTION_KEYS` | 未设置 | 内置加密的密钥：逗号分隔的 `id:base64-key`，第一个用于加密新数据 |
| `ZORVEX_WEBHOOK_SECRET` | 未设置 | 按 Standard Webhooks 规范签名 webhook（`whsec_...`） |
| `LOG_LEVEL`、`LOG_FORMAT` | `INFO`、`console` | 对接日志收集时用 `LOG_FORMAT=json` |
| `OTEL_TRACES_EXPORTER` | `none` | `otlp` 或 `console`，配合标准的 `OTEL_*` 变量 |

全部设置及其默认值见 [`settings.py`](libs/zorvex-api/src/zorvex_api/settings.py)。

## 部署

- **Docker**：`zorvex new` 创建的项目自带 `Dockerfile` 和 `docker-compose.yml`；`zorvex up --wait` 构建镜像并与
  PostgreSQL 一起启动。容器内用 `zorvex serve` 运行服务器。
- **鉴权**：未配置 `auth.path` 时，所有请求都视为同一个匿名用户。在服务器对他人可达之前务必配置。
- **多实例**：让各实例连接同一个 PostgreSQL 和同一个 Redis（`REDIS_URI`）。run 以数据库时钟上的租约排队交给
  worker，任何实例都能提供流。正在停止的实例会在下一个 step 边界交还 run；异常退出的实例，其 run 在租约到期后被
  重新领取。两种情况下，接手的 worker 都从 run 最近的 checkpoint 继续，不会重复应用 input。
- **API 与 worker 分离**：`WORKER_COUNT=0` 让实例只提供 API。API 随客户端规模扩缩，worker 随队列长度扩缩；
  图里出现阻塞或内存暴涨，受影响的只是 worker，不会拖垮 API。
- **Kubernetes**：[Helm chart](charts/zorvex) 把项目镜像部署为 API 与 worker 两个 Deployment，包含探针、
  PodDisruptionBudget，以及可选的、按队列长度扩缩 worker 的 KEDA 配置。
- **数据库迁移**：服务器启动时执行迁移，同时启动的多个实例依次进行。副本较多时，可以设置
  `RUN_MIGRATIONS_ON_STARTUP=false`，每次发布单独执行一次 `zorvex db upgrade`，实例会等待它完成。
- **静态数据加密**：配置 `encryption.path` 后，checkpoint、run 的输入与 context、thread 的 values 与 interrupts、
  run 的错误和 cron payload 都会加密；metadata 仍可检索，但 thread values 不能再被检索。assistant 的 config 与
  context、store 条目不加密。
- **探针**：`/ok` 用于存活检查（`/ok?check_db=1` 还会检查 PostgreSQL 与 Redis），`/info` 返回版本与特性，
  `/metrics` 提供 Prometheus 指标。成功的探针与指标抓取只在 debug 级别记录日志。

## API 兼容性

Zorvex 遵循 LangSmith Agent Server（`langgraph-api` 0.19）的 API：其文档中的端点、请求字段与响应，以及
LangGraph SDK 发出的所有调用。接口规范见 [`docs/openapi.json`](docs/openapi.json)。

context 按 LangGraph 0.6 起的方式处理，与 Agent Server 不同，不与 `config.configurable` 互相镜像：assistant、它的各个
版本和每个 run 各有一列 `context`；run 的 context 是 assistant 的 context 按顶层键合并上 run 自带的，原样交给图的
`runtime.context`，由图的 `context_schema` 决定如何处理未声明的键。`config.configurable` 只带调用方显式传入的值和
服务端的键（`thread_id`、`assistant_id` 等）。

与 Agent Server 不同，store 按用户隔离：store 存放智能体为用户记住的记忆与偏好，每个用户只读写自己的命名空间，
通过 API 与在自己的 run 中（`runtime.store`、工厂函数的 `ServerRuntime`）看到的是同一份数据。客户端与图使用的
命名空间不含作用域，条目实际存放在 `("users", <identity>)` 之下。`store.scopes` 让以某个前缀开头的命名空间在
指定属性相同的用户之间共享，例如 `{"org": ["org_id"]}`。`@auth.on.store` 处理器照常生效，它看到的是加上作用域
之前的命名空间。cron 触发的 run 以最近一次保存（创建或更新）该 cron 的用户身份运行，带着其属性与权限，因此读写
的也是该用户的记忆。与 Agent Server 一样，到点时建不出 run 的那一次跳过，不重试，例如 `multitask_strategy` 为
`reject` 而线程还有 run 在跑；cron 照常在下一个时间触发。

不支持：JavaScript 图；`langgraph_sdk.Encryption` 处理器（加密改用 LangGraph 的 `CipherProtocol`）；LangSmith API
密钥鉴权；A2A 0.3（A2A 端点只支持 A2A 1.0）。LangSmith 控制面（部署、版本、托管式自动扩缩）不在 Zorvex 范围内。

## 开发 Zorvex

```bash
git clone https://github.com/opendesign-os/zorvex.git
cd zorvex
make dev-install    # 安装工作区及其 git hooks
make run            # 用本仓库的 zorvex.json 运行 zorvex dev
```

| 目录 | 内容 |
|---|---|
| `libs/zorvex-api/` | 服务器（FastAPI）及其数据库迁移 |
| `libs/zorvex-cli/` | `zorvex` 命令与项目模板 |
| `charts/zorvex/` | Helm chart：API 与 worker 两个 Deployment |
| `docs/openapi.json` | API 规范，由 `make openapi` 生成 |
| `scripts/` | 导出规范与发布版本检查 |

`make check` 运行 CI 中的检查：格式、lint、类型（ty）、安全（bandit）以及 API 规范；修改 API 后用
`make openapi` 重新生成规范。数据库只有一个基线迁移：修改 `core/orm.py` 后，让 `DATABASE_URI` 指向一个空库，用
`make baseline` 由 ORM 重新生成（Alembic autogenerate），已有的数据库需要重建。`make format` 自动修复能修复的问题，
`make chart`（需要 Docker）按 CI 的方式校验 Helm chart，`make build` 把两个包构建到 `dist/`。`make run` 使用本仓库
`docker-compose.yml` 中的 PostgreSQL。

### 发布

1. 在 `libs/zorvex-api/pyproject.toml` 和 `libs/zorvex-cli/pyproject.toml` 中设置相同的 `version`，并把 zorvex-cli
   对 zorvex-api 的要求改成同一版本（`zorvex-api==X.Y.Z`），两个包总是成对安装。然后执行 `uv lock`。
2. 提交，给该提交打上 `vX.Y.Z` 标签并推送标签。

发布工作流会核对标签、两个版本号以及 zorvex-cli 对 zorvex-api 的版本要求，通过可信发布（GitHub 环境 `zorvex-api` 与 `zorvex-cli`）先后把 zorvex-api 和
zorvex-cli 发布到 PyPI，并创建 GitHub Release。

## 许可证

[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)
