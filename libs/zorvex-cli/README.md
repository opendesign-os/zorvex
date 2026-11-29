# zorvex-cli

[Zorvex](https://github.com/opendesign-os/zorvex) 的命令行工具。Zorvex 是 [LangGraph](https://github.com/langchain-ai/langgraph)
智能体的自托管服务器，提供 LangSmith Agent Server 的 API，LangGraph SDK 以及基于它构建的客户端无需改动即可接入。

## 安装

```bash
uv tool install zorvex-cli    # 或：pip install zorvex-cli
```

服务器 [zorvex-api](https://pypi.org/project/zorvex-api/) 会一起安装。需要 Python 3.12 及以上版本，以及用于本地
PostgreSQL 的 Docker 或 Podman。

## 快速开始

```bash
zorvex new ./my-agent -t react-agent
cd my-agent
uv sync
uv run zorvex dev
```

`zorvex dev` 会在 PostgreSQL 未运行时用容器启动它，然后在 <http://127.0.0.1:2026> 提供项目中的图，代码改动后自动
重载。API 文档位于 <http://127.0.0.1:2026/docs>。首次运行会从 `.env.example` 生成 `.env`：在其中填写
`OPENAI_API_KEY` 或你所用模型服务商的密钥，然后重新启动。

```python
from langgraph_sdk import get_client

client = get_client(url="http://127.0.0.1:2026")
thread = await client.threads.create()
async for part in client.runs.stream(
    thread["thread_id"],
    "my_agent",  # zorvex.json 中图的名字
    input={"messages": [{"role": "user", "content": "12.5 乘以 4 再加 7 等于多少？"}]},
    stream_mode="updates",
):
    print(part.event, part.data)
```

## 命令

| 命令 | 作用 |
|---|---|
| `zorvex new [PATH]` | 从模板创建项目（`-t simple-chatbot` 或 `-t react-agent`） |
| `zorvex dev` | 运行带自动重载的开发服务器，必要时启动 PostgreSQL |
| `zorvex serve` | 运行生产服务器，作为容器的启动命令 |
| `zorvex up [SERVICES]` | 用 Docker 或 Podman Compose 构建并启动 PostgreSQL、Redis 和服务器 |
| `zorvex down` | 停止它们（`-v` 同时删除数据卷） |
| `zorvex validate` | 检查 `zorvex.json` |
| `zorvex db upgrade \| downgrade \| current \| history` | 数据库迁移 |

`zorvex <command> --help` 列出各命令的选项。

**项目。** 除 `new` 外，所有命令都作用于一个项目：当前目录下的 `zorvex.json`，或由 `-c/--config`、
`ZORVEX_CONFIG` 指定的文件。环境变量依次取自：`-e/--env-file` 指定的文件；否则 zorvex.json 的 `env`（相对于它的
文件，或直接写出的变量）；否则 zorvex.json 旁边的 `.env`，缺失时 `dev` 和 `up` 会从 `.env.example` 生成。shell 中
已设置的变量保持原值，因此 `zorvex db` 连接的就是 `zorvex dev` 使用的数据库。`up` 和 `down` 不接受 `-e`。

**`dev` 与 `serve`。**

- `--host`、`--port`：`dev` 默认 `127.0.0.1` 和 `2026`；`serve` 默认 `0.0.0.0` 和 `PORT`，未设置时为 `2026`。
- `--no-reload`（`dev`）：代码改动后不重启。
- `--debug [HOST:]PORT`（`dev`）：在 debugpy 下运行服务器（`pip install 'zorvex-cli[debug]'`），并等待调试器
  连接。未指定主机时为 127.0.0.1；指定其他主机会暴露无鉴权的调试器。
- `--no-db-check`、`-f/--file`（`dev`）：不启动 PostgreSQL，或用另一个 Compose 文件启动它。
- 其余参数传给 uvicorn；与 zorvex 自身选项同名的参数需放在 `--` 之后：
  `zorvex dev --ssl-certfile cert.pem --ssl-keyfile key.pem`。

**容器。** `dev`、`up` 和 `down` 通过 Docker 或 Podman 运行 Compose：用 `ZORVEX_CONTAINER_RUNTIME=docker` 或
`podman` 指定；未设置时，Docker 守护进程在运行则用 Docker，否则用 Podman，都没有则用 Docker。未运行的容器运行时会
用平台的常用命令启动（`docker desktop start`、`open -a Docker`、`podman machine start` 等），失败时 Zorvex 会显示
该命令。Compose 文件是 zorvex.json 旁边的 `docker-compose.yml`，或 `-f` 指定的文件；缺失时 `dev` 和 `up` 会创建它，
连同 `Dockerfile` 和 `.dockerignore`。其中的 PostgreSQL 就是服务器默认连接的数据库，新项目无需任何设置；
`POSTGRES_PORT` 可修改其主机端口，`DATABASE_URI` 需随之修改。

## 了解更多

配置、部署和 API 兼容性见 [Zorvex README](https://github.com/opendesign-os/zorvex#readme)。

基于 [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) 许可发布。
