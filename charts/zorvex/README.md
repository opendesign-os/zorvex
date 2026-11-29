# Zorvex Helm chart

把 Zorvex 项目镜像部署到 Kubernetes，同一个镜像分成两个 Deployment：

- **api**（`WORKER_COUNT=0`）：在 Service 和可选的 Ingress 之后提供 HTTP API，并把 run 放入队列。
- **worker**：执行队列中的 run，每个 Pod 同时执行 `loops × jobs` 个；除探针外不接收任何请求。

API 随客户端规模扩缩（可选的 CPU HPA），worker 随队列长度扩缩（可选的 KEDA ScaledObject）。正在停止的 worker 最多等待
`worker.drainSeconds`，让 run 到达下一个 step 边界后交还队列，由其他 worker 从最近的 checkpoint 继续。

## 前提

- Kubernetes 1.27 及以上。
- 项目镜像，用 `zorvex new` 或 `zorvex up` 生成的 `Dockerfile` 构建，以 UID 10001 运行。
- chart 之外的 PostgreSQL（store 带索引时需要 pgvector）和 Redis 5 及以上：托管服务，或
  [CloudNativePG](https://cloudnative-pg.io/) 等 operator。
- worker 自动扩缩需要 [KEDA](https://keda.sh/) 2.12 及以上；`podMonitor` 需要 Prometheus Operator。

## 安装

```bash
helm install my-agent ./charts/zorvex \
  --set image.repository=ghcr.io/acme/my-agent --set image.tag=1.0.0 \
  --set databaseUri=postgresql://zorvex:secret@pg:5432/zorvex \
  --set redisUri=redis://redis:6379/0 \
  --set-string secretEnv.OPENAI_API_KEY=sk-...
```

也可以把 `DATABASE_URI`、`REDIS_URI` 及其他敏感设置放在自己的 Secret 中，并把 `existingSecret` 设为它的名字。

数据库迁移由 API Pod 启动时依次执行，worker 会等待迁移完成。

## 取值

| 取值 | 默认 | 说明 |
|---|---|---|
| `image.repository` | 必填 | 项目镜像 |
| `image.tag` | chart 的 appVersion | |
| `databaseUri`、`redisUri` | | 写入 chart 自带的 Secret；设置了 `existingSecret` 时不用 |
| `existingSecret` | | 含 `DATABASE_URI`、`REDIS_URI` 及其他设置的 Secret，作为环境变量加载 |
| `secretEnv` | `{}` | 写入 chart 自带 Secret 的其他敏感设置 |
| `env` | `LOG_FORMAT: json` | 两种角色共用的设置；`api.env` 与 `worker.env` 按角色追加 |
| `port` | `2026` | 服务器监听端口 |
| `api.replicas` | `2` | 未开启 `api.autoscaling.enabled` 时生效 |
| `api.autoscaling` | 关闭 | 基于 CPU 的 HPA |
| `worker.replicas` | `2` | 未开启 KEDA 时生效 |
| `worker.loops`、`worker.jobs` | `3`、`10` | 即 `WORKER_COUNT` 与 `N_JOBS_PER_WORKER`：每个 Pod 同时执行 `loops × jobs` 个 run |
| `worker.drainSeconds` | `30` | 即 `WORKER_DRAIN_TIMEOUT`；Pod 的优雅停止时间比它多 30 秒 |
| `worker.autoscaling.keda` | 关闭 | worker 数量 =（等待中 + 执行中的 run）/ `loops × jobs`，数据取自 API 的 `/metrics?format=json`；设置 `prometheusServerAddress` 时改从 Prometheus 读取 |
| `<role>.podDisruptionBudget` | `minAvailable: 1` | 按角色设置 |
| `<role>.resources`、`nodeSelector`、`tolerations`、`affinity`、`topologySpreadConstraints`、`priorityClassName`、`podAnnotations`、`podLabels` | | 按角色设置 |
| `service`、`ingress` | ClusterIP、关闭 | API 的 Service 与 Ingress |
| `serviceAccount` | 创建 | |
| `podSecurityContext`、`securityContext` | 非 root（10001）、只读根文件系统、无 capabilities | `/tmp` 挂载 emptyDir |
| `startupProbe` | 5 秒 × 60 次 | 覆盖启动时等待迁移的时间（`STARTUP_TIMEOUT_SECONDS`，270 秒） |
| `podMonitor` | 关闭 | 抓取两种角色的 `/metrics` |
