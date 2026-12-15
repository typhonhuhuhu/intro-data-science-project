#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NAME=traffic-platform-codespaces
IMAGE=traffic-platform-codespaces:local
LABEL=io.traffic-platform.codespaces
ACTION="${1:-start}"

fail() { echo "[traffic] $*" >&2; exit 1; }
docker_ready() {
  for ((attempt=0; attempt<60; attempt++)); do
    if docker info >/dev/null 2>&1; then return; fi
    sleep 2
  done
  fail "Docker 未就绪。请查看 Codespaces 创建日志，修复后重试本命令。"
}
exists() { docker container inspect "$NAME" >/dev/null 2>&1; }
owned() {
  [[ "$(docker inspect --format "{{ index .Config.Labels \"$LABEL\" }}" "$NAME")" == "$ROOT" ]] ||
    fail "同名容器属于其他目录，未修改它。请先检查 docker ps -a。"
}
ready() {
  for ((attempt=0; attempt<150; attempt++)); do
    if curl --fail --silent --max-time 3 http://127.0.0.1:10000/api/ready >/dev/null; then
      echo "[traffic] 平台已就绪，打开 PORTS 面板中的 10000 端口，进入 /overview。"
      if [[ -n "${CODESPACE_NAME:-}" && -n "${GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN:-}" ]]; then
        echo "https://${CODESPACE_NAME}-10000.${GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN}/overview"
      else
        echo "http://localhost:10000/overview"
      fi
      return
    fi
    sleep 2
  done
  docker logs --tail 60 "$NAME" >&2
  fail "平台未通过就绪检查。修复后运行 bash platform/deploy/codespaces.sh start。"
}
start() {
  docker image inspect "$IMAGE" >/dev/null 2>&1 || fail "镜像不存在，请先运行 bash platform/deploy/codespaces.sh setup。"
  if exists; then
    owned
    docker start "$NAME" >/dev/null
  else
    docker run -d --name "$NAME" --label "$LABEL=$ROOT" --restart unless-stopped \
      --memory 2g --cpus 2 -p 10000:10000 "$IMAGE" >/dev/null
  fi
  ready
}

case "$ACTION" in
  setup)
    docker_ready
    cd "$ROOT"
    echo "[traffic] 下载真实模型资产。首次初始化需要下载约 1 GB，并构建 Linux 镜像。"
    git lfs install --local
    GIT_LFS_SKIP_SMUDGE=0 git lfs pull --include="platform/traffic-accident-platform-windows.zip" --exclude=""
    python3 platform/deploy/extract_assets.py
    docker build --build-arg "APP_REVISION=$(git rev-parse HEAD)" -t "$IMAGE" platform
    if exists; then owned; docker rm -f "$NAME" >/dev/null; fi
    start
    ;;
  start) docker_ready; start ;;
  stop) docker_ready; if exists; then owned; docker stop "$NAME" >/dev/null; fi
    echo "[traffic] 服务已停止。请同时在 GitHub Codespaces 菜单选择 Stop codespace，结束计算用量。" ;;
  logs) docker_ready; exists || fail "服务容器尚未创建。"; owned; docker logs --tail 100 "$NAME" ;;
  *) fail "用法：bash platform/deploy/codespaces.sh {setup|start|stop|logs}" ;;
esac
