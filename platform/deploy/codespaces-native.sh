#!/usr/bin/env bash
# Run the existing application directly; avoid duplicate Docker image layers.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
APP="$ROOT/platform"
STATE="$APP/.codespaces-runtime"
PY="$STATE/venv/bin/python"
ACTION="${1:-start}"
fail() { echo "[traffic] $*" >&2; exit 1; }
owned_pid() {
  [[ -f "$STATE/server.pid" ]] || return 1
  read -r PID < "$STATE/server.pid"
  [[ "$PID" =~ ^[0-9]+$ && -r "/proc/$PID/cmdline" ]] || return 1
  local cmdline
  cmdline="$(tr '\0' ' ' < "/proc/$PID/cmdline")"
  [[ "$cmdline" == *"$PY -m uvicorn "* ]]
}
ready() {
  for ((attempt=0; attempt<90; attempt++)); do
    if curl --fail --silent --max-time 3 http://127.0.0.1:10000/api/ready >/dev/null; then
      echo "[traffic] 平台已就绪。PORTS 手动添加 10000，保持 Private。"
      echo "http://localhost:10000/overview"
      return
    fi
    owned_pid || { tail -n 40 "$STATE/server.log"; fail "服务已退出，请检查上方日志。"; }
    sleep 2
  done
  fail "服务就绪超时，请运行 bash platform/deploy/codespaces-native.sh logs。"
}
start() {
  [[ -x "$PY" && -f "$APP/frontend/dist/index.html" ]] || fail "请先运行 bash platform/deploy/codespaces-native.sh setup。"
  if ! owned_pid; then
    echo "[traffic] 启动 Python 服务，日志位于 platform/.codespaces-runtime/server.log"
    export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
    export APP_REVISION="$(git -C "$ROOT" rev-parse HEAD)"
    nohup "$PY" -m uvicorn --app-dir "$APP/backend" app:app --host 0.0.0.0 --port 10000 > "$STATE/server.log" 2>&1 < /dev/null &
    echo "$!" > "$STATE/server.pid"
  fi
  ready
}
case "$ACTION" in
  setup)
    echo "[traffic] 使用原生运行方式，不启动 Docker，不重新训练模型。"
    df -h "$APP"
    command -v npm >/dev/null || fail "缺少 Node/npm，请更新代码并重建开发容器。"
    cd "$ROOT"
    git lfs install --local
    GIT_LFS_SKIP_SMUDGE=0 git lfs pull --include="platform/traffic-accident-platform-windows.zip" --exclude=""
    python3 "$APP/deploy/extract_assets.py"
    mkdir -p "$STATE"
    [[ -x "$PY" ]] || python3 -m venv "$STATE/venv"
    "$PY" -m pip install --no-cache-dir -r "$APP/backend/requirements.txt" -r "$APP/backend/requirements-ml.txt"
    (cd "$APP/frontend" && npm ci --no-audit --no-fund && npm run build)
    if owned_pid; then kill "$PID"; for ((i=0;i<15;i++)); do owned_pid || break; sleep 1; done; fi
    start
    ;;
  start) start ;;
  stop)
    if owned_pid; then kill "$PID"; fi
    echo "[traffic] 已请求停止应用。演示结束后仍需在 GitHub Stop codespace。"
    ;;
  logs) [[ -f "$STATE/server.log" ]] || fail "服务尚未启动。"; tail -n 80 "$STATE/server.log" ;;
  doctor) df -h "$APP"; echo "[traffic] Python / Node"; python3 --version; node --version; curl --max-time 5 -i http://127.0.0.1:10000/api/ready ;;
  *) fail "用法：bash platform/deploy/codespaces-native.sh {setup|start|stop|logs|doctor}" ;;
esac
