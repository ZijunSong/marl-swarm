#!/usr/bin/env bash
# s3 AReaL Phase-1 环境自举（先在 CPU 任务上验证整条安装链，GPU 冒烟复用缓存）。
# 产物: /tmp/areal_venv（节点本地 venv）+ env_report*.json（落 /mnt 供审计）。
# 设计: third_party/AReaL 持久副本(已打补丁) tar 到 /tmp/AReaL-smoke（避开 .git），
#       官方 vllm 变体安装: cp pyproject.vllm.toml pyproject.toml && uv sync --extra cuda。
set -uo pipefail
TAG="${AREAL_BOOT_TAG:-r1}"
ROOT=/mnt/songzijun/marl-swarm
AREAL_SRC="$ROOT/third_party/AReaL"
SMOKE=/tmp/AReaL-smoke
# r5 教训: df 对不存在的路径回落到当前目录（overlay 根 10G），探针必须先
# mkdir 再 df 真实挂载点。r4 教训: overlay 根只有 10G 装不下全量 venv(~12.5G)
# → venv 优先 /dev/shm（r6 实测 CPU 节点 504G tmpfs）。全量安装只跳 dev 组
# （--no-dev，文档/lint 工具，源码零 import）+ modelopt/deepspeed。
# r6 教训: nvidia-* CUDA 库不可跳——torch 2.10 CUDA wheel 在 import 时
# 就 _preload_cuda_deps，缺库直接 ValueError。
VENV="${AREAL_VENV_DIR:-}"
UV_CACHE=/mnt/songzijun/.cache/uv
MIRROR="<PYPI_MIRROR>"
REPORT_DIR="$ROOT/runs/areal_env"
mkdir -p "$REPORT_DIR" "$UV_CACHE"
REPORT="$REPORT_DIR/bootstrap_${TAG}_$(date +%Y%m%d_%H%M%S).json"
OUT_SYNC_LOG="$REPORT_DIR/uv_sync_${TAG}.log"
step(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }
trap 'step "EXIT rc=$? line=$LINENO tag=$TAG"' EXIT

step "STAGE 0: source preflight"
[ -f "$AREAL_SRC/pyproject.vllm.toml" ] || { echo "FATAL: locked AReaL clone missing"; exit 1; }
grep -q "marl_step_preprocess" "$AREAL_SRC/areal/trainer/rl_trainer.py" \
  || { echo "FATAL: rl_trainer.py not patched in persistent clone"; exit 1; }
[ -f "$ROOT/configs/areal/webshop_2gpu_smoke.yaml" ] || { echo "FATAL: configs missing"; exit 1; }
# venv 目录探测: 候选按优先级, 第一个空闲 >=9G 的真实挂载点胜出
if [ -z "$VENV" ]; then
  for d in /dev/shm /var/tmp /tmp /data /disk1 /home; do
    [ -d "$d" ] || continue
    mkdir -p "$d/.venv_probe_r6" 2>/dev/null && rmdir "$d/.venv_probe_r6" 2>/dev/null
    FREE_KB=$(df -Pk "$d" 2>/dev/null | awk 'NR==2{print $4}')
    [ -n "$FREE_KB" ] && [ "$FREE_KB" -ge 9437184 ] && { VENV="$d/areal_venv"; break; }
  done
fi
[ -n "$VENV" ] || { df -h /dev/shm /var/tmp /tmp 2>&1; echo "FATAL: no venv dir with >=9G free"; exit 1; }
mkdir -p "$VENV"
df -h "$VENV" | tee /dev/stderr
step "STAGE 0 OK (patched clone + configs visible; venv at $VENV)"

step "STAGE 1: uv + job-local AReaL copy"
python3 -m pip install -q -i "$MIRROR" uv 2>&1 | tail -2 || true
command -v uv >/dev/null || export PATH="$PATH:$HOME/.local/bin"
uv --version || { echo "FATAL: uv unavailable"; exit 1; }
rm -rf "$SMOKE" "$VENV"
mkdir -p /tmp/AReaL-smoke
tar -C "$AREAL_SRC" --exclude=.git -cf - . | tar -C "$SMOKE" -xf -
cp "$SMOKE/pyproject.vllm.toml" "$SMOKE/pyproject.toml"
cp "$SMOKE/uv.vllm.lock" "$SMOKE/uv.lock"
grep -q "marl_step_preprocess" "$SMOKE/areal/trainer/rl_trainer.py" \
  || { echo "FATAL: tar copy lost the patch"; exit 1; }
# r2→r3: pytorch-cu129 索引集群不可达（r1 实证）→ 删整个 [[tool.uv.index]] 块
# 和 torch 系空源键（r2 教训: 剥行会留下无名 explicit 索引，uv schema 拒绝；
# 空列表源键也会被 uv 拒: "Must provide at least one source"）。
# 补丁后的 pyproject 已用 uv 本体 --dry-run 全量验证（torch==2.10.0/vllm==0.19.1
# /transformers==5.7.0 全解析、无 megatron）。
python3 - "$SMOKE/pyproject.toml" <<'PYEOF'
import sys
p = sys.argv[1]
lines = open(p).readlines()
out, i = [], 0
while i < len(lines):
    l = lines[i]
    s = l.strip()
    if s == "[[tool.uv.index]]":
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].startswith("["):
            i += 1
        continue
    if s in ("torch = [", "torchaudio = [", "torchvision = ["):
        while i < len(lines) and lines[i].strip() != "]":
            i += 1
        i += 1
        continue
    out.append(l)
    i += 1
open(p, "w").write("".join(out))
txt = "".join(out)
assert "pytorch-cu129" not in txt and "explicit = true" not in txt
assert "torch = [" not in txt
print("pyproject patched: index block removed, torch sources default")
PYEOF
step "STAGE 1 OK (vllm variant swapped, patch intact, torch source localized)"

step "STAGE 2: uv sync (vllm+tms+kernels extras; megatron github 源不进冒烟路径)"
cd "$SMOKE"
export UV_PROJECT_ENVIRONMENT="$VENV"
export UV_CACHE_DIR="$UV_CACHE"
export UV_DEFAULT_INDEX="$MIRROR"
export UV_INDEX_URL="$MIRROR"
# r3 教训三连: (a) `uv sync | tail` 缓冲到流结束、中途像卡死 → 落盘全量日志+心跳
# (心跳只报 /tmp venv 体积, /mnt 缓存的 du 在 juiceFS 上 >2min 不可用);
# (b) uv 默认 30s HTTP 超时掐断慢镜像流 → UV_HTTP_TIMEOUT=300;
# (c) 镜像上 deepspeed-0.18.9 归档截断(两次同 byte 3846656 死) →
#     modelopt[hf]/deepspeed 是 FSDP+vllm 路径零 import 的赘肉(源码 grep 实证),
#     --no-install-package 跳装跳下载, 锁不动。
export UV_HTTP_TIMEOUT=300
export UV_HTTP_RETRIES=8
# r6 教训: torch 2.10 CUDA wheel 在 import torch 时就 _preload_cuda_deps
# (libcudart/libcublasLt...)——nvidia 库不能跳。/dev/shm 实测 504G tmpfs，
# 全量 venv(~12.5G) 无压力 → 只跳 dev 组(文档/lint) + modelopt/deepspeed。
run_sync() {  # $1 = log path
  local t0=$(date +%s)
  uv sync --extra vllm --extra tms --extra kernels --no-dev \
      --no-install-package nvidia-modelopt --no-install-package deepspeed \
      > "$1" 2>&1 &
  local pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    echo "[hb $(date '+%H:%M:%S')] uv sync alive; elapsed=$(( $(date +%s) - t0 ))s venv: $(du -sh "$VENV" 2>/dev/null | cut -f1)"
    sleep 60
  done
  wait "$pid"
}
set +e
run_sync "$OUT_SYNC_LOG"; RC=$?
if [ "$RC" != "0" ]; then
  step "uv sync failed rc=$RC — retry (log tail:)"
  tail -15 "$OUT_SYNC_LOG" 2>/dev/null
  run_sync "$OUT_SYNC_LOG.retry"; RC=$?
fi
set -uo pipefail
[ "$RC" = "0" ] || { echo "FATAL: uv sync failed rc=$RC (logs: $OUT_SYNC_LOG*)"; exit 1; }
tail -8 "$OUT_SYNC_LOG"
step "STAGE 2 OK"

step "STAGE 3: import + probe checks (venv python)"
PY="$VENV/bin/python"
$PY -c "
import areal, torch, transformers
print('areal   ', areal.__file__)
print('torch   ', torch.__version__)
print('transf  ', transformers.__version__)
print('cuda    ', torch.cuda.is_available())
" || { echo "FATAL: core imports failed"; exit 1; }
# CPU 节点无 GPU: vllm import 允许告警不判死（GPU 冒烟任务严格复核）
$PY -c "import vllm; print('vllm    ', vllm.__version__)" \
  || echo "WARN: vllm import failed on CPU node (deferred to GPU smoke)"
$PY -c "
src = open('/tmp/AReaL-smoke/areal/trainer/rl_trainer.py').read()
assert 'marl_step_preprocess' in src, 'patch lost in venv-linked source'
print('patched rl_trainer.py OK (venv-linked copy)')
" || exit 1
# hydra 仓库外路径探针（生产形态: sanitize 副本写运行目录、覆盖项解析）
$PY - "$ROOT" <<'PYEOF' || { echo "FATAL: hydra probe failed"; exit 1; }
import importlib.util, os, sys
root = sys.argv[1]
sys.path.insert(0, "/tmp/AReaL-smoke")
spec = importlib.util.spec_from_file_location(
    "marl_train", root + "/src/marl/backends/areal/train.py")
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)
import yaml
raw = yaml.safe_load(open(root + "/configs/areal/webshop_2gpu_smoke.yaml"))
sanitized = train.sanitize_areal_yaml(raw)
os.makedirs("/tmp/areal_run_probe", exist_ok=True)
out = "/tmp/areal_run_probe/sanitized.yaml"
yaml.safe_dump(sanitized, open(out, "w"), sort_keys=False)
from areal.api.cli_args import PPOConfig, load_expr_config
config, _ = load_expr_config(
    ["--config", out, "experiment_name=probe-node", "trial_name=cpu", "seed=17"],
    PPOConfig)
assert config.experiment_name == "probe-node" and config.seed == 17
assert config.actor.loss_aggregation == "token_mean"
assert config.actor.eps_clip == 0.2
# r7 实证: load_expr_config 后 kl_ctl 仍是 float（dataclass 化在 PPOTrainer
# init 阶段），双形态读取
_kl = config.actor.kl_ctl
assert (_kl.horizon if hasattr(_kl, "horizon") else float(_kl)) == 0.0
assert config.cluster.n_gpus_per_node == 2
assert config.actor.path == "/mnt/songzijun/models/Qwen3-4B-Instruct-2507"
problems = train.validate_frozen_settings(config)
assert not problems, problems
print("hydra probe OK: out-of-repo path, overrides, frozen settings all pass")
PYEOF
# marl 全量测试（venv 内跑，验证 AReaL 真包在场时回归仍绿）
# r8 教训: --no-dev 砍掉了 pytest，"No module named pytest" 被管道吞掉、
# STAGE 3 照常 OK——验证步骤必须显式装 pytest 且退出码判死。
cd "$ROOT"
uv pip install --python "$PY" pytest -q \
  || { echo "FATAL: pytest install failed"; exit 1; }
$PY -m pytest tests/ -q > "$REPORT_DIR/pytest_${TAG}.log" 2>&1
RC=$?
tail -3 "$REPORT_DIR/pytest_${TAG}.log"
[ "$RC" = "0" ] || { echo "FATAL: pytest regression failed rc=$RC"; exit 1; }
step "STAGE 3 OK"

step "STAGE 4: env report"
$PY - "$REPORT" "$TAG" <<'PYEOF'
import json, platform, subprocess, sys
rep = {
    "tag": sys.argv[2],
    "python": platform.python_version(),
}
import areal, torch, transformers, vllm
rep["areal_source"] = "/tmp/AReaL-smoke (copy of third_party/AReaL, patched)"
rep["torch"] = torch.__version__
rep["transformers"] = transformers.__version__
rep["vllm"] = vllm.__version__
rep["cuda_available"] = torch.cuda.is_available()
rep["n_gpu"] = torch.cuda.device_count() if torch.cuda.is_available() else 0
try:
    rep["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version",
                                    "--format=csv,noheader"],
                                   capture_output=True, text=True,
                                   timeout=20).stdout.strip() or None
except Exception as e:
    rep["driver"] = f"unavailable: {e}"
json.dump(rep, open(sys.argv[1], "w"), indent=2)
print(json.dumps(rep, indent=2))
PYEOF
step "bootstrap DONE — report at $REPORT"
echo "AREAL_BOOTSTRAP_END"
