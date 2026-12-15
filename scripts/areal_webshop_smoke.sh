#!/usr/bin/env bash
# s3 AReaL Phase-1 两卡 webshop 冒烟（1 次真实更新，smoke 级非正式）。
# 前置: third_party/AReaL 已打补丁；uv 缓存 /mnt/songzijun/.cache/uv 已由 CPU
#       自举任务预热（本容器 /tmp/areal_venv 仍需重建，有缓存则分钟级）。
# 产物: runs/areal_smoke/<TAG>/ 下 console + env pin 报告 + AReaL run_dir。
set -uo pipefail
TAG="${AREAL_SMOKE_TAG:-r1}"
ROOT=/mnt/songzijun/marl-swarm
AREAL_SRC="$ROOT/third_party/AReaL"
SMOKE=/tmp/AReaL-smoke
# r4/r5 教训: /tmp 可能是 10G overlay（装不下 ~12.5G venv）；df 对不存在路径
# 回落 cwd。venv 目录按候选选第一个 >=15G 的真实挂载点（可 AREAL_VENV_DIR 覆盖）
VENV="${AREAL_VENV_DIR:-}"
UV_CACHE=/mnt/songzijun/.cache/uv
MIRROR="<PYPI_MIRROR>"
MODEL=/mnt/songzijun/models/Qwen3-4B-Instruct-2507
OUT="$ROOT/runs/areal_smoke/$TAG"
mkdir -p "$OUT"
step(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $* ===" | tee -a "$OUT/stages.log"; }
trap 'step "EXIT rc=$? line=$LINENO tag=$TAG"' EXIT

step "STAGE 0: preflight (patched clone + model + GPUs)"
[ -f "$AREAL_SRC/pyproject.vllm.toml" ] || { echo "FATAL: clone missing"; exit 1; }
grep -q "marl_step_preprocess" "$AREAL_SRC/areal/trainer/rl_trainer.py" \
  || { echo "FATAL: clone not patched"; exit 1; }
ls "$MODEL"/model-*.safetensors >/dev/null || { echo "FATAL: model shards missing"; exit 1; }
NGPU=$(nvidia-smi --list-gpus 2>/dev/null | wc -l)
[ "$NGPU" -ge 2 ] || { echo "FATAL: need 2 GPUs, got $NGPU"; exit 1; }
if [ -z "$VENV" ]; then
  for d in /dev/shm /var/tmp /tmp /data /disk1 /home; do
    [ -d "$d" ] || continue
    mkdir -p "$d/.venv_probe" 2>/dev/null && rmdir "$d/.venv_probe" 2>/dev/null
    FREE_KB=$(df -Pk "$d" 2>/dev/null | awk 'NR==2{print $4}')
    [ -n "$FREE_KB" ] && [ "$FREE_KB" -ge 15728640 ] && { VENV="$d/areal_venv"; break; }
  done
fi
[ -n "$VENV" ] || { df -h /dev/shm /var/tmp /tmp 2>&1; echo "FATAL: no venv dir with >=15G free"; exit 1; }
mkdir -p "$VENV"
df -h "$VENV" | tee -a "$OUT/stages.log"
nvidia-smi --query-gpu=driver_version,name --format=csv,noheader | tee "$OUT/gpu.txt"
step "STAGE 0 OK ($NGPU GPUs)"

step "STAGE 1: uv + AReaL job-local copy (vllm variant)"
python3 -m pip install -q -i "$MIRROR" uv 2>&1 | tail -1 || true
command -v uv >/dev/null || export PATH="$PATH:$HOME/.local/bin"
rm -rf "$SMOKE" "$VENV"
mkdir -p /tmp/AReaL-smoke
tar -C "$AREAL_SRC" --exclude=.git -cf - . | tar -C /tmp/AReaL-smoke -xf -
cp "$SMOKE/pyproject.vllm.toml" "$SMOKE/pyproject.toml"
cp "$SMOKE/uv.vllm.lock" "$SMOKE/uv.lock"
# torch 系回落默认索引（cu129 集群不可达；r2 教训: 整块删 index+空源键，
# uv 本体 --dry-run 已验证），见自举脚本同款补丁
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
assert "pytorch-cu129" not in txt and "torch = [" not in txt
PYEOF
step "STAGE 1 OK"

step "STAGE 2: uv sync (vllm+tms+kernels extras; cache-warm)"
cd "$SMOKE"
export UV_PROJECT_ENVIRONMENT="$VENV" UV_CACHE_DIR="$UV_CACHE" \
       UV_DEFAULT_INDEX="$MIRROR" UV_INDEX_URL="$MIRROR"
# 自举 r3 教训: `uv sync | tail` 把输出缓冲到流结束，中途像卡死。
# 改为落盘全量日志 + 60s 心跳（venv 体积递增即下载在推进）。
# modelopt[hf]/deepspeed = FSDP+vllm 路径零 import（源码 grep 实证），
# 且镜像上 deepspeed-0.18.9 归档截断 → --no-install-package 跳装。
export UV_HTTP_TIMEOUT=300
export UV_HTTP_RETRIES=8
# GPU 节点保留 nvidia-* CUDA 库（运行必需），只跳 dev 组 + modelopt/deepspeed
run_sync() {  # $1 = log path; sets RC via return
  uv sync --extra vllm --extra tms --extra kernels --no-dev \
      --no-install-package nvidia-modelopt --no-install-package deepspeed \
      > "$1" 2>&1 &
  local pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    echo "[hb $(date '+%H:%M:%S')] uv sync alive; venv: $(du -sh "$VENV" 2>/dev/null | cut -f1) cache: $(du -sh "$UV_CACHE" 2>/dev/null | cut -f1)"
    sleep 60
  done
  wait "$pid"
}
set +e
run_sync "$OUT/uv_sync.log"; RC=$?
if [ "$RC" != "0" ]; then
  step "uv sync failed rc=$RC — single retry"
  run_sync "$OUT/uv_sync_retry.log"; RC=$?
fi
set -uo pipefail
[ "$RC" = "0" ] || { echo "FATAL: uv sync rc=$RC (logs: $OUT/uv_sync*.log)"; exit 1; }
tail -8 "$OUT/uv_sync.log"
"$VENV/bin/python" -c "import areal, torch, vllm; print('venv OK: torch', torch.__version__, '| vllm', vllm.__version__, '| gpus', torch.cuda.device_count())" || exit 1
step "STAGE 2 OK"

step "STAGE 3: identity pins (model revision + chat template hash)"
"$VENV/bin/python" - "$OUT" <<'PYEOF' || exit 1
import hashlib, json, sys, os
out = sys.argv[1]
model = "/mnt/songzijun/models/Qwen3-4B-Instruct-2507"
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(model)
pins = {
    "config_json_sha256": sha(os.path.join(model, "config.json")),
    "tokenizer_json_sha256": sha(os.path.join(model, "tokenizer.json")),
    "chat_template_sha256": hashlib.sha256(
        (tok.chat_template or "").encode()).hexdigest(),
    "shard_sizes": {f: os.path.getsize(os.path.join(model, f))
                    for f in sorted(os.listdir(model))
                    if f.endswith(".safetensors")},
}
json.dump(pins, open(os.path.join(out, "model_pins.json"), "w"), indent=2)
print(json.dumps(pins, indent=2))
PYEOF
step "STAGE 3 OK"

step "STAGE 4: 2-GPU webshop smoke (1 real update)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src"
# r15 OOM layer: 24.13 GiB reserved-but-unallocated fragmentation alongside
# 3.93 GiB free made a 21.95 GiB alloc impossible; expandable segments let
# the allocator grow mappings instead of fragmenting.
export PYTORCH_ALLOC_CONF="expandable_segments:True"
# run_dir = cluster.fileroot/experiment_name/trial_name = $ROOT/runs/s3_webshop_smoke/e2-seed17
set +e
"$VENV/bin/python" -m marl.backends.areal.train \
  --config configs/areal/webshop_2gpu_smoke.yaml \
  --experiment e2 --seed 17 \
  2>&1 | tee "$OUT/train_console.log"
RC=${PIPESTATUS[0]}
set -uo pipefail
step "train exit rc=$RC"
[ "$RC" = "0" ] || { echo "FATAL: smoke train failed rc=$RC"; exit 1; }

step "STAGE 5: gates"
grep -q "\[marl-areal\]" "$OUT/train_console.log" \
  || { echo "FATAL: no [marl-areal] runtime logs"; exit 1; }
echo "FROZEN PRINT: $(grep -iE 'frozen|problem' "$OUT/train_console.log" | head -3 | tr '\n' ' | ')"
echo "MARL STEP: $(grep '\[marl-areal\]' "$OUT/train_console.log" | tail -3 | tr '\n' ' | ')"
step "smoke $TAG DONE — artifacts at $OUT"
echo "AREAL_SMOKE_END"
