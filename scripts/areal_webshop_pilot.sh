#!/usr/bin/env bash
# s3 AReaL Phase-3 两臂 formal pilot（8 卡整节点，E2/E4 顺序各 30 步真更新）。
# 由冒烟 r18（GREEN，t-20261212170001-twig3）验证的同一链路放大：
#   P=4 problems × G=4 teams/step，20-50 updates（起步 30），vllm:d6 + fsdp:d2。
# 前置: third_party/AReaL 已打补丁；uv 缓存已预热（本容器 /tmp 仍需重建）。
# 产物: runs/areal_pilot/<TAG>/ 下 console + env pin 报告 + 两臂 run_dir。
# 军规对照（本脚本固化）：挂载等待环+超时 exit 97+平台 retry 三层兜底；
# STAGE 4 双臂任一失败即 FATAL（不做臂内自动重试，避免半成品混入正式产物）。
set -uo pipefail
TAG="${AREAL_PILOT_TAG:-p1}"
ROOT=/mnt/songzijun/marl-swarm
AREAL_SRC="$ROOT/third_party/AReaL"
SMOKE=/tmp/AReaL-smoke
VENV="${AREAL_VENV_DIR:-}"
UV_CACHE=/mnt/songzijun/.cache/uv
MIRROR="<PYPI_MIRROR>"
MODEL=/mnt/songzijun/models/Qwen3-4B-Instruct-2507
OUT="$ROOT/runs/areal_pilot/$TAG"
mkdir -p "$OUT"
step(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $* ===" | tee -a "$OUT/stages.log"; }
trap 'step "EXIT rc=$? line=$LINENO tag=$TAG"' EXIT

step "STAGE 0: preflight (patched clone + model + 8 GPUs)"
[ -f "$AREAL_SRC/pyproject.vllm.toml" ] || { echo "FATAL: clone missing"; exit 1; }
grep -q "marl_step_preprocess" "$AREAL_SRC/areal/trainer/rl_trainer.py" \
  || { echo "FATAL: clone not patched"; exit 1; }
ls "$MODEL"/model-*.safetensors >/dev/null || { echo "FATAL: model shards missing"; exit 1; }
NGPU=$(nvidia-smi --list-gpus 2>/dev/null | wc -l)
[ "$NGPU" -ge 8 ] || { echo "FATAL: need 8 GPUs, got $NGPU"; exit 1; }
# p3 教训：trial 身份泄漏 + 旧 checkpoint 未清 → recover 污染（e2 接跑
# p2 的 step2、e4 recover e2 的 30 步 0 步退出）。pilot 必须全新起跑：
# 清 run_dir + checkpoints 子树（recover 保留给平台级 retry）。
rm -rf "$ROOT/runs/s3_webshop_pilot" "$ROOT/runs/checkpoints/root/s3_webshop_pilot"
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
export UV_HTTP_TIMEOUT=300
export UV_HTTP_RETRIES=8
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
# 与冒烟 r18 冻结 pin 逐位比对（身份链一致性）
ref = json.load(open("/mnt/songzijun/marl-swarm/runs/areal_smoke/r18/model_pins.json"))
for k in ("config_json_sha256", "tokenizer_json_sha256", "chat_template_sha256"):
    if pins[k] != ref[k]:
        raise SystemExit(f"FATAL: model pin drift at {k}: {pins[k]} != {ref[k]}")
print("model pins match smoke r18 — identity chain intact")
PYEOF
step "STAGE 3 OK"

step "STAGE 4: 8-GPU pilot — arm e2 then arm e4 (30 updates each)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src"
export PYTORCH_ALLOC_CONF="expandable_segments:True"
# run_dir per arm = $ROOT/runs/s3_webshop_pilot/<arm>-seed17
for ARM in e2 e4; do
  step "arm $ARM start"
  set +e
  "$VENV/bin/python" -m marl.backends.areal.train \
    --config configs/areal/webshop_8gpu_pilot.yaml \
    --experiment "$ARM" --seed 17 \
    2>&1 | tee "$OUT/train_console_$ARM.log"
  RC=${PIPESTATUS[0]}
  set -uo pipefail
  step "arm $ARM exit rc=$RC"
  [ "$RC" = "0" ] || { echo "FATAL: arm $ARM train failed rc=$RC"; exit 1; }
  grep -q "\[marl-areal\] train done" "$OUT/train_console_$ARM.log" \
    || { echo "FATAL: arm $ARM missing train done marker"; exit 1; }
done

step "STAGE 5: gates"
# p4 教训：基座 pod 系统 python3 无 PyYAML（yaml.safe_load 静默失败 →
# N_UPDATES 空串 → 整数比较报错走 FATAL 分支），改用 grep 直读 yaml
N_UPDATES=$(grep -E "^[[:space:]]+updates:" configs/areal/webshop_8gpu_pilot.yaml | head -1 | awk '{print $2}')
[ -n "$N_UPDATES" ] || { echo "FATAL: cannot parse marl.training.updates from yaml"; exit 1; }
for ARM in e2 e4; do
  LOG="$OUT/train_console_$ARM.log"
  N_STEP=$(grep -c "\[marl-areal\] step " "$LOG" || true)
  echo "GATE arm=$ARM steps=$N_STEP/$N_UPDATES"
  [ "$N_STEP" -ge "$N_UPDATES" ] || { echo "FATAL: arm $ARM only $N_STEP steps logged"; exit 1; }
  # p3 教训①：M 门常量须按真实步行样例校准（M=总队伍=P×G=16，非 4）
  grep -q "M': 16" "$LOG" || { echo "FATAL: arm $ARM M != 16 (P×G denominator wrong)"; exit 1; }
  # p3 教训②：身份门——每臂 console 必须含本臂 trial 名的 worker 启动行
  grep -q "trial-name ${ARM}-seed17" "$LOG" \
    || { echo "FATAL: arm $ARM console lacks its own trial-name ${ARM}-seed17 (identity leak)"; exit 1; }
  # p3 教训③ + p4 修正：fresh 门只匹配真 recover（接档），不杀
  # saver 的存盘行（"Saved recover checkpoint" 是每步正常输出）
  if grep -qE "Recovering from|Loading recover info" "$LOG"; then
    echo "FATAL: arm $ARM recovered from a stale checkpoint (pilot must start fresh)"; exit 1
  fi
  grep -q "\[marl-areal\] train done" "$LOG" \
    || { echo "FATAL: arm $ARM missing train done marker"; exit 1; }
done
echo "FROZEN PRINT: $(grep -iE 'frozen|problem' "$OUT/train_console_e2.log" | head -3 | tr '\n' ' | ')"
echo "MARL STEP e2: $(grep '\[marl-areal\]' "$OUT/train_console_e2.log" | tail -2 | tr '\n' ' | ')"
echo "MARL STEP e4: $(grep '\[marl-areal\]' "$OUT/train_console_e4.log" | tail -2 | tr '\n' ' | ')"
step "pilot $TAG DONE — artifacts at $OUT"
echo "AREAL_PILOT_END"
