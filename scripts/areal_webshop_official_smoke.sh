#!/usr/bin/env bash
# s3 Phase 2 WS-D：WebShop 官方模式两卡冒烟（fixture_mode=false，官方任务源
# + 官方分 grader + 共享 OfficialWebShopRuntime 全量资产）。
# 前置: r18 冒烟 GREEN（形式链路）+ WS-A.3/WS-C（adapter 官方分支 + 真实
#       正反轨迹/并发全绿）+ 全量索引实测（创建 320s / 17.5GB / env 绑定 0.11s）。
# 与 areal_webshop_smoke.sh 的差异：
#   - STAGE 0 加官方资产 preflight（全量 items_shuffle/indexes/frozen_goals）
#   - STAGE 2b 官方栈依赖装入 AReaL venv（pip，事后复验 torch/vllm 仍可导）
#   - STAGE 2c 运行树（全量变体：官方 assets 只读软链，无需重建索引——
#     全量 indexes 是 docvalues v0，pyserini 2.0.0 可读）
#   - STAGE 2d 配置门：yaml→resolve→官方任务 sha 门（fail-closed）在
#     5 分钟索引加载之前跑，配置漂移当场死
#   - STAGE 4 PYTHONPATH=运行树:marl src，--experiment e2off
# 产物: runs/areal_smoke_official/<TAG>/
set -uo pipefail
TAG="${AREAL_SMOKE_TAG:-o1}"
ROOT=/mnt/songzijun/marl-swarm
AREAL_SRC="$ROOT/third_party/AReaL"
SMOKE=/tmp/AReaL-smoke
WSROOT=/mnt/songzijun/datasets/webshop
VENV="${AREAL_VENV_DIR:-}"
UV_CACHE=/mnt/songzijun/.cache/uv
MIRROR="<PYPI_MIRROR>"
MODEL=/mnt/songzijun/models/Qwen3-4B-Instruct-2507
OUT="$ROOT/runs/areal_smoke_official/$TAG"
mkdir -p "$OUT"
step(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $* ===" | tee -a "$OUT/stages.log"; }
trap 'step "EXIT rc=$? line=$LINENO tag=$TAG"' EXIT

step "STAGE 0: preflight (patched clone + model + GPUs + official assets)"
[ -f "$AREAL_SRC/pyproject.vllm.toml" ] || { echo "FATAL: clone missing"; exit 1; }
grep -q "marl_step_preprocess" "$AREAL_SRC/areal/trainer/rl_trainer.py" \
  || { echo "FATAL: clone not patched"; exit 1; }
ls "$MODEL"/model-*.safetensors >/dev/null || { echo "FATAL: model shards missing"; exit 1; }
NGPU=$(nvidia-smi --list-gpus 2>/dev/null | wc -l)
[ "$NGPU" -ge 2 ] || { echo "FATAL: need 2 GPUs, got $NGPU"; exit 1; }
# 官方资产门（缺一即死，绝不静默回落 fixture——身份分离军规）
[ -f "$WSROOT/data/items_shuffle.json" ] || { echo "FATAL: full products missing"; exit 1; }
[ -f "$WSROOT/data/items_human_ins.json" ] || { echo "FATAL: human goals missing"; exit 1; }
[ -d "$WSROOT/search_engine/indexes" ] && [ -f "$WSROOT/search_engine/indexes/segments_1" ] \
  || { echo "FATAL: full lucene index missing"; exit 1; }
[ -f "$WSROOT/frozen_goals.json" ] && [ -f "$WSROOT/frozen_manifest.json" ] \
  || { echo "FATAL: frozen goals/manifest missing"; exit 1; }
[ -f "$WSROOT/_deps/cleantext-1.1.4-sitepkg.tgz" ] \
  || { echo "FATAL: staged cleantext tgz missing"; exit 1; }
[ -f "$WSROOT/_deps/en_core_web_sm-3.8.0-sitepkg.tgz" ] \
  || { echo "FATAL: staged spacy model tgz missing"; exit 1; }
if [ -z "$VENV" ]; then
  for d in /dev/shm /var/tmp /tmp /data /disk1 /home; do
    [ -d "$d" ] || continue
    mkdir -p "$d/.venv_probe" 2>/dev/null && rmdir "$d/.venv_probe" 2>/dev/null
    FREE_KB=$(df -Pk "$d" 2>/dev/null | awk 'NR==2{print $4}')
    # venv 12.5G + 官方依赖 ~1.5G → 门抬高到 17G
    [ -n "$FREE_KB" ] && [ "$FREE_KB" -ge 17825792 ] && { VENV="$d/areal_venv"; break; }
  done
fi
[ -n "$VENV" ] || { df -h /dev/shm /var/tmp /tmp 2>&1; echo "FATAL: no venv dir with >=17G free"; exit 1; }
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
# torch 系回落默认索引（r2 教训同款补丁）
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
run_sync() {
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

step "STAGE 2b: official webshop deps into the SAME venv (pip, gated)"
# uv 造的 venv 不自带 pip（o1 两 attempt 实证：/dev/shm/areal_venv/bin/pip
# No such file）——用 uv pip 装官方栈（uv 二进制 STAGE 1 已就位）
PIP(){ uv pip install --python "$VENV/bin/python" --index-url "$MIRROR" "$@"; }
PIP install -q "pyserini==2.0.0" flask beautifulsoup4 thefuzz \
  "rank_bm25==0.2.2" "gym==0.26.2" spacy rich tqdm requests selenium nltk \
  || { echo "FATAL: webshop deps install failed"; exit 1; }
SITEPKG="$VENV/lib/$(basename "$(ls -d "$VENV"/lib/python*)" | head -1)/site-packages"
mkdir -p "$SITEPKG"
tar -xzf "$WSROOT/_deps/cleantext-1.1.4-sitepkg.tgz" -C "$SITEPKG" \
  || { echo "FATAL: cleantext unpack failed"; exit 1; }
tar -xzf "$WSROOT/_deps/en_core_web_sm-3.8.0-sitepkg.tgz" -C "$SITEPKG" \
  || { echo "FATAL: spacy model unpack failed"; exit 1; }
# b3 教训：pyserini import 时构造 OpenAI client；训练进程也只导出不外呼
export OPENAI_API_KEY=*****-*****-******-****
# 组合门：官方栈与 AReaL 栈共存（防 pip 动了 torch 链）
"$VENV/bin/python" -c "import areal, torch, vllm, pyserini, bs4, thefuzz, gym, spacy, cleantext, rank_bm25; print('combined imports OK: torch', torch.__version__, '| gpus', torch.cuda.device_count())" \
  || { echo "FATAL: combined import gate failed"; exit 1; }
# JVM 三层兜底（系统 → jdk4py → staged tgz）
JVM_SO=$(find /usr/lib/jvm /opt -type f -name libjvm.so 2>/dev/null | head -1)
if [ -z "$JVM_SO" ]; then
  PIP install -q jdk4py || { echo "FATAL: jdk4py install failed"; exit 1; }
  JVM_SO=$(find "$VENV" -type f -name libjvm.so 2>/dev/null | head -1)
  [ -n "$JVM_SO" ] || {
    tar -xzf "$WSROOT/_deps/java-21-openjdk-amd64-runtime.tgz" -C /opt 2>/dev/null
    JVM_SO=/opt/java-21-openjdk-amd64/lib/server/libjvm.so
  }
fi
[ -n "$JVM_SO" ] && [ -f "$JVM_SO" ] || { echo "FATAL: no libjvm.so anywhere"; exit 1; }
export JAVA_HOME=$(dirname "$(dirname "$(dirname "$JVM_SO")")")
echo "JAVA_HOME=$JAVA_HOME" | tee "$OUT/jvm.txt"
step "STAGE 2b OK"

step "STAGE 2c: runtime tree (full variant — official assets read-only)"
RUNROOT=/dev/shm/wsrun_$TAG
rm -rf "$RUNROOT"; mkdir -p "$RUNROOT/search_engine"
cp -r "$WSROOT/web_agent_site" "$RUNROOT/web_agent_site" \
  || { echo "FATAL: web_agent_site copy failed"; exit 1; }
for e in "$WSROOT"/search_engine/*; do
  bn=$(basename "$e")
  [ "$bn" = "indexes_1k" ] || ln -s "$e" "$RUNROOT/search_engine/$bn"
done
ln -s "$WSROOT/data" "$RUNROOT/data"
# 全量索引 docvalues v0（pyserini 2.0.0 可读，b5 字节级取证+实测 double-check）
"$VENV/bin/python" -c "
from pyserini.search.lucene import LuceneSearcher
s = LuceneSearcher('$RUNROOT/search_engine/indexes')
print('full index readable, docs:', s.num_docs)" \
  || { echo "FATAL: full index unreadable (docvalues version?)"; exit 1; }
step "STAGE 2c OK"

step "STAGE 2d: config gate (official tasks sha gate BEFORE the 5-min index load)"
PYTHONPATH="$RUNROOT:$ROOT/src" "$VENV/bin/python" - "$OUT" <<'PYEOF' || exit 1
import json, sys, yaml, os
sys.path.insert(0, "/mnt/songzijun/marl-swarm")
doc = yaml.safe_load(open("/mnt/songzijun/marl-swarm/configs/areal/webshop_2gpu_official_smoke.yaml"))
from marl.backends.areal.train import resolve_marl_config, export_task_schedule
from marl.cli import build_adapter, official_webshop_tasks
cfg = resolve_marl_config(doc, experiment="e2off", seed=17)
assert cfg.benchmark.fixture_mode is False
adapter = build_adapter(cfg)
assert adapter.grader_version == "webshop_official_reward_v1", adapter.grader_version
assert adapter._official_runtime is not None
tasks = official_webshop_tasks(cfg, 8)
assert tasks[0].task_id == "official-01500-B09P1QKG2T", tasks[0].task_id
p = export_task_schedule(cfg, os.path.join(sys.argv[1], "task_schedule_dryrun.jsonl"))
rows = [json.loads(l) for l in open(p)]
assert len(rows) == 8 and all(r["task_id"].startswith("official-0150") for r in rows), rows[:2]
print("CONFIG GATE OK — grader:", adapter.grader_version, "| first task:", tasks[0].task_id)
PYEOF
step "STAGE 2d OK"

step "STAGE 4: 2-GPU official-mode smoke (fixture_mode=false)"
cd "$ROOT"
export PYTHONPATH="$RUNROOT:$ROOT/src"
export PYTORCH_ALLOC_CONF="expandable_segments:True"
set +e
"$VENV/bin/python" -m marl.backends.areal.train \
  --config configs/areal/webshop_2gpu_official_smoke.yaml \
  --experiment e2off --seed 17 \
  2>&1 | tee "$OUT/train_console.log"
RC=${PIPESTATUS[0]}
set -uo pipefail
step "train exit rc=$RC"
[ "$RC" = "0" ] || { echo "FATAL: official smoke train failed rc=$RC"; exit 1; }

step "STAGE 5: gates"
grep -q "\[marl-areal\]" "$OUT/train_console.log" \
  || { echo "FATAL: no [marl-areal] runtime logs"; exit 1; }
# 官方任务/grader 身份门——权威落点是 run_dir（console 健康运行不含 task id，
# p1 实证：task id 只出现在异常重试行，健康 console grep 必假 FATAL）
RUND="$ROOT/runs/s3_webshop_smoke/e2off-seed17"
[ -f "$RUND/task_schedule.jsonl" ] || { echo "FATAL: run_dir task_schedule missing"; exit 1; }
N_OFFICIAL=$(grep -c '"task_id": "official-0150' "$RUND/task_schedule.jsonl")
[ "$N_OFFICIAL" -eq 8 ] || { echo "FATAL: run_dir schedule has $N_OFFICIAL/8 official tasks"; exit 1; }
grep -q '"evaluator_revision": "webshop_official_reward_v1"' "$RUND/task_schedule.jsonl" \
  || { echo "FATAL: run_dir schedule grader identity not official"; exit 1; }
if grep -q '"evaluator_revision": "webshop-fixture-grader-v1"' "$RUND/task_schedule.jsonl"; then
  echo "FATAL: fixture grader identity leaked into official run_dir"; exit 1
fi
[ -f "$RUND/index.jsonl" ] || { echo "FATAL: run_dir index.jsonl missing"; exit 1; }
echo "OFFICIAL TASKS IN RUN_DIR: $N_OFFICIAL/8"
# 身份门：无交叉（trial 由 experiment 派生）
grep -q "e2off-seed17" "$OUT/train_console.log" \
  || { echo "FATAL: trial identity e2off-seed17 not found"; exit 1; }
# 真实更新门
grep -q "update_successful" "$OUT/train_console.log" \
  || { echo "FATAL: no update_successful line"; exit 1; }
# fresh 门（精确串，杀 saver 良性存盘行）
if grep -qE "Recover INFO: (Recovering from|Loading recover info)" "$OUT/train_console.log"; then
  echo "FATAL: unexpected recover — not a fresh run"; exit 1
fi
# 官方 grader 身份必须打印/生效（工作流日志中不得再出现 fixture grader）
if grep -q "webshop-fixture-grader-v1" "$OUT/train_console.log"; then
  echo "FATAL: fixture grader identity leaked into official run"; exit 1
fi
step "official smoke $TAG DONE — artifacts at $OUT"
echo "AREAL_SMOKE_END"
