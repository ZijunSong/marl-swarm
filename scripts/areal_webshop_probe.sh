#!/usr/bin/env bash
# s3 Phase 2 WS-B：官方 WebShop 环境队列探针（CPU 节点，1k 缩减变体）。
# ✅ GREEN 收口（12-14 b10）：依赖链/JVM/官方分（0.025 done=true）/1k
# 耗时 RAM（8s/2.3G）四未知数全部有答案；结论与 WS-A.3 设计定案见
# docs/s3_phase2_webshop_staging_20261214.md（b10 节）。本脚本保留作
# 复现入口（b1-b9 修复链九连，死因各异：torch 伪门/nltk/OpenAI client/
# spacy 模型/索引 v2 错位/../data 软链/探针防护/API dict 形态/大小写）。
# 语义事实（已读锁定源码核实）：reset(session=<int>) → server.receive 用
# session_int 在【shuffle 后】的 goals 列表取 goal；reward 在 buy 点击返回。
set -uo pipefail
TAG="${AREAL_PROBE_TAG:-b1}"
OUT="/mnt/songzijun/marl-swarm/runs/areal_webshop_probe/$TAG"
WSROOT=/mnt/songzijun/datasets/webshop
mkdir -p "$OUT"
step(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $* ===" | tee -a "$OUT/stages.log"; }
trap 'step "EXIT rc=$? line=$LINENO tag=$TAG"' EXIT

step "STAGE 0: preflight (assets + JVM or jdk4py fallback)"
[ -f "$WSROOT/frozen_goals.json" ] || { echo "FATAL: frozen goals missing"; exit 1; }
[ -d "$WSROOT/search_engine/indexes_1k" ] || { echo "FATAL: 1k index missing"; exit 1; }
[ -f "$WSROOT/_deps/cleantext-1.1.4-sitepkg.tgz" ] || { echo "FATAL: staged cleantext tgz missing"; exit 1; }
PYTHON=${AREAL_PROBE_PYTHON:-python3}
# torch 不需要：官方 WebShop env = Flask+pyserini+gym 纯 CPU 栈
# （b1 教训：系统 python 缺 torch 是伪门，官方 env 全程不 import torch）
step "STAGE 0 OK"

step "STAGE 1: domain deps into venv (proven chain subset)"
# venv dir: /dev/shm 优先（GPU 节点 504G tmpfs），CPU 节点退 /var/tmp——
# 先 df 真实可用空间（军规⑭：df 对不存在路径回落 cwd，先 mkdir 再 df）
VENV=""
for d in /dev/shm /var/tmp /tmp; do
  [ -d "$d" ] || continue
  mkdir -p "$d/.probe_venv_check" 2>/dev/null && rmdir "$d/.probe_venv_check" 2>/dev/null
  FREE_KB=$(df -Pk "$d" 2>/dev/null | awk 'NR==2{print $4}')
  [ -n "$FREE_KB" ] && [ "$FREE_KB" -ge 8388608 ] && { VENV="$d/webshop_probe_venv"; break; }
done
[ -n "$VENV" ] || { df -h /dev/shm /var/tmp /tmp; echo "FATAL: no venv dir with >=8G free"; exit 1; }
echo "venv dir: $VENV"
rm -rf "$VENV"; mkdir -p "$VENV"
"$PYTHON" -m pip install -q virtualenv 2>&1 | tail -1 || true
"$PYTHON" -m virtualenv -q "$VENV" || { echo "FATAL: virtualenv failed"; exit 1; }
PIP="$VENV/bin/pip"
MIRROR="<PYPI_MIRROR>"
"$PIP" install -q -i "$MIRROR" --upgrade "packaging>=23" || exit 1
"$PIP" install -q -i "$MIRROR" "numpy==2.2.6" || exit 1
# b2/b3 教训：import 闭环必须整链查（envs/__init__ 连带 web_agent_site_env
# → requests+selenium；text_env 顶层 import torch；cleantext→nltk）
"$PIP" install -q -i "$MIRROR" torch requests selenium nltk || exit 1
"$PIP" install -q -i "$MIRROR" flask beautifulsoup4 thefuzz \
  "pyserini==2.0.0" "rank_bm25==0.2.2" rich tqdm "gym==0.26.2" spacy \
  || exit 1
# cleantext: 集群 egress 不可达 CDN——用已 staged 的 site-packages tgz
SITEPKG="$VENV/lib/$(basename "$(ls -d "$VENV"/lib/python*)" | head -1)/site-packages"
mkdir -p "$SITEPKG"
tar -xzf "$WSROOT/_deps/cleantext-1.1.4-sitepkg.tgz" -C "$SITEPKG" \
  || { echo "FATAL: cleantext unpack failed"; exit 1; }
# spacy 模型同样离线 staged（goal.py import 时 spacy.load("en_core_web_sm")，
# b4 教训：import 时副作用清单要含模型加载）
tar -xzf "$WSROOT/_deps/en_core_web_sm-3.8.0-sitepkg.tgz" -C "$SITEPKG" \
  || { echo "FATAL: spacy model unpack failed"; exit 1; }
"$VENV/bin/python" -c "import bs4, thefuzz, spacy, cleantext, rank_bm25, flask, gym, pyserini; print('domain imports clean')" \
  || { echo "FATAL: domain imports broken"; exit 1; }
# JVM：系统 libjvm 优先，否则 jdk4py（JRE 全在 wheel 内，走镜像），
# 最后 staged tgz 解 /opt（含绝对符号链接修正，见 _deps_webshop_chain.sh）
JVM_SO=$(find /usr/lib/jvm /opt -type f -name libjvm.so 2>/dev/null | head -1)
if [ -z "$JVM_SO" ]; then
  "$PIP" install -q -i "$MIRROR" jdk4py || { echo "FATAL: jdk4py install failed"; exit 1; }
  JVM_SO=$(find "$VENV" -type f -name libjvm.so 2>/dev/null | head -1)
  [ -n "$JVM_SO" ] || {
    tar -xzf "$WSROOT/_deps/java-21-openjdk-amd64-runtime.tgz" -C /opt 2>/dev/null
    JVM_SO=/opt/java-21-openjdk-amd64/lib/server/libjvm.so
  }
fi
[ -n "$JVM_SO" ] && [ -f "$JVM_SO" ] || { echo "FATAL: no libjvm.so anywhere"; exit 1; }
export JAVA_HOME=$(dirname "$(dirname "$(dirname "$JVM_SO")")")
echo "JAVA_HOME=$JAVA_HOME (libjvm=$JVM_SO)" | tee "$OUT/jvm.txt"
# b3 教训：pyserini 2.0.0 的 encode/_openai.py 在 import 时就构造 OpenAI
# client，无 OPENAI_API_KEY 即炸。LuceneSearcher 路径不真用 OpenAI，
# 导出 dummy key 仅满足 import（本探针零外呼）。
export OPENAI_API_KEY=dummy-local-import-only
step "STAGE 1 OK"

step "STAGE 1b: runtime tree (b5 教训: indexes_1k 是更新 Lucene 写的 docvalues v2，pyserini 2.0.0 读不了；官方 assets 不动，/dev/shm 搭运行树+同版本重建 1k 索引)"
RUNROOT=/dev/shm/wsrun_$TAG
rm -rf "$RUNROOT"; mkdir -p "$RUNROOT/search_engine"
cp -r "$WSROOT/web_agent_site" "$RUNROOT/web_agent_site" \
  || { echo "FATAL: web_agent_site copy failed"; exit 1; }
# 其余索引/资源全部软链官方原件（全量 indexes 是 docvalues v0，pyserini 2.0.0 可读）
for e in "$WSROOT"/search_engine/*; do
  bn=$(basename "$e")
  [ "$bn" = "indexes_1k" ] || ln -s "$e" "$RUNROOT/search_engine/$bn"
done
# b6 教训：load_products 还要 web_agent_site/../data（items_human_ins 等 7 处引用）
ln -s "$WSROOT/data" "$RUNROOT/data"
# 用本 venv 的 pyserini indexer 重建 1k 索引（写入方=读取方同版本，永不 TooNew）
"$VENV/bin/python" -m pyserini.index.lucene \
  --collection JsonCollection \
  --input "$WSROOT/search_engine/resources_1k" \
  --index "$RUNROOT/search_engine/indexes_1k" \
  --generator DefaultLuceneDocumentGenerator --threads 4 \
  --storePositions --storeDocvectors --storeRaw \
  || { echo "FATAL: indexes_1k rebuild failed"; exit 1; }
[ -f "$RUNROOT/search_engine/indexes_1k/segments_1" ] \
  || { echo "FATAL: rebuilt index has no segments file"; ls "$RUNROOT/search_engine/indexes_1k"; exit 1; }
echo "runtime tree ready: $RUNROOT"
step "STAGE 1b OK"

step "STAGE 2: import probe (WebAgentTextEnv from runtime tree)"
PYTHONPATH="$RUNROOT" "$VENV/bin/python" -c "
from web_agent_site.envs.web_agent_text_env import WebAgentTextEnv
print('import OK')" || { echo "FATAL: env import failed"; exit 1; }
step "STAGE 2 OK"

step "STAGE 3: 1k-variant episode (create/reset/search/click/buy/official reward)"
# sys.path 也指运行树：BASE_DIR=运行树 web_agent_site，../search_engine 即运行树
# search_engine（重建的 indexes_1k + 官方软链），官方资产目录保持只读
PYTHONPATH="$RUNROOT" "$VENV/bin/python" - "$OUT" <<'PYEOF' || exit 1
import json, os, re, resource, sys, time
sys.path.insert(0, "/dev/shm/wsrun_" + os.environ.get("AREAL_PROBE_TAG", "b6"))
out = sys.argv[1]
import random
random.seed(20261023)   # SimServer init unconditionally shuffles its goals
from web_agent_site.envs.web_agent_text_env import WebAgentTextEnv
report = {}
t0 = time.time()
env = WebAgentTextEnv(
    observation_mode="text",
    file_path="/mnt/songzijun/datasets/webshop/data/items_shuffle_1000.json",
    num_products=1000,
    human_goals=True,
    show_attrs=False,
)
report["env_create_s"] = round(time.time() - t0, 1)
report["n_goals"] = len(env.server.goals)
report["ram_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)

GOAL_IDX = 3
env.reset(session=GOAL_IDX)   # session_int -> shuffled goals[GOAL_IDX]
goal = env.server.user_sessions[env.session]["goal"]
instr = goal["instruction_text"]
report["instruction"] = instr[:160]
report["goal_query"] = goal.get("query", "")
report["goal_asin"] = goal.get("asin", "")

def act_sample():
    try: return [a for a in env.get_available_actions()][:10]
    except Exception as e: return [f"ERR {e}"]

def save():
    json.dump(report, open(os.path.join(out, "probe_report.json"), "w"),
              ensure_ascii=False, indent=2)

# b8 教训：get_available_actions() 返回 dict {"has_search_bar": bool,
# "clickables": [裸字符串]}，动作须在 step 时拼 click[值]
def cl_of(acts):
    return acts["clickables"] if isinstance(acts, dict) else acts
# b9 教训：text_to_clickable 键是小写化文本（'{text}'.lower()），
# 商品 asin 在 clickables 里是小写串——asin 正则必须 re.I
ASIN_RE = re.compile(r'^[A-Z0-9]{10}$', re.I)

# 主路径：goal 自带官方 query（保证命中其商品）——search→点首个结果→buy 官方分
q = goal.get("query") or " ".join(re.sub(r"[^a-z0-9 ]", " ", instr.lower()).split()[:6])
report["query"] = q
env.step(f"search[{q.lower()}]")
acts = env.get_available_actions()
cl = cl_of(acts)
prods = [c for c in cl if ASIN_RE.match(str(c).strip())]
report["has_search_bar"] = acts.get("has_search_bar") if isinstance(acts, dict) else None
report["n_products_after_search"] = len(prods)
report["acts_sample_after_search"] = [str(c)[:40] for c in cl[:10]]
if not prods:
    report["fatal"] = "no product asin in clickables after official-query search"
    save(); print("PROBE REPORT:", json.dumps(report, ensure_ascii=False)); sys.exit(1)
env.step(f"click[{prods[0]}]")           # open first hit
acts = env.get_available_actions()
cl = cl_of(acts)
buy = [c for c in cl if "buy" in str(c).lower()]
report["acts_sample_on_product"] = [str(c)[:40] for c in cl[:10]]
t1 = time.time()
obs, reward, done, info = env.step(f"click[{buy[0]}]" if buy else "click[buy now]")
report["buy_step_s"] = round(time.time() - t1, 2)
report["official_reward"] = float(reward)
report["done"] = bool(done)
# 诊断读数：玩具 6 关键词 query 能否也命中（不承重，只计数）
toy = " ".join(re.sub(r"[^a-z0-9 ]", " ", instr.lower()).split()[:6])
env.reset(session=GOAL_IDX)
env.step(f"search[{toy}]")
cl = cl_of(env.get_available_actions())
report["n_products_toy_query"] = len([c for c in cl if ASIN_RE.match(str(c).strip())])
save()
print("PROBE REPORT:", json.dumps(report, ensure_ascii=False))
PYEOF
step "STAGE 3 OK — report at $OUT/probe_report.json"
echo "AREAL_PROBE_END"
