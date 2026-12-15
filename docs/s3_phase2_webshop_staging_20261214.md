# s3 Phase 2：官方 WebShop 资产 staging（2026-12-14 开线）

## 目的（白话）

Phase 1/3 的冒烟和 pilot 全部跑在 fixture 数据上（奖励恒 0，只验形式链路）。
Phase 2 要把真实官方 WebShop 环境接进来，让训练和奖励语义真正发生：

1. 官方任务清单：用已冻结的官方目标库（12,087 条指令）做训练任务；
2. 官方环境：adapter 的 search/click 走官方搜索引擎和商品页，不再走 fixture 目录；
3. 官方奖励：购买后由官方评分（属性覆盖 × 价格门），替代 fixture 的手写评分；
4. 已知正反轨迹测试：官方环境下"买对商品=高分、买错=低分"的因果验证；
5. 两卡短闭环：E2/E4 短跑冒烟 + E0 单人退化短闭环（12-12 拍板并入）。

## 资产现状（已盘点）

- `/mnt/songzijun/datasets/webshop/`：官方仓库完整克隆（web_agent_site +
  search_engine + data）。官方商品库 items_shuffle.json（5.5GB，全量）、
  Lucene 全量索引 search_engine/indexes/、1k/100k 缩减版索引也在。
- `frozen_goals.json`（schema rsi_webshop_frozen_v1，freeze_seed 20261023）：
  12,087 条官方目标，字段 asin/category/query/name/product_category/
  instruction_text/attributes/price_upper/goal_options/weight。这是以前
  WebShop 线冻结的官方资产，sha256 有账可查。
- 依赖链配方：`/mnt/songzijun/Capability_Evolution/RSI/scripts/_deps_webshop_chain.sh`
  （注释明写 "eval-r12-proven"）：pyserini==2.0.0、gym==0.26.2、flask、bs4、
  thefuzz、spacy + cleantext 离线 tgz + spacy 模型离线 tgz，numpy 钉 2.2.6。
  这是以前队列验证过的安装法。

## 官方环境运行形态（已读源码定案）

- `WebAgentTextEnv`：**进程内 Flask + SimBrowser**，不依赖外部 web 服务；
  会话状态按 session_id 存在 browser 的 user_sessions 里，但 env 实例的
  当前会话上下文（self.session/self.instruction_text/text_to_clickable/
  prev_obs）是**实例属性**——reset(session, instruction_text) 切换。
  → 并发上**不能一个实例多个会话乱序复用**（asyncio 交错会串话）。
- 搜索引擎：engine.py 在 SearchEngine.__init__ 里建 LuceneSearcher
  （pyserini，需要 JVM；队列节点历史上跑通过=镜像有 java）。
  → 索引加载是重开销（全量索引 GB 级），**必须跨会话共享**，不能每会话
  一个 SearchEngine。
- 奖励：buy 点击时 server 侧按 session["goal"]["instruction_text"] 算官方
  分（属性覆盖 × 价格），随 step 的 status['reward'] 返回。

## 工作分解（WS-A/B/C/D）

- **WS-A 资产接线（代码，自主）**
  1. 配置：`webshop.yaml` benchmark 层 + areal yaml marl 块支持
     `benchmark_overrides`（fixture_mode: false + assets.webshop_root 等透传）；
  2. 官方任务清单：`official_webshop_tasks()` 从 frozen_goals.json 构建
     TaskSpec（goal 字段映射到 adapter 认的 schema：goal_id/instruction/
     price_cap/target_options，split 按 §6.1 train=[1500,n)）；
  3. adapter 官方分支：attach_official_env 落地——search/click 映射官方
     action 文本（search[q] / click[value]）、buy 捕获官方 reward、
     score() 官方分优先；会话隔离与 SearchEngine 共享按 WS-B 探针结论定
     （候选：每会话一 env + patch 共享 LuceneSearcher / 每 worker 一 env +
     锁）；
  4. AReaL train.py 任务源切换：fixture_tasks → official tasks（fixture_mode
     false 时）。
- **WS-B 队列探针（冒烟，自主）**：CPU 队列任务装 webshop 依赖链（移植
  eval-r12-proven 配方到 AReaL venv 口径），实测四个未知数：
  WebAgentTextEnv 可导入性、env 创建耗时/RAM（全量 vs 1k 索引）、
  JVM 可用性、一次 search→click→buy 官方分返回。**探针结论反过来定
  WS-A.3 的并发设计**。
- **WS-C 已知正反轨迹测试（自主）**：官方环境下固定目标跑正轨迹
  （搜索→点对商品→买=高分）与反轨迹（买错商品=低分/0），作为 pytest
  接入（官方 env 依赖在场才跑，不在场 skip 并如实标注）。
- **WS-D 两卡短闭环（冒烟，自主）**：E2/E4 短步数闭环 + E0 单人退化
  短闭环（--experiment e0），全走 fixture 门架同款 STAGE 5 离线判读。
  正式 8 卡重跑须先请示。

## 军规（本线新增）

- 官方代码只加"薄层补丁"（共享 Searcher 这类），不动评分语义；
- fixture 与 official 双形态必须各自自洽、产物 identity 可分辨
  （source_revision/grader_version 分开，禁止混用冒充）；
- 依赖安装不许 --ignore-installed 毁 AReaL venv 的 torch/numpy 链
  （前车之鉴全在 _deps_webshop_chain.sh 注释里）；
- 门 grep 串/正则一律先用真实样例校准（三次教训）。

## 迭代记录

### 12-14 WS-A.1/A.2 代码落地（84/84 复绿，+6 新测试）

- `configs/benchmarks/webshop.yaml`：assets 补官方资产路径
  （webshop_root/frozen_goals_file/train_split_start=1500），fixture_mode
  仍默认 true（行为不变）。
- `train.py resolve_marl_config`：新增 `marl.benchmark_overrides` 透传
  （dict 并入 benchmark 层；Phase 2 切官方模式就是在这里 flip
  fixture_mode=false，AReaL yaml 的 marl 块 JSON 安全跨 RPC）。
- `cli.official_webshop_tasks()`：从 frozen_goals.json 构建官方任务——
  sha256 对 frozen_manifest.json fail-closed 完整性门、split
  train=[1500,n)、goal_id=official-<idx>-<asin>、source_revision 带
  资产 sha、evaluator_revision=webshop_official_reward_v1（与 fixture
  grader 身份分离，禁止混用）。
- `train.export_task_schedule`：fixture_mode=false 时切官方任务源。
- `cli.build_adapter` webshop 分支：官方模式要求 WebAgentTextEnv 可
  导入，失败即 RuntimeError **不许静默回落 fixture**（身份分离军规）。
- 新测试 6 条：split/完整性门/耗尽门/overrides 透传/调度源切换/
  adapter 官方门。全量 84/84 绿。

### 12-14 WS-B 探针发车（b1，t-20261214075049-cydwi，CPU 节点）

- 源码核实三个语义事实：官方 env=进程内 Flask+SimBrowser（无外部
  web 服务）；reset(session=<int>) 在 **shuffle 后**的 goals 列表按
  session_int 取 goal（SimServer init 无条件 random.shuffle——复现性
  需要在 env 创建前 seed random，冻结资产的 official_shuffle_seed=233
  正是这个用途）；官方 reward 在 buy 点击随 step 返回。
- 镜像无 java（前车之鉴 4tdfb/9ixnl）——探针 JVM 三层兜底：系统
  libjvm → jdk4py（JRE 全在 wheel 内走内网镜像）→ staged tgz 解 /opt。
- 依赖链按 eval-r12-proven 配方子集：packaging>=23/numpy==2.2.6/torch/
  flask/bs4/thefuzz/pyserini==2.0.0/rank_bm25/rich/tqdm/gym==0.26.2/spacy
  + cleantext staged tgz。1k 缩减变体（items_shuffle_1000 + indexes_1k）
  先行；全量索引 RAM/耗时在开发机侧补测不占队列。

### 12-14 b1 秒死教训 + b2 重发（t-20261214075650-v06jd）

- **b1 秒死根因=我自加的伪门**：STAGE 0 用基座 pod 系统 python3 验
  torch——但官方 WebShop env 全程不 import torch（Flask+pyserini+gym
  纯 CPU 栈），系统 python 没 torch 属预期。enableRetry 把坏脚本又
  自动重拉 → kill→stopped→delete 收线（军规：失败+enableRetry 必须
  及时收线，否则 10 次重拉白烧 gang 队列位）。
- 修复：删 STAGE 0 torch 伪门 + STAGE 1 去掉 torch 安装（顺带省
  安装时间）。军规新增：**探针 preflight 只验任务真实依赖，不验
  顺手想到的大件**。
- b2 重发（同模板、tag=b2、job t-20261214075650-v06jd），describe
  验证 enqueued；守望 cron 换 80f99bd6（每时 :41）。

### 12-14 b2 死于依赖缺四 + b3 重发（t-20261214085837-xzgjx）

- b2 死在 STAGE 1 依赖门：`import cleantext → ModuleNotFoundError:
  nltk`（42 分钟装完链后倒在最后一道 import 检查）。
- **穿透源码把 import 闭环一次查全（教训：漏装源于"配方子集"截断
  而非逐 import 推导）**——`import web_agent_site.envs.web_agent_text_env`
  的传递闭包：
  - `web_agent_text_env.py` 第 6 行**顶层 `import torch`**（b1 把
    torch 当伪门删错了对象——系统 python 不需要，venv 必须）；
  - `envs/__init__.py` 连带 `web_agent_site_env.py` → **requests +
    selenium**；
  - `cleantext → nltk`（b2 直接死因）。
  - 最终缺四：nltk / torch / requests / selenium。不需要：pandas/
    sklearn/yaml（只在 generate_attrs.py 等工具脚本里）。
- 修复脚本 STAGE 1 补装四件，重发 b3（t-20261214085837-xzgjx），
  describe 验证 creating；守望 cron 换 5f872b73。
- 军规新增：**依赖链不靠"配方子集"截断，用 import 传递闭包逐个
  推导；venv 依赖与宿主 python 依赖分开判**。

### 12-14 b3 死于 pyserini import 时 OpenAI client + b4 重发（t-20261214100239-zwhq9）

- b3 进展到 STAGE 2：依赖全装齐、domain imports clean、JVM 系统层
  直接过（java-21 在镜像 /usr/lib/jvm，jdk4py 兜底未触发）——死于
  `pyserini/encode/_openai.py` **import 时构造 OpenAI client**，无
  OPENAI_API_KEY 即 raise（新版 openai SDK 在 __init__ 校验凭据）。
  历史 proven 链显然跑在有该变量的环境。
- 修复：脚本 STAGE 1 末尾 `export OPENAI_API_KEY=dummy-local-import-only`
  （LuceneSearcher 路径不真用 OpenAI，探针零外呼）。
- b4 重发（t-20261214100239-zwhq9），守望 cron 换 d1e94ee4。
- 军规新增：**第三方库的 import 时副作用（构造 client/读环境变量）
  也是依赖链的一部分，离线环境先扫 import 时副作用**。此坑对
  WS-A.3 同样适用——adapter 运行时也须导出 dummy OPENAI_API_KEY。
- 修复链账：b1=torch 伪门（我自加）→ b2=nltk 缺（配方截断）→
  b3=pyserini import 时副作用。三次死因各异，不触发"同根因 3 次"
  升级条款；但探针已三轮往返，若 b4 再败于 import 链即升级评估。

### 12-14 b4 死于 spacy 模型缺 + b5 重发（t-20261214105027-lw10n）

- b4 进展：依赖全过 + JVM 系统层 + dummy OPENAI_API_KEY 生效（STAGE 1
  OK），倒在 STAGE 2：`goal.py:12` **import 时** `spacy.load("en_core_web_sm")`
  ——spacy 包装了但模型没装。
- 修复：解 staged `en_core_web_sm-3.8.0-sitepkg.tgz`（布局核对过=
  site-packages 顶层 + cpython-312 pyc，与 venv 匹配）。
- **import 时副作用全链扫尾（防第五轮往返）**：全仓 `spacy.load` 仅
  goal.py 一处；`torch.load(FEAT_CONV/FEAT_IDS)` 仅 `get_image=1`
  走（探针不开图）；`init_search_engine(num_products=1000)`→
  `indexes_1k` 选择正确（源码 195-206 行核实）；OpenAI client 副作用
  b3 已修。结论：STAGE 2 前的 import 链已无可预见的坑。
- b5 重发（t-20261214105027-lw10n），守望 cron 换 5efca7ab。
- 军规新增：**"import 时副作用"清单要含模型加载（spacy.load/nltk
  数据/torch.load），不只包 import**。

### 12-14 b5 死于索引版本错位 + b6 重发（t-20261214115835-6rqmu）

- b5 走得最远：STAGE 2 全过、JVM 起来、商品加载完成，死在
  `LuceneSearcher(indexes_1k)`：**IndexFormatTooNewException**（
  docvalues 元数据 version 2，pyserini 2.0.0 捆绑 Lucene 只认 0）。
- **索引头字节级取证**（解 `_0_Lucene90_0.dvm` 头部 version int）：
  - 全量 `indexes`（训练用）= **v0**，pyserini 2.0.0 可读——与历史
    eval-r12 实证一致；
  - `indexes_1k`（探针用）= **v2**，更新 Lucene 所写，不可读。
  两个索引不是同一 Lucene 建的（1k 那份是 11-02 用当时开发机更新的
  pyserini 建的）。run_indexing.sh 四段索引各自独立，版本可不同。
- 修复（官方资产零改动）：探针新增 **STAGE 1b 运行树**——
  /dev/shm 拷贝 web_agent_site（17M）+ search_engine 软链官方原件 +
  **用本 venv 的 pyserini 2.0.0 indexer 重建 indexes_1k**（写入方=
  读取方同版本，永不 TooNew；resources_1k 仅 5.3M，重建秒级）；
  STAGE 2/3 PYTHONPATH 切运行树，BASE_DIR 语义不变。
- b6 重发（t-20261214115835-6rqmu），守望 cron 换 e78b74ed。
- 军规新增：**多版本 Lucene 索引混放时，读取前先验索引头 version
  与读取方兼容；重建索引必须用与读取方同版本的 indexer**。这对
  WS-A.3 是好消息：训练走全量 `indexes`（v0）历史已实证可读。
- 修复链账：b1=torch 伪门→b2=nltk→b3=OpenAI client→b4=spacy 模型
  →b5=索引版本错位。五轮死因各异且逐层深入（依赖→import 副作用→
  数据格式），b6 首次无已知障碍。

### 12-14 b6 死于运行树缺 ../data + b7 重发（t-20261214130920-gk32w）

- b6 大幅推进：STAGE 1b 重建 1k 索引成功（1 秒/1000 篇/零错误）、
  STAGE 2 import 过——运行树方案本身成立，索引版本错位已根治。
- 死在 STAGE 3：`load_products(human_goals=True)` 开
  `web_agent_site/../data/items_human_ins.json`——运行树只搭了
  ../search_engine 漏了 ../data。
- 全仓 grep `../` 引用只有两类：../data（7 处）与 ../search_engine
  （1 处），均已软链官方原件。运行树路径缺件已穷尽。
- b7 重发（t-20261214130920-gk32w），守望 cron 换 956329d9。
- 军规新增：**运行树/隔离树方案必须对目标包的相对路径引用做全量
  grep 后逐条软链，不能只搭已知的一层**。

### 12-14 b7 差最后一步 + b8 重发（t-20261214143132-klx64）

- **b7 实证官方环境链路全通**：STAGE 0/1/1b/2 全过，STAGE 3 里
  products 加载→JVM 正常→Loaded 13 goals（items_shuffle_1000 仅 13
  个 goal，正常）→env 创建→reset→search 执行成功。
- 死在探针自己的玩具策略：6 指令关键词在 13 goal 小库上 0 命中 →
  `clicks[0]` IndexError（探针代码 bug，非官方 env 问题）。
- b8 修复：主路径改用 **goal 自带官方 query**（保证命中其商品），
  玩具 query 降级为带防护的诊断计数；每步落盘 acts_sample 便于
  一次性诊断；任何 fatal 都先 save report 再退出。
- b8 重发（t-20261214143132-klx64），守望 cron 换 6c3beee5。
- 军规新增：**探针驱动代码的每一步要有防空调护，fatal 必须先落盘
  再退出——探针死在探针代码上是最贵的往返**。

### 12-14 b8 死于 API 形态误判 + b9 重发（t-20261214152619-tevvw）

- b8 进一步实证：env 创建 9.1s、13 goals、reset、search["ottomans"]
  全执行成功——**官方环境本体已无可怀疑，只剩适配层语义**。
- 死因：`get_available_actions()` 返回的是 **dict**
  `{"has_search_bar": bool, "clickables": [裸字符串...]}`，不是
  "click[...]" 动作字符串列表——探针的字符串过滤全落空。真实语义：
  clickables 是按钮文本/商品 asin/选项值的裸字符串，step 时自己拼
  `click[值]`。
- b9 修复：dict 解析 + asin 正则选品（`click[<asin>]` 开结果页）+
  `click[buy now]` 拿官方分；acts_sample 落盘保留。
- b9 重发（t-20261214152619-tevvw），守望 cron 换 c37622e9。
- 军规新增：**对接第三方 API 先读源码定返回形态，不凭直觉假设
  （第三次踩"凭样例外推"坑：submit 正则/M-gate 常量/本条）**。
  这些语义事实（dict 形态/asin 选品/click 拼装）直接写进 WS-A.3
  adapter 设计。

### 12-14 b9 死于大小写 + b10 重发（t-20261214160602-oqgqa）

- b9 最后一毫米：搜索结果页正常渲染，clickables 里目标商品
  `b09ntccvgx` 赫然在列——但 `text_to_clickable` 键是小写化文本
  （`f'{text}'.lower()`），asin 正则没开 `re.I`，一个没匹配上。
- 修复：ASIN_RE 加 re.I。收线时学到：**deploying 态 delete 会拒，
  须先 kill→stopped→delete**（enableRetry 已在重拉）。
- b10 重发（t-20261214160602-oqgqa），守望 cron 换 8ec4c267。
- WS-A.3 语义清单再添一条：**clickables 的键一律小写**，adapter
  映射 agent 动作到可点元素时须统一 lower。

### 12-14 ✅ b10 succeed = WS-B 探针 GREEN 收口（t-20261214160602-oqgqa）

probe_report.json（16:10，rc=0，全程 ~4 分钟）：

- `env_create_s=8.0`、`n_goals=13`（1k 库）、`ram_gb=2.29`；
- `search["ottomans"]`（goal 官方 query）→ **9 个商品**，目标
  b09ntccvgx 在列；点开首个结果页动作齐全（back to search/
  description/features/reviews/buy now）；`click[buy now]` 0.02s →
  **`official_reward=0.025, done=true`——官方分通路打通**（点的是
  第一个结果非目标商品，0.025=部分属性/价格分，机制正确）；
- 诊断：玩具 6 关键词 query 命中 10 商品（小库上反而更多）。

**WS-B 四个未知数全部有答案**：

1. 依赖链可装可导（import 闭包九层修复后稳定复现）；
2. JVM：系统 java-21 直接可用（jdk4py 兜底未触发）；
3. env 创建：1k 变体 8 秒 / 2.3G RAM（全量索引 RAM/耗时开发机补测）；
4. 官方分：buy 即返、done=true、>0 实证。

**WS-A.3 并发设计定案输入**：env 创建 8s 里含索引加载——每
episode 新建 env 会重复加载索引（全量更贵），必须共享；官方
WebAgentTextEnv 构造器自带 `server=` 参数（可传共享 SimServer），
但 SimServer.user_sessions 是按 session 隔离的共享态、env 实例
上下文是实例属性——**定案=每 episode 一个 env 实例 + 共享一个
SimServer（server= 注入），asyncio 并发安全性在 WS-C 加专门测试**
（若串话则退到 per-worker env + 模块级 LuceneSearcher 缓存补丁）。
适配语义清单（b8/b9/b10 实证）：get_available_actions 返 dict
{"has_search_bar","clickables"}；clickables=按钮文本/asin/选项值的
**小写**裸串；动作 step 时拼 `click[值]`；search 用 `search[文本]`；
reset(session=int) 在 shuffle 后取 goal（创建前 random.seed=233）。

## WS-C / WS-D 计划（下一程）

- **WS-C 正反轨迹测试（自主）**：pytest 套件，驱动 **adapter 官方
  分支**——正轨迹：goal 官方 query 搜索→点 goal 自己的 asin→buy=
  高分（对比 goal 字段离线算的可达分）；反轨迹：买错商品→~0 分。
  外加并发串话测试（同 SimServer 两会话交错 reset/step）。依赖
  WS-A.3 落地后一起跑（队列 CPU 任务或开发机，跳过门=官方资产在
  场才跑）。
- **WS-D 两卡短闭环（自主）**：E2/E4 短跑 + E0 单人退化短闭环，
  benchmark_overrides flip fixture_mode=false，官方任务源+
  官方分 grader 全链实战；STAGE 5 门沿用 pilot 同款。正式 8 卡重跑
  **须先请示**。

## 12-14 WS-A.3 adapter 官方分支落地（97/97 绿，+13 新测试）

实现全在 `src/marl/envs/webshop.py`（官方栈惰性导入，开发机无依赖也能导入）：

- 常量：`OFFICIAL_GRADER_VERSION="webshop_official_reward_v1"`（与 fixture
  grader 身份分离，attach 即翻转）、`OFFICIAL_SHUFFLE_SEED=233`。
- **OfficialWebShopRuntime**（每进程共享）：一个 SimServer（`server=` 注入，
  每 episode 新 env 实例）；创建前强制 random.seed(233)；goal 定位=惰性构建
  库内 (asin, 归一化基指令) → shuffle 后位置 的索引，查不到即 RuntimeError
  **fail-loud 拒绝随机 goal**；每 episode 会话前缀带计数器
  （`<team>-a<slot>-e<n>-`），**会话键全局唯一而 session_int 只选 goal**——
  SimServer 按（带前缀）字符串存 user_sessions，同 goal 复用不会继承旧状态。
- adapter 官方分支：reset/step/score/get_available_actions/close 各加
  official 路由；动作映射 `search[q]` / `click[值.lower()]`（b8/b9 语义）；
  buy 时官方分随 step 返回（done=True）→ 存 session 并产出
  SealedSubmission(kind=purchase)；score() 返回官方分 + success=(r≥0.9999)；
  close() 清理共享 server 的 user_sessions 防长跑内存膨胀；团队串购锁
  照搬 fixture 语义。
- **goal 映射规则（重要发现，0/10587 缺失全量验证）**：frozen_goals 的
  instruction_text = 官方库 instruction **末尾句号替换**成
  ", and price lower than X dollars"（goal.py 的 server 侧 goal 也已拼接
  同款子句）——两侧统一 strip 价格子句 + 标点归一（弯引号/标点前空格/
  尾句号）+ asin 即可确定性配对；库内 (asin, 基指令) 重复键的内容
  （options）全等 → 任意命中皆等价。cli.official_webshop_tasks 的 goal
  映射补了 asin 字段（查找必需）。

### WS-A.3 迭代记录

- 初版索引键用库内 instruction 字段——真实 SimServer 的 goal 是 goal.py
  产物用 `instruction_text`（且已带价格子句）→ 键两侧不对称，fail-loud
  如期拦截（军规：fail-loud 设计立刻回本）。修复=两侧统一走
  official_goal_key（strip 尾句后比对基指令）。
- 单测发现 asin 归一化断言写错（key 保留 asin 原样不 lower）——修测试。

## 12-14 WS-C 真实环境正反轨迹+并发全绿（开发机直跑）

`tests/test_webshop_official_real.py`（AREAL_WEBSHOP_REAL=1 门控，默认套件
封闭 97 passed + 3 skipped）：运行树复用 b5 配方（官方 assets 只读 + 本地
pyserini 2.0.0 重建 indexes_1k），直接驱动 adapter 官方分支：

- **正轨迹 PASSED**：goal 官方 query → 搜索（必要时翻页 next >）→ 点 goal
  自己的 asin → **选中 goal_options 选项值** → buy → 官方分 **≥0.99 且
  success=true**，复跑分数逐位一致（确定性实证）。官方分构成（get_reward
  源码核实）=(属性命中+选项命中+价格门)/(属性数+选项数+1)×类型分——
  买对商品属性自动全配，选项须在页面上点选才计入。
- **负轨迹 PASSED**：同 query 买错商品 → 分数 <0.99、success=false。
- **并发无串话 PASSED**：两会话（不同 team/slot）交错 reset/search/drive/
  buy，各自观察文本/可点集合/最终分与单人基线**逐位相等**，会话 id 互异——
  **每 episode env + 共享 SimServer 设计在真实环境实证无串话**。
- 13 个 1k 库 goal 中 11 个可达（2 个 query 搜不到自家商品，属真实搜索
  质量波动，非适配问题）。

### WS-C 迭代记录（3 个测试侧坑，均非 adapter 缺陷）

1. 库文件 goals 无 query 字段（在 server goal 上）→ 首页搜不到目标；改从
   runtime.server.goals 取 goal。
2. _workable_goals 早停缓存只存 1 个 goal → 并发测试跳过；改全量扫描一次
   缓存。
3. 测试自己复用 team id（"solo"）→ 撞 adapter 的 instruction-hash 卫兵，
   挂在旧 finished 会话上——卫兵设计再次回本（测试改 per-goal 唯一 team）。

## WS-D：官方模式两卡冒烟（12-14 发车）

### 目的
在真训练链路里跑通"官方任务源 + 官方分"的完整闭环：不再是 fixture 数据，
训练的 8 道题来自冻结目标 train 切片 [1500, 1508)，奖励由官方 WebShop
环境在 buy 时真实给出（grader 身份 webshop_official_reward_v1），共享
OfficialWebShopRuntime 挂全量资产（5.5G 商品库 + Lucene 全量索引）。

### 车辆
- 车号 t-20261214205618-lblhl，2 卡 <GPU_NODE>（碎片分配，CUDA_VISIBLE_DEVICES=0,1 钉 2 卡语义），
  队列 <QUEUE_ID> / 优先级 5，挂载等待环 3600s + 平台自动重试 10。
- 脚本 scripts/areal_webshop_official_smoke.sh（tag=o1），提单 yaml
  job_yaml/s3_areal_webshop_official_smoke_20261214.yaml，console 落
  runs/areal_smoke_official/o1_console.log。

### 与 r18 冒烟脚本的差异（六处）
1. STAGE 0 官方资产门：全量商品库/人类目标/全量 Lucene 索引/冻结目标及
   manifest/两份依赖 tar 缺一即死——绝不静默回落 fixture。
2. STAGE 2b 官方栈依赖装进 AReaL 同一 venv（pip），装完组合门复验
   torch/vllm/areal 还能导入（防 pip 动了训练链）+ JVM 三层兜底。
3. STAGE 2c 运行树：官方 assets 只读软链，全量索引是 docvalues v0 无需重建
   （实测 pyserini 2.0.0 可读）。
4. STAGE 2d 配置门：在 5 分钟索引加载**之前**先跑 yaml 解析→官方任务 sha
   门→8 题切片断言——配置漂移当场死，不烧卡时。
5. STAGE 4 PYTHONPATH=运行树:marl src，trial=e2off-seed17（train.py 强制派生）。
6. STAGE 5 门：rc=0 + [marl-areal] 步行 + update_successful + 身份门 +
   fresh 门（精确串 Recovering from|Loading recover info）+
   **run_dir 实据门**（task_schedule.jsonl 必须 8/8 official-015xx 且
   evaluator_revision=webshop_official_reward_v1，index.jsonl 在场）。

### 发车前的门常量校准（军规：门常量必须用真实样例校准）
- p1 console 实证：task id 只出现在异常重试行（"[collector] group ws-fixture-
  000..."），健康运行的 console **永远不含 task id** → console grep task-id
  门必假 FATAL，已改查 run_dir 的 task_schedule.jsonl / index.jsonl（权威落点）。
- fixture grader 身份串 "webshop-fixture-grader-v1" 与 webshop.py 源码逐字
  核对一致（防泄漏门有效）。
- r18 console 实证 trial-name 出现在 LocalScheduler worker 启动行
  （--trial-name e2-seed17）→ 身份门 grep e2off-seed17 有效。

### 预期
- 每个 rollout worker 进程首次用官方环境时惰性加载全量索引（约 5.3 分钟、
  17.5G 内存，两 worker ≈ 35G，节点内存足够）。
- 全量索引单次真实搜索约 7.7 秒，episode 会比 fixture 慢——冒烟可接受；
  正式 8 卡重跑的吞吐问题留到请示时一并报。

### 迭代记录
（跑完后补）

### WS-D 迭代记录
1. **o1 首车 t-20261214205618-lblhl 三连骰输（12-14 23:35→12-15 02:37）**：
   三个 attempt 全部死于挂载等待环满 3600s（exit 97，df 实证零 juicefs
   挂载）。**根因不是服务抖动运气差，而是我丢了 12-11 的破局项**：pilot
   p3/p4 成功发车都是"纯 CLI + --juicefs_mount_configs 显式挂载"，而 smoke
   yaml 模板（r6 起沿用）本身不含该字段——r18 当年能赢是赶上骰子友好期。
   照抄 yaml = 裸奔。**军规：显式挂载是提交参数不是 yaml 字段，任何
   submit 都必须带 --juicefs_mount_configs（volume=<JUICEFS_VOLUME>,
   juiceFsCluster=<JUICEFS_CLUSTER>），无论走 CLI 还是 --filename 都要补上。**
2. **收线重提**：kill→stopped（1 分钟内）→delete→纯 CLI 重提（pilot 同款
   参数+显式挂载），新车 t-20261215033459-sga4g（03:34 提单，仍 tag=o1，
   脚本零改动）。守望 cron 换 8ad62654。
3. **o1 三车 t-20261215033459-sga4g 秒死（12-15 07:17）**：显式挂载版一次
   过挂载、STAGE 0/1/2/3 全过（uv sync 53min），但 **STAGE 2b 72ms 秒死
   ——`/dev/shm/areal_venv/bin/pip: No such file or directory`：uv 造的
   venv 不自带 pip**（本地实证：uv venv bin/ 下 pip 计数=0）。军规⑫生效
   期间不改在跑脚本：等 attempt 2 在 STAGE 2 烧着时杀车收线
   （kill→stopped→delete），改 STAGE 2b 为 `uv pip install --python
   $VENV/bin/python`（本地复刻验证 uv venv 装入成功），07:43 重提四车
   **t-20261215074312-1a1rr**（tag o1 不变）。**军规：uv sync 的 venv 一律
   用 `uv pip install --python …` 装额外依赖，别调 venv/bin/pip。**
4. **o1 四车 1a1rr 首攻推进（12-15 08:56→09:37）**：STAGE 2b uv pip 修复
   实证生效（40min 装完官方栈，组合门过）、2c/2d 配置门过，死在 STAGE 4
   首行——`train.py --experiment` 枚举白名单只有 e0/e1/e2/e4，没有 e2off。
   **处置=零杀车热修**：修复点在 marl 源码（train.py）而非执行中脚本，在跑
   pod 的 STAGE 4 是新起 python 进程届时才 import 源文件 → 直接给 train.py
   加 e2off 臂（语义与 e2 全同：team_size 3/communication/advantage team，
   身份独立防 run_dir 与 fixture 冒烟产物互撞），97/97 复绿后验 argparse。
   在跑车 STAGE 4 届时自动吃到修复版，省一轮杀车+53min uv sync 重跑。
5. **o1 四车 attempt 2 STAGE 4 首步再死（12-15 10:46）**：[marl-areal] 步行
   开跑后每个 episode 在 reset 处秒死——`load_products(None)` TypeError。
   **根因=全量变体缺默认值**：yaml 故意不设 official_items_file（全量语义），
   build_adapter 传 items_file=None 直通 SimServer；WS-C 测试当时显式传
   1k 路径把这条 None 路径盖住了，单测注入 StubServer 也碰不到——两套
   测试都没长在这条默认值路上。修复=Runtime __init__ 在 items_file 为
   None 时默认 webshop_root/data/items_shuffle.json（load_products 在
   human_goals=True 时自取同目录 items_human_ins.json），97/97 复绿。
   **军规：默认值语义（None=全量）必须被至少一条真实路径真实踩过，注入
   桩的测试不覆盖默认分支。** attempt 2 组重试耗尽后快速退场，attempt 3
   （自动重拉）将吃到修复版源码。
6. **o1 四车 attempt 2 无法自愈、收线重提（12-15 12:44）**：attempt 2 在
   STAGE 4 错误循环每小时 ~2 万行 traceback、组重试无界不退场——不等了，
   kill→stopped→delete 收线。**第六车 t-20261215124450-oom60（tag=o2，
   12:44 提单）**带全部修复版（显式挂载/uv pip/e2off 白名单/items_file
   全量默认），脚本零改动。守望 cron 换 fd4e2e92。
