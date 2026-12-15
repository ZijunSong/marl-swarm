# s³ 异质多智能体 RL 迁移 AReaL 后端（方案 v2）实验记录 — 2026-12-09

## 一、目的

把现有 marl-swarm 仓库的多智能体训练逻辑接到 AReaL 框架上跑真实 GPU 训练。
方案文档 `/mnt/songzijun/S3_异质多智能体RL_AReaL迁移与实验方案_v2.md` 的核心要求：

1. **新增一个"薄层"** `src/marl/backends/areal/`（五个文件），把现有代码的
   组队采集（GroupCollector）、队伍优势（TeamAdvantageAssigner）、协作图
   优势（GraphCreditAssigner）接到 AReaL 的低层接口上，而不是重写训练逻辑。
2. **锁定版本**：AReaL v2.1.2，commit `f5706481368e1c61dc4dbbb04561c6a881cc793a`。
   所有接口写法都先在源码里核对过，不靠猜。
3. **四组对照实验**：E0（单人基线）/ E1（同质队伍）/ E2（异质角色队伍）/
   E4（E2 + 协作图残差）。主对比是 E4 − E2。除角色和优势算法外，其他一切
   设置冻结且四组完全一致。
4. **关键数学（§5.1）**：队伍等权。一个队伍的每 token 权重是
   `T_all/(M·T_g)`（T_all=整步有效 token 数，M=队伍数含零 token 队伍，
   T_g=该队 token 数）。在 AReaL 的全局 token_mean 损失下，这正好让每个
   队伍对损失的贡献都是 1/M——我们已在源码里逐位核对过这个归约。
5. **阶段顺序**：Phase 0 = CPU 参考实现 + 全量测试通过（本阶段）；
   Phase 1 = 两卡真机验收（烟测通过后才上正式）。

## 二、实现

### 2.1 五个新模块（`src/marl/backends/areal/`）

| 文件 | 干什么 |
|---|---|
| `engine.py` | 把 AReaL 的推理引擎包成现有 `RolloutEngine` 协议。冻结采样（temperature=1、top_p=1、无惩罚）；每个请求带独立 seed；每个响应做四项校验（前缀回显、长度对齐、有限值、版本一致），不合格一律抛 `InfraError` → 整组重采 |
| `batch.py` | (a) 把一个完整题组导出成 AReaL 的轨迹张量（一行=一个生成片段；工具观测/通知只进上下文、不给梯度；(b) 零 token 队伍用一行全零 mask 的"占位行"保住题位；(c) `prepare_step_batch` 在整步批次上核对 P×G 分母、按 §5.1 公式做队伍等权缩放、派发前丢掉字符串身份字段 |
| `advantage.py` | AReaL 的 Advantage 钩子：把 token 位置的值移一位到"预测位置"（第 i 行 logits 预测第 i+1 个 token），其余字段按锁定版本的 `AdvantageResult` 契约填 |
| `workflow.py` | `MarlGroupWorkflow`：一次 `arun_episode` 调用 = 采一个完整题组（G 个队伍），内部复用现有 GroupCollector（整组重试、浪费记账），赋完优势、写完日志后导出 |
| `train.py` | 入口 `python -m marl.backends.areal.train --config configs/areal/xxx.yaml --experiment e2 --seed 17`：拼配置、校验冻结项并打印、导出固定任务日程、起 PPOTrainer |

### 2.2 配置（`configs/areal/`，遵守"yaml 不放 songzijun 根目录"）

- `s3_aggregation_2gpu.yaml`：两卡冒烟（P=1, G=2, 预算 1536, 上下文 4096）
- `webshop_2gpu_smoke.yaml`：WebShop 两卡冒烟（P=1, G=2, 预算 3072）
- `webshop_8gpu_pilot.yaml`：WebShop 八卡 pilot（2 trainer + 6 rollout，
  P=4, G=4, 预算 12288, 更新 30 次）
- 每份 yaml 上半是 AReaL 的键、下面是 `marl:` 块（P/G/预算/角色等）。
  入口会把 `marl:` 块剥掉再交给 AReaL（它的配置合并不接受陌生键），
  同时把两层配置的最终值存进运行目录的 `resolved_config.json`。

### 2.3 上游补丁（`patch/rl_trainer_marl_team_equal.patch`）

AReaL 的训练循环里没有"整步预处理"钩子，我们用一个小补丁（对锁定 SHA
做过 `patch --dry-run` 验证）在 `actor.compute_advantages` 之前插入：

- 用批次里的 marl 身份键做开关（非本项目的批次完全不受影响）；
- 调 `marl_step_preprocess`：核对清单、做 §5.1 缩放；
- 返回"空步"标志（T_all=0）：跳过优化器步进和学习率调度，任务日程照常
  计数，权重照常同步发布。

不打补丁时的兜底包装会在空步直接报错拒绝（宁可不跑也不做一次零优势更新）。

### 2.4 版本锁（`source.lock.json`）

AReaL SHA、九条已核对的接口事实、PyTorch/Python 现状、模型 revision 和
chat template hash 的"上车前必须钉住"占位、冻结采样/冻结训练项、环境与
数据的 digest 来源。正式跑之前会补齐 GPU 环境的真实行。

### 2.5 顺手修好的四个环境适配器 bug（原测试就挂着）

1. `exploration.py`：到达出口的原生终止没有封印 SealedSubmission → 补上。
2. `swe.py`：clamp 探针 base 和 gold 输出相同，起不到判别作用 → 改成
   `clamp(0,1,3)`（base 出 3、gold 出 1）并把探针挑选逻辑改为
   "从有序候选里挑第一个能区分 base/gold 的"。
3. `alfworld.py`：step 里查任务字典没初始化 → `__init__` 建 `_tasks`。
4. `webshop.py`：四个 bug——指令缓存 hash 用的是旧目标、搜索结果截断把
   目标商品截掉、"Buy Now"大小写不匹配、价格 `11.81.` 尾点崩溃。

## 三、验证（Phase 0 验收）

- `tests/test_areal_backend.py` 19 条全部通过，含 §6 要求的数字回归：
  - **CPU 参考路径 ≡ AReaL 路径**：参考实现按 `1/(M·T_g)` 加权，AReaL 路径
    按 §5.1 缩放 + 全局 token_mean，两条路径的损失在 ratio=1、越过裁剪
    区（0.5 / 1.5）、优势正负都有时**逐位一致**（误差 < 1e-9）。
  - 预测位置移位正确（含行尾无下一段的清零）。
  - λ_graph=0 时 E4 与 E2 在同一轨迹上逐位相等。
  - 整步内混版本被拒、清单与 mask 的 token 账不平被拒、P×G 分母错被拒。
  - 引擎适配器：混合版本/中止/前缀不回显/超上下文 → 全部拒绝；
    length → 正确映射；per-request seed 透传。
  - 三份 yaml × 四个臂全部通过冻结校验。
- 原有 `tests/test_env_adapters.py` 16 条修复后全绿。
- `tests/test_graph_credit.py` 14 条修复后全绿（见 §四 第 14 条），
  `tests/test_episode.py` 8 条修复后全绿（见 §四 第 11/12 条）。
- 全量 `pytest tests/` 见 §四 迭代记录第 7 条。

## 四、迭代问题与解决

1. **引擎返回 0 行会炸 AReaL 校验**：零 token 队伍最初导出 0 行，而锁定
   版本的 `RolloutGroup` 要求每个队伍行数 ≥1 → 改成永远给一行全零 mask
   占位行，队伍照样通过清单计入 M。
2. **动态继承 AReaL 类**：直接调 `RolloutWorkflow.__init__` 不会注册继承
   关系 → 用 `class MarlGroupWorkflow(*_workflow_base())` 动态基类写法，
   没装 areal 时 MRO 退化为 object，CPU 测试照常跑。
3. **后台 pytest 被平台杀**：长跑的后台测试进程被外杀过两次（exit 143），
   其中一次抓到的输出还是旧的 → 改为前台分文件跑，逐文件确认。
4. **优势键不匹配（最险的一个）**：`batch.py` 里自己造了个 tuple 子类当
   决策键，它的哈希恰好和冻结 dataclass `DecisionKey` 相同但 `__eq__`
   不相等——字典查不到时**静默返回 0**，所有优势会悄悄归零。写数字回归
   时被 `test_reference_and_areal_loss_paths_agree` 的非空断言抓出来 →
   改用真正的 `DecisionKey`。教训：相等性测试必须断言"非零/非空"，否则
   错误实现也可能"对得上"。
5. **AReaL 配置拒绝陌生键**：用户的 yaml 想同时放 AReaL 键和 `marl:` 块，
   但 OmegaConf struct 合并不认 → 入口先把 `marl:` 块剥掉、写一份净化
   副本进运行目录再交给 AReaL，原 yaml 保持单一来源。
6. **`load_expr_config` 的 argv 形状**：它的解析器要求 `--config <path>`，
   第一参数若以 .py 结尾会被当脚本名跳过 → 显式传 `["--config", path, …]`。
7. **全量测试**：分文件跑绿后，全量 `pytest tests/` 一次通过——
   **75 条全绿，29 秒**（中途被 test_episode 死锁卡过一次，见第 11/12 条
   修复）。Phase 0 验收标准"完整测试通过"达成（2026-12-09）。
8. **题组清单会被同名覆盖**：group_id 原来只含 (题, 臂, 槽位)，同一道题在
   后续更新里重采时会把上一步的清单文件覆盖掉 → group_id 加入权重版本
   `u{weight_version}`，保证每个更新内的清单文件唯一、消费一次。
9. **AReaL 配置命令行覆盖是 hydra 语法**：`parse_cli_args` 底层走 hydra
   compose，覆盖项必须写 `experiment_name=xxx` 而不是
   `--experiment-name=xxx`（对照官方示例确认）。Phase 1 上车时还要实测
   hydra 对仓库外 `--config` 相对路径的解析（锁定版本的标准加载路径，
   预计可用，列入两卡冒烟检查单）。
10. **空步批次不自洽**：T_all=0 时 `prepare_step_batch` 原来提前返回、不写
   `marl_scaled_adv`，而 Advantage 钩子无条件读这个键 → 空步会 KeyError。
   修复：空步也写一份全零的缩放优势（可训练位置本来就是全零 mask，数值
   无影响），再打空步标志；补丁侧照旧跳过优化器步进与学习率调度。
11. **TeamEpisode 直接调 run() 死锁**：直接 `run()` 不经 TeamRunner 时
   members 是空的，监督者等不到任何成员 → run() 开头加幂等 guard
   （没 setup 就先 setup；TeamRunner 路径 setup 已跑，等于无事发生）。
12. **监督者静默判定被停车成员卡死**：某成员脚本耗尽进入 IDLE 但还有
   未读消息时，"待处理消息"条件永远不满足 → 静默终止永不触发、整队挂起
   （全量测试卡死 53 秒的根因）→ 待处理判定排除 IDLE 成员；同时给
   message/read/check_notification/read_artifact 四类工具补上
   TOOL_REQUEST/TOOL_RESULT 审计对（与其它工具同预算口径），事件 id 用
   `{event_id}:request` / `{event_id}:result` 派生（EventReducer 按
   event_id 全局去重，直接复用会撞）。
13. **message_read 边双重前缀被拒**：`_first_decision_after` 返回的已是
   完整节点 id，拼边时又加了一层 `decision:` 前缀（变成
   `decision:decision:d3`）→ 落进 missing_node 拒绝桶，读消息这条信用
   路径整体失效 → 直接用返回的完整 id。
14. **图信用指标与测试期望偏离规格**：(a) `credit_decisions` 原来统计
   "图里可训练决策数"，改成统计"实际拿到非零图信用的决策数"（无锚点
   流入时为 0，与测试断言一致）；(b) 两条进度锚点测试的期望值算错——
   漏了公式里的 max(1,·)，且单锚 0.125 无公式来源；按规格公式
   q=0.5·d/max(1,Σ|d|) 修正为 0.25 与 0.25/0.20；(c) 残差资格测试第三条
   期望 `{}`，但规格（v2 方案 line 202）规定 |C_g|≥2 就必须算残差
   （token=0 的 d3 被排除，d1/d2 应得 ±1.0）→ 修测试不改实现。
   原则：**测试期望与规格冲突时以规格文档为准**，两条都是测试方算错，
   实现与规格逐字一致。
15. **fileroot 键放错层级 + 嵌套必填项没填**：最初 yaml 把 `fileroot` 放
   顶层——锁定版里它在 `cluster.fileroot`，hydra compose 直接拒绝；且
   saver/recover/evaluator/stats_logger/rollout/actor 都有必填的
   experiment_name/trial_name(+fileroot)，官方 countdown 模板的写法是
   `${experiment_name}`/`${trial_name}`/`${cluster.fileroot}` 插值补齐。
   三份 yaml 已按官方模板重写；底座路径 Qwen/Qwen3-4B-Instruct-2507 以
   `actor.path` + 顶层 `tokenizer_path: ${actor.path}` 固定。
   **hydra 对仓库外绝对路径 --config 的解析已实测通过**（CPU 探针：
   sanitize 副本写进运行目录形态的路径，覆盖项与冻结字段全部正确解析）。
16. **冻结校验函数只吃 dict**：`validate_frozen_settings` 原来只处理
   合并 dict；resolved PPOConfig 是 dataclass，且 `actor.kl_ctl` 解析后
   变成 KLControllerConfig 对象（horizon/method）不是浮点 → 加
   `_cfg_get`/`_nested_get` 双形态读取 + kl_ctl 特判读 `.horizon`。
17. **AReaL 官方 vllm 变体安装链的集群网络死角（自举 r1→r3）**：
   r1：`uv sync --extra cuda` 依赖两个集群不可达源——megatron-bridge 0.6.0 钉死
   github release URL、torch 系钉死 pytorch-cu129 索引，3 次重试连接超时 rc=2。
   r2：第一次修正（剥掉含 pytorch-cu129 的行）又踩 uv schema——无名
   explicit 索引 + 空 torch 源键都被 uv 拒绝（tomllib 只查语法不查 uv schema，
   本地校验过了照样死）；且 `bash 脚本 | tee` 把退出码吃掉，平台误报 succeed。
   r3：补丁改整块删 `[[tool.uv.index]]` + 删空源键，并用 uv 本体 `--dry-run`
   在开发机全量预验证（torch==2.10.0 / vllm==0.19.1 / transformers==5.7.0
   解析自洽、无 megatron）；image_command 用 PIPESTATUS 透传真实退出码。
   megatron 系不进冒烟同步集（FSDP+vllm 路径 LAZY_IMPORTS 永不触发，已核实）。
   uv 缓存落 /mnt 预热，r2/r3 复用。另外：pod 内 tee 到共享盘的 console
   文件在开发机侧始终不可见（juiceFS 视图滞后），排障一律走
   `cml custom_train logs`。
18. **镜像截断包 + uv 超时 + 日志缓冲三连（自举 r3→r4）**：r3 两次尝试都死在
   `deepspeed==0.18.9` 的**同一个字节偏移**（byte 3846656，`Invalid tar file →
   operation timed out`）——这不是随机瞬态，是内网镜像上这个包的归档副本被截断，
   每次下载同样死法。deepspeed 是 `nvidia-modelopt[hf]`（pyproject 基础依赖，
   非 extra 门控）拖进来的；grep 锁定源码全包**零处 import modelopt/deepspeed**，
   对 FSDP+vllm 路径纯属依赖图赘肉 → r4 用 `uv sync --no-install-package
   nvidia-modelopt --no-install-package deepspeed` 跳装跳下载（锁与解析不动），
   并加 `UV_HTTP_TIMEOUT=300`（uv 默认 30 秒 HTTP 超时对慢镜像流太紧）。
   另外 r3 的 `uv sync | tail -25` 把输出缓冲到流结束，15 分钟无日志像卡死
   （tail 缓冲缺陷，冒烟脚本同期已修）——自举脚本 r4 起同样改为落盘全量日志
   （`runs/areal_env/uv_sync_r4.log`）+ 60 秒心跳（心跳只测 /tmp venv 体积，
   **/mnt 缓存的 du 在 juiceFS 上超过 2 分钟不可用**，本地干跑实证）；失败时
   先吐日志尾部再重试。本地 `uv sync --dry-run` 全链验证过（exit 0、
   deepspeed/modelopt 不在安装计划、vllm==0.19.1 与锁一致）。
19. **r4：/tmp 容量上限杀安装（No space left on device）**：镜像当天整体抖动
   （deepspeed 截断 + ruff wheel 3 次重试 CONNECT 超时），r4 重试最终把 360 包
   全部下完（torch 873MB 淌了 ~2 小时，约 180KB/s），但在向 /tmp/areal_venv
   拷贝安装阶段死掉——节点 /tmp 容量上限 ~10G，venv 装到 9.9G 时拷 4GB 的
   `libtorch_cpu.so` 报 `No space left on device (os error 28)`。全部下载已进
   /mnt 缓存零浪费。**修复（r5）：venv 改放 /dev/shm**（tmpfs≈一半内存，大内存
   节点充裕；缓存仍留 /mnt 持久复用），STAGE 0 加 `df` 探针（<20G 直接报错
   退出），另加 `UV_HTTP_RETRIES=8`（uv 默认内部重试 3 次对抖动镜像不够）。
   两脚本（bootstrap + GPU smoke）同步修。教训：**大 venv 的目标路径必须先探
   容量再动手**；跨文件系统（/mnt 缓存 → 本地 venv）硬链接必失败，全拷贝安装
   10GB 约需 50 分钟。
20. **r5：探针 bug + 真相（容器 overlay 根只有 10G）**：r5 的 df 探针查的是
   **尚不存在的** `$VENV` 路径——df 对不存在路径回落到当前目录（overlay 根），
   报出误导性的 0M。真实约束比预想更紧：/tmp 就在容器 overlay 根上、**总共
   只有 10G**，/dev/shm 未见独立挂载。r6 修复两件事：(a) 探针先 `mkdir -p`
   再 df 真实挂载点，候选（/dev/shm → /var/tmp → /tmp → /data → /disk1 →
   /home）按顺序选第一个 ≥9G 的；(b) **venv 瘦身适配 10G overlay**：
   `--no-dev`（dev 组=ruff/clang-format/ipython/jupyter-book/mdformat 系文档
   工具，锁文件核实，areal 源码零 import）+ CPU 自举跳装 20 个 nvidia-* CUDA
   库（~4G，CPU 节点死重；torch 对缺失 CUDA 库优雅降级 `is_available()=False`，
   `import torch`/`import vllm` 不受影响——litellm/gradio/pyarrow/ray 是基础
   依赖必须保留）。瘦身后 ~8G，10G overlay 留 2G 余量。STAGE 3 的 vllm import
   在 CPU 节点降为警告（真复核在 GPU 冒烟）；GPU 冒烟脚本保留 nvidia 库、
   只加 `--no-dev`，探针阈值 15G。预算：13.5G 全量 − 4G nvidia − 1.5G dev
   ≈ 8G。
21. **r6：安装全绿但 import 死——torch 2.10 在 import 时就吃 CUDA 库**：
   r6 瘦身版零下载、拷贝安装全绿（/dev/shm 504G tmpfs 探针通过），但
   `import torch` 直接炸：torch 2.10 CUDA wheel 的 `import torch` 会加载
   `libtorch_global_deps`（链接 libcudart.so.12），失败后 `_preload_cuda_deps`
   要求 libcublasLt 等全套 nvidia 库，缺库就 ValueError——**"CPU 节点缺 CUDA
   库优雅降级"对 torch 2.10 不成立**；且 `import areal` 经
   torchdata.stateful_dataloader 急切 `import torch`，绕不开。r7 定案：
   venv 留 /dev/shm（实测 504G tmpfs，全量 12.5G 无压力），nvidia 库全部恢复，
   只跳 dev 组 + modelopt/deepspeed；包全在缓存，零下载。
22. **r7：全链几乎通——探针自身断言过时**：r7 STAGE 3 实证 areal + torch
   2.10.0+cu128 + transformers 5.7.0 + **vllm 0.19.1 在 CPU 节点全部 import
   成功**（nvidia 库补齐后连 vllm 都能导入），补丁完整性过；最后死在探针
   自己写的 `config.actor.kl_ctl.horizon` 断言——**load_expr_config 返回的
   `kl_ctl` 就是 float（'float' object has no attribute 'horizon'）**，
   dataclass 化发生在更后面的 trainer 阶段。train.py 的冻结校验器本来就是
   float/dataclass 双形态读取（设计押对），探针 heredoc 修为双形态；
   source.lock.json 该条事实已改写（旧说法"解析后变 dataclass"是错的）。
   r8 重发：STAGE 2 的 12.5G 拷贝安装 ~55 分钟不可省（/dev/shm 随 pod 亡，
   /mnt 缓存可复用），全链预计 ~75 分钟。
23. **r8：环境+探针真绿，但 pytest 静默没跑（脚本漏洞，如实记 partial）**：
   r8 全链 rc=0（STAGE 0-4 OK），env report 落盘：python 3.12.13 / torch
   2.10.0+cu128 / transformers 5.7.0 / vllm 0.19.1（CPU 节点）。穿透日志发现
   STAGE 3 的 pytest 行实际输出 **"No module named pytest"**——--no-dev 把
   pytest 砍了，而 pytest 步骤没判退出码，错误被管道吞掉、STAGE 3 照常打 OK。
   **r8 的 succeed 是部分绿：环境链+hydra 探针真实通过，75 条回归未验证。**
   修复（r9）：pytest 显式 `uv pip install` + 退出码判死 + 全量输出落盘
   `runs/areal_env/pytest_<TAG>.log`。教训：**验证步骤的输出必须检查退出码，
   "没报错"不等于"跑过了"**；--no-dev 与测试依赖的交互要显式处理。
24. **r9：pytest 门抓到真接口漂移——真包没有 min_p 字段**：r9 退出码门正常
   工作（3 failed / 72 passed → rc=1 FATAL），3 条全挂引擎适配器测试，根因
   唯一：真 `GenerationHyperparameters`（v2.1.2 @ 锁定 SHA，cli_args.py:172）
   **没有 `min_p` 字段**，engine.py 的 FROZEN_SAMPLING 按想当然的字段集传参
   → TypeError。dev 机 75/75 全绿是因为没装 areal 包（走 SimpleNamespace 桩，
   什么都接受）——这正是自举任务存在的意义：**"AReaL 真包在场时回归仍绿"
   只有装了真包才验得出来**。修复：FROZEN_SAMPLING 对齐真 schema（删 min_p，
   "无 min_p 惩罚"由字段缺席天然保证；top_k 改用 AReaL 自己的禁用口径
   int(1e8)=全词表，不依赖 vllm 的 -1 哨兵值穿透框架）；真包完整字段集已
   核实入 source.lock.json（17 字段；frequency_penalty/seed/lora_name 真实
   存在；vllm_remote.py 把 gconfig 字段直接拍平进请求 payload、greedy→
   temperature 0.0、seed 非空即透传=§4.1 派生 seed 设计吻合）。原则：**修正
   冻结契约到真 schema，而不是加静默字段过滤掩盖漂移**——漂移就该在门上炸。
   dev 机 75/75 复绿后发 r10。
25. **r10：CPU 自举线正式全绿收口（2026-12-10 11:28）**：t-20261210102400-23w7u
   succeed rc=0，STAGE 0-4 全过：环境链（torch 2.10.0+cu128 / transformers
   5.7.0 / vllm 0.19.1，env report 落盘）+ hydra 探针（仓库外路径/覆盖项/
   冻结双形态）+ **75 条回归在真 AReaL 包在场时全过（45.82s，
   pytest_r10.log）**——min_p 修复在真包上生效。r8（部分绿）→r9（抓漂移）
   →r10（全绿）三步闭环，Phase 1 的"队列侧安装链+真包回归"前置达成。
   随即发 2 卡 webshop 冒烟 t-20261210113130-tigyu（1 节点 × 2 卡 <GPU_NODE>-80G，
   队列 <QUEUE_ID> / 优先级 5 / <QUEUE_TAG>，任务 YAML 收纳 job_yaml/）：
   STAGE 0 预检（2 卡+模型+补丁）→ STAGE 2 缓存热安装 → STAGE 3 模型身份
   钉扎（revision/chat template hash，回填 source.lock 两个 PIN 占位）→
   STAGE 4 真实训练 1 次更新（e2/seed17）→ STAGE 5 门（[marl-areal] 日志/
   冻结打印/步进尾巴）。
26. **冒烟 r1：GPU 节点上 /mnt/songzijun 命令启动时不可见（挂载就绪时序）**：
   t-20261210113130-tigyu 排队 ~2h 后分配（13:23），容器启动 30s（等 master
   svc DNS）后立即执行 image_command，`bash` 与 `tee` 双双 No such file——
   该 GPU 节点（hd1-…-<NODE>）的 juicefs 挂载此刻尚未就绪。对照本空间历史
   成功 GPU 任务（dmr9r 等）：均无显式 juiceFsMountConfigs（挂载是 workspace
   默认注入）且 imageCommand 为**内联脚本**、不直接 bash /mnt 路径——间接
   佐证挂载就绪存在时序波动。退出码门正常工作（bash 127 → PIPESTATUS →
   failed，没有被平台误报 succeed）。修复（r2 = t-20261210132626-aa9dg）：
   image_command 前置挂载就绪等待环（每 10s 探脚本路径，上限 600s）+ 超时
   打印 hostname/mount/df 诊断后 exit 97 + tee 目录先 mkdir。教训：
   **GPU 节点上直接 bash /mnt 路径的任务，image_command 必须带就绪等待环；
   CPU 节点 30s 内挂载就绪的经验不能平移到 GPU 节点**。
27. **冒烟 r2：碎片节点根本没有 juicefs 挂载（非时序问题）+ 排队军规**：
   r2（t-20261210132626-aa9dg）排队 ~3.5h（被队头 48 卡 gang 任务 eiidx 卡住：
   33→51 空闲都放不下它、又把 2 卡任务压在身后；eiidx 最终落位吃 48 张），
   16:46 上卡后等待环等满 600s，诊断输出 `mount | grep -i juicef` 为空、
   /mnt 下只有 overlay——**2 卡碎片分配的节点完全没有 workspace 默认挂载**，
   不是就绪时序（r1/r2 两个碎片节点一致；历史成功的 GPU 任务全为 8 卡整
   节点，m4vrm/dmr9r 均无显式挂载配置却能用 /mnt）。绕行尝试均不通：
   Dev 队列 17685 拒收 custom_train（只供开发机/模型服务）；**优先级 8 按
   《训练队列GPU使用规范.md》须先报管理员审批，不可自行提档**。
   修复（r3）：改按**整节点 8 卡**提交（与全部历史成功任务同形态），
   脚本/config 一字不动（保持 2 卡冒烟语义），image_command 加
   `export CUDA_VISIBLE_DEVICES=0,1` 使可见卡数与 config 一致，其余 6 卡
   闲置 ~1.5h 属 smoke 级一次性代价。教训：**小卡数碎片 pod 没有 workspace
   共享盘挂载，凡需 /mnt 数据/脚本/日志的任务必须整节点申请**。
28. **r3 整节点也死于零挂载 → 三连败根因改判：集群 juicefs 挂载服务间歇性
   抖动（逐 pod 掷骰子）**。r3（otyti）8 卡整节点（<NODE>）04:36 上卡，
   等满 600s 零 juicefs 挂载（`mount | grep juicef` 空、/mnt 只剩 overlay
   100G），04:46 exit 97。反例链推翻全部此前假设：**同节点同时刻可反**
   （aa9dg 12-10 16:46 在 <NODE> 失败 ↔ apixs 12-11 03:09 在**同一
   <NODE>** ~40s 挂载就绪成功）；**同时刻可反**（04:36 otyti 失败 ↔
   04:47 pswih 正常读 /mnt）；碎片/整节点、CPU/GPU 都有成败案例。抖动自
   12-10 下午开始（上午 qhm7o 等历史任务正常）。**三连败升级文档已按规范
   落盘 `docs/gpu_node_juicefs_mount_flap_escalation_20261211.md`**（含
   证据表 + 请用户向管理员报告 / 提供 juicefs 卷名走显式
   juiceFsMountConfigs 两条请求）。防御（r4 = t-20261211045419-4zufb）：
   等待环 600s→3600s（180×20s+心跳）+ **enableRetry=true（JobFailed）**
   ——挂载缺失 exit 97 触发平台自动换 pod 重试（r1/r2/r3 全是
   enableRetry=false 才一击即死）。教训：**共享盘挂载缺失不是节点/分配
   形态属性，是集群级间歇故障——凡依赖 /mnt 的队列任务必须自带
   "等待环+超时退出码+平台自动重试"三层兜底**。
29. **r7：显式 juiceFsMountConfigs 一发破局（12-11 21:41，30 小时阻塞解除）**。
   用户提供本空间 juicefs 卷名 `songzijun` / 集群 `<JUICEFS_CLUSTER>`
   （出自早前 agent 指令存档），按"显式挂载+纯 CLI 提交"路径发
   r7=t-20261211202543-lpbv2（2 卡碎片，<NODE>）：
   `--juicefs_mount_configs '[{"volume":"<JUICEFS_VOLUME>","mountPath":"/mnt/songzijun",
   "juiceFsCluster":"<JUICEFS_CLUSTER>","readOnly":false}]'`。**pod 上卡即有挂载，
   STAGE 0 OK (2 GPUs) 一次通过**——对比默认注入 17 连败，坐实"默认注入
   坏死、显式挂载直通"。键名坑：CLI/服务端校验的键名是 YAML 模板里的
   `juiceFsCluster`，用户指令中的 `endpoint` 会被拒（"juicefs 卷 endpoint
   不能为空"）。r5（8 卡整节点 11 把）/r6（2 卡碎片 8 把）全部骰子输光后
   经用户确认 kill 释放。教训：**显式挂载配置是默认注入故障时的第一绕行
   路径（此前推断正确，只缺卷名/集群名）；历史任务不带显式挂载也能用的
   事实说明故障始于 12-10 下午**。
30. **r7 死因=配置缺 vllm.model 插值（真训练链首次跑通到起服才炸，修复即发
   r8）**：r7 挂载直通后一路走完 STAGE 0-3 与安装链（STAGE 2 缓存热装 ~55min
   全过），STAGE 4 起服时 vLLM APIServer 加载 `Qwen/Qwen3-0.6B`（AReaL 服务
   入口内部默认）炸在离线 OSError。根因：官方 countdown 模板的 `vllm:` 块
   带 `model: ${actor.path}` 插值，我们重写的 yaml 里 `vllm:` 块只放 lora
   两项、漏了 model——vLLMConfig.model 留空字符串，`get_py_cmd` 跳过空值
   字段 → 命令行没有 `--model` → vLLM 用内部默认。修复：三份 config
   （smoke/pilot/aggregation）的 `vllm:` 块补 `model: ${actor.path}`，dev
   pytest 19/19 复绿。r7 终止（同 r5/r6 必输处置），r8 =
   t-20261211225849-dymhl 带修配置重发。教训：**对照官方模板重写 yaml 时，
   逐字段比对过一遍再交——漏一个插值字段就会静默落到框架内部默认值**。
31. **r8 死因=引擎 worker 被分了 0 张卡（config 缺官方模板的 scheduling_spec
   块，本地调度器给空 CUDA_VISIBLE_DEVICES）**：r8 一路走到 STAGE 4 起服，
   `--model` 插值修复已生效（banner 正确显示 Qwen3-4B 本地路径），但
   vLLM APIServer→EngineCore→WorkerProc 全链 torch.cuda 不可用，死在
   `AssertionError: DP adjusted local rank 0 is out of bounds`（vLLM 0.19.1
   gpu_worker.py:243，device_count()==0 时必然报这句）。穿透三层日志+源码
   定案：LocalScheduler 日志 `Worker actor/0 started (GPUs: [])`、
   `rollout/0 (GPUs: [])`——v2.1.2 里引擎 worker 是 RPC server 进程，
   scheduling.gpu 默认 0，而 local.py 无条件把
   `CUDA_VISIBLE_DEVICES=",".join(gpu_devices)`（=[]→空串）写进 worker
   env，引擎子进程继承空值 → 全进程树看不到卡。官方 countdown 模板的
   actor/rollout 都带 `scheduling_spec: [{task_type: worker, port_count: 2,
   gpu: 1, mem: 32, cmd: python3 -m areal.infra.rpc.rpc_server}]`（rollout
   控制器还会把 spec.gpu 提升为实例大小，前提 gpu>0）。修复：三份 config 的
   actor+rollout 块补 scheduling_spec（gpu:1；pilot 8 卡=d2 trainer×1 卡 +
   d6 rollout×1 卡，正好铺满 8 卡不闲置）。r8 终止，r9 =
   t-20261212004358-7oxah 重发（显式挂载+两条 config 修复齐备）。教训：
   **"对照官方模板重写 yaml"要落到模板的每一块，省略整块（如
   scheduling_spec）比漏一个字段更致命；引擎 worker 分 0 卡在
   vLLM 侧的报错（DP adjusted local rank out of bounds）完全不带 GPU 分配
   语境，必须穿透到调度器日志的 `GPUs: []` 才能定案**。
32. **r9 死因=workflow 跨 RPC 实例化 kwargs 为空（scheduling_spec 修复后链路
   大幅推进：起服→训练→第一次 rollout submit 才炸）**：v2.1.2 的官方传法
   （countdown 同款）是 `trainer.train(workflow="可导入字符串",
   workflow_kwargs={...})`——传**实例**也会被 RolloutController 转成
   `module.ClassName` 字符串丢弃，rollout worker 用 workflow_kwargs 重新
   实例化；我们传实例、kwargs=None → worker 侧 `MarlGroupWorkflow()` 空参
   → 缺 cfg。修复：(a) workflow.py `__init__` 支持 `marl_spec` 重建路径
   （纯 JSON 元组 experiment/seed/yaml 的 marl 块 → resolve_marl_config
   本地重建 cfg，干跑验证与主进程 cfg **逐位一致**；tokenizer 也改收路径
   字符串 worker 侧自己加载）；(b) train.py 改传字符串+全 JSON 安全的
   workflow_kwargs。全量 pytest 75/75 复绿。r9 终止，r10 =
   t-20261212021133-skdyk 重发（三修复+scheduling_spec+workflow kwargs
   齐备）。教训：
   **跨进程的 workflow 永远按"字符串类路径+自足 kwargs"传，实例在 RPC
   边界上只是个类名；kwargs 必须不含内存对象引用**。
33. **r10 死因=tokenizer 协议失配（workflow kwargs 修复实证生效：逐 episode
   执行已开跑）**：runtime 的 Renderer/TeamRunner 契约是 marl 的
   TokenizerProtocol（name/revision/encode/decode，HFTokenizer 包装器
   name="hf"），而 AReaL 路径加载的是**裸 HF Qwen2Tokenizer**（无 .name）→
   每个 episode 死在 `renderer.py:176: if tokenizer.name == "hf"` 的
   AttributeError，引擎侧无限重试打满日志。修复（不动 Renderer）：(a)
   HFTokenizer 加 `from_raw` 类方法，把已加载的裸 HF tokenizer 包进 marl
   协议（不重新读盘；name="hf"、revision 取 getattr 或 unknown）；
   (b) workflow 分流——`self.tokenizer`（裸对象）只给引擎路径
   （ModelRequest.tokenizer，AReaL 的 RPC 序列化只认 HF 原生类），
   `self.protocol_tokenizer`（包装对象）给 TeamRunner/Renderer。CPU 干跑
   验证两种 tokenizer（Hash/裸 HF 模拟）的 template_revision 都正确；全量
   pytest 75/75 复绿。r10 终止，r11 = t-20261212033221-zojvp 重发。教训：
   **同一资源两条消费路径的协议不同时（引擎 RPC vs 本地 runtime），在
   分发点显式分流，不要让一个对象硬吃两套契约**。
34. **r11 死因=每请求两处构造错（tokenizer 修复实证生效：episode 全链
   跑通、collector 真实重采）**：所有题组耗尽 3 次整组尝试，底层是每个
   engine 请求都被 vLLM 拒：(a) **seed 溢出 400**——derive_request_seed 取
   sha256 8 字节 u64，会超 vLLM API 校验上限 int64（9223372036854775807）
   → 掩到 63 位（确定性不变）；(b) **lora_name 404**——我们传了带版本的
   policy 标签 `areal-weights-0-v0`，而 AReaL 契约是 payload model =
   `f"{lora_name}-v{engine 版本}"`（io_struct.get_versioned_lora_name），
   服务端注册名 `default_lora-v0` → gconfig.lora_name 必须传裸名
   "default_lora"，policy 标签只进日志。75/75 复绿。r11 终止，r12 =
   t-20261212044941-o4lz3 重发。教训：**对接框架 API 时先核对"框架侧
   还会再加工"的字段（版本后缀是框架拼的、上限校验在网关层），别拿自己的
   命名/数值直接塞**。
35. **r12 死因=整步预处理拿到 0 份题组清单（前六层修复全部实证生效）**：
   r12 里挂载/安装/起服/worker 分卡/workflow RPC/tokenizer/每请求字段
   七层全过——vLLM 起服吃卡、CUDA graph 捕获、episode 真跑完、题组清单
   落盘（journal 里有完整 group：2 队 1297 有效 token，与 n_teams=2 门
   完全对得上）——最后死在训练侧预处理：`step manifests count 0 teams,
   expected 2`。根因两处：(a) **to_areal_group 导出的 traj 忘了带
   marl_group_id**——顶层的字符串身份只放了 task/team/decision/span 四个
   id，清单按 group id 反查时每行拿到 None → 清单列表为空 → 分母门报 0；
   (b) **load_step_manifests 没去重**——一个 traj 每行重复同一个 gid，
   逐条加载会把 manifest_teams 膨胀成 n_teams×行数，同样炸门。CPU 测试
   全绿是因为测试桩单独造 batch+manifest，从没把"导出→反查"整条线接起来
   跑过。修复：traj 补 marl_group_id 行级列表 + 反查按 gid 去重（保持
   首现顺序）；新增整线回归测试（to_areal_group → journal 落盘 →
   load_step_manifests → prepare_step_batch 全链，含清单缺失显式报错、
   以及 prepare_step_batch 原地删字符串字段后 traj 不再带 gid 的语义）。
   76/76 复绿。r12 终止，r13 重发。教训：**两侧契约（导出方写什么键、
   消费方按什么键反查）必须有一条端到端测试焊住，桩件拼装的假 batch
   测不出接线断层；另外框架把 traj 原样透传（serialize_value 对
   dict/list/str 递归透传，已核实），字符串键跨 RPC 存活是安全的**。
36. **r13 死因=控制器侧首读 RTensor（清单接线修复实证生效）**：预处理门
   放行——清单反查命中、n_teams=2 与 expected 对齐——死在下一层
   `team_token_counts`：`'RTensor' object has no attribute 'tolist'`。
   根因：AReaL 在引擎 RPC 返回边界把 traj 里的张量 remotize 成 RTensor
   （HTTP 分片引用，guard/engine_blueprint.py:672）；官方控制器侧路径
   从不直接读这些张量——都是整包传给引擎 RPC、由服务端 localize
   （engine_blueprint.py:516）。我们的整步预处理是第一个控制器侧张量
   消费者，必然撞上。修复=定点物化：预处理只把实际读的五个字段
   （loss_mask/marl_raw_adv/marl_task_slot/marl_team_slot/versions）
   `to_local()` 原地展开，其余字段保持官方 RTensor 往返；物化产生的
   控制器侧 fetch buffer 副本用 `clear_fetch_buffer(sids)` 定向释放
   （防每步 RSS 增长）；下游不受影响——重写的键随下一次 RPC 的
   serialize_value 内联传输，未动键照旧服务端 localize。注意
   RTensor.localize 返回重建副本（写不回原 traj），必须逐字段原地展开。
   77/77 复绿（新增鸭子类型 RTensor 物化测试）。r13 已停车删档清
   journal，r14 重发。教训：**框架的"惰性张量"边界（remotize/localize）
   是隐形契约——控制器侧新消费点必须自己物化，且只能物化自己读的字段；
   RTensor.localize 整包调用给副本不给原地，写回语义要求逐字段置换**。
37. **r14 死因=双保险撞车（RTensor 物化实证生效：预处理门+整步审计全
   过，stats 打印 M=2/T_all=1313/712+601 零残差）**：审计通过后立刻又报
   `step manifests count 0 teams`——marl_step_preprocess 被调了两次：
   补丁后的 rl_trainer 在训练循环直调（第一次全过并原地消费 batch：
   字符串字段按设计删除、scaled adv 挂上），而 main() 同时还装了
   install_step_preprocessing 的 fallback 包装（包住 actor.compute_advantages，
   第二次对已消费 batch 再审计 → gid 全无 → 0 清单炸门）。fallback 本是
   "补丁未生效"的兜底，两路同开即 bug。修复两层：①main() 不再装
   fallback 包装（补丁 STAGE 0 已 dry-run 验证，函数保留给未打补丁的
   CPU/测试环境）；②marl_step_preprocess 加重入保护——batch 呈已消费
   形态（marl_scaled_adv 在、marl_group_id 无）直接放行返回首调用判定。
   78/78 复绿（新增重入幂等测试）。r14 已停车删档清 journal，r15 重发。
   教训：**兜底路径与主路径同时激活会双重消费同一份原地状态；原地消费
   型钩子必须自带重入幂等门，"兜底"须写清激活条件并在主路径下显式
   关闭**。

## 五、下一步（Phase 1，待两卡验收）

38. **r15 死因=ppo_update 首过 CUDA OOM（r12-r14 修复链全实证生效：清单
   接线→RTensor 物化→重入门全过，审计链 stats M=2/T_all=1313 首次走到
   真 ppo_update）**：actor/0 单笔申请 21.95 GiB 爆卡——整卡 75.24 GiB
   已用、仅 3.93 GiB 空闲、另有 24.13 GiB 是碎片化的
   reserved-but-unallocated（申请块无法从碎片里切出）。根因是我们三份
   yaml 的 `ppo_n_minibatches: 1`：AReaL 在 actor.ppo_update 里用
   `split_training_batch_into_microbatches(n_mbs=ppo_n_minibatches)`
   切微批（actor.py:666），n_mbs=1 即整步 batch（4 行×padding 后宽度）
   一把过 forward/backward，logits 类大张量单笔爆量。修复两层：①三份
   yaml 改 `ppo_n_minibatches`（smoke/aggregation=2、pilot=4，按各行数
   等比），官方 `prepared_loss.for_steps` 按微批归并损失，token 级
   team-equal 缩放不受切分影响（契约安全，纯框架机制）；②smoke 脚本
   STAGE 4 加 `PYTORCH_ALLOC_CONF=expandable_segments:True` 化解碎片。
   78/78 复绿 + yaml 解析/脚本语法双验。r15 停车时发现 retry 车已在
   跑（enableRetry 自动重拉，第 3 次实证）——恰逢脚本已编辑（军规⑫
   边界），立即 kill→stopped→delete→清 journal，r16 干净重发。教训：
   **ppo 微批数是显存契约的一部分，n_mbs=1 只适合逐 token 极小 batch；
   队列任务收线必须在 submit 后立刻确认没有 retry 车抢跑，改脚本前先
   查任务终态**。

40. **r16 死因=prox_logp 契约失配（r15 OOM 层修复实证生效：ppo_n_minibatches=2
   过了原 OOM 点，审计链照常全过）**：ppo_update 内
   `prox_logp is None but prox_logp_method='recompute'`。契约在
   cli_args.py `should_compute_prox_logp`：非 decoupled 路径下是否跑
   compute_logp 前向 = `recompute_logprob`。我们 yaml 写 false（想复用
   推理端 logp），但 false 是"复用推理端 logp"路径，需要配
   `prox_logp_method: loglinear`（按 versions 近似）或
   `reuse_train_logp`（后者与 ppo_n_minibatches>1 互斥——我们刚为 OOM
   设 2）才合法；默认 method='recompute' 要求 prox_logp 必须来自前向。
   修复=三 yaml 改 `recompute_logprob: true`（官方
   countdown/agent_workflow/camel 均为此口径：trainer 在 ppo_update 前
   走一次独立前向，与更新解耦），同步更新 train.py 冻结契约
   （FROZEN_ACTOR_FIELDS + 底座 dict：recompute_logprob True、
   ppo_n_minibatches 2）——冻结校验测试当场抓到双处不同步。78/78 复绿。
   r16 已停车删档清 journal，r17 重发。教训：**布尔开关的"关"不等于
   "走默认"，false 会切换整条数据流（复用 vs 重算）；换开关方向前先查
   它的下游消费者契约；改冻结契约常量必须连同冻结门与测试一起改**。

41. **r17 死因=compute_logp 前向 OOM——但本体是里程碑：step 0 的
   ppo_update 首次真实成功**（stats `update_successful=1.0`、
   n_valid_tokens=1313、clip_ratio=0、lr=5e-6、v_proximal=0：recompute_logprob
   修复实证生效，prox_logp 前向与更新全链走通）。OOM 在下一步的
   compute_logp：FSDP 引擎 logp 前向的微批由 `actor.mb_spec` 控制
   （ppo_n_minibatches 只管 ppo_update 内的切分，r15 改对了但管不到这），
   默认 n_mbs=1 把整步 batch（29,184 token）打包成 1 个微批 → 全词表
   fp32 logits 单笔 50.77 GiB 爆卡（69.56 GiB 已是真分配，非碎片）。
   修复=三 yaml 补官方 countdown 口径 `mb_spec: {max_tokens_per_mb: 8192}`
   （29k token → ~4 个微批，单笔 logits 降到 ~5 GiB）。78/78 复绿。
   r17 停车删档清 journal，r18 重发。教训：**AReaL 有两个独立的微批
   旋钮——ppo_update 用 ppo_n_minibatches、其余前向（compute_logp/
   eval）用 mb_spec.max_tokens_per_mb，两个都要显式设，只改一个会
   在下一个前向点重新爆显存**。

42. **✅✅ 冒烟 r18 GREEN 收口（12-12 21:36，t-20261212170001-twig3，succeed
   rc=0）**——Phase 1 两卡框架验收达成。修复链 r12→r18 七层全实证：
   清单接线→RTensor 物化→重入门→ppo 微批→prox_logp 契约→mb_spec 前向
   微批。实测：8 步训练（step 0-7）每步 `update_successful=1.0`、M=2、
   零空队、审计链 stats 正常（T_all 1295~2439 波动）、tokens/s 1.6k~2.2k、
   零 OOM；`[marl-areal] train done` + STAGE 5 门全过（EXIT rc=0）。
   model_pins.json 产出（config sha 5beea1a4a34c…、chat template
   64f85b198065…），已回填 source.lock.json 两个 PIN 占位 + runtime_env
   四行（torch 2.10.0+cu128 / vllm 0.19.1 / cuda 580.105.08 M402×2）。
   冒烟结论归类：**smoke**（fixture WebShop、单节点 2 卡、8 步）——
   形式链路（数据流/审计/更新/微批/LoRA 同步）验收通过；奖励语义层
   留待 Phase 2 官方 WebShop 短闭环（用户 12-12 拍板：E0 短闭环并入
   阶段 2）。下一步=Phase 3 formal pilot（webshop_8gpu_pilot.yaml，
   E2/E4，优先级 5）——**发车前须用户批准**。

43. **🚀 Phase-3 formal pilot 发车（12-13 用户批准"批准了"，07:20 发车
   t-20261213072031-rugtn）**：`scripts/areal_webshop_pilot.sh`（冒烟
   r18 同链路放大）+ `webshop_8gpu_pilot.yaml`——8 卡整节点（fsdp:d2
   训练 + vllm:d6 rollout）、E2/E4 双臂顺序各 30 步、seed 17、P=4×G=4、
   优先级 5。发车前校验：pilot yaml 已过 `test_shipped_configs_validate`
   冻结门（78/78）；STAGE 5 门=双臂 train done + 步数≥30 + M=4 分母 +
   身份 pin 与冒烟 r18 逐位比对。数据语义=fixture 目录（官方 WebShop
   资产 staging 属 Phase 2，pilot 为框架级 formal 验证）。**发车插曲=
   军规新条：submit 输出被 grep 模式（不匹配 t-<digits>-<suffix> 双段
   id）吞掉后误判失败重发 → 双车（rugtn running + gq3br enqueued），
   发现后立即 kill→stopped→delete 重复车（未上卡未碰 journal）**。
   军规：**submit 后必须 list --name 验证唯一性再谈下一步；CLI 输出
   解析器先拿真实样例校准正则**。预估双臂 ~24h，守望 cron 盯守。

44. **p1 挂死根因=rollout 漏 consumer_batch_size（STAGE 4 E2 step 0 后
   静默挂死 2h15m，判活三件套判死：console 无新行+journal 零新增+
   vLLM 吞吐 0）**：s0 组完整跑完（r1 重采样 4 队全 completed、清单
   落盘），s1-s3 零启动（无 journal 无 vLLM 请求）。机制：
   `staleness_capacity = (max_head_offpolicyness + version + 1) ×
   consumer_batch_size − (accepted + running)`——我们 rollout 块漏了
   官方 countdown 模板的 `consumer_batch_size: ${train_dataset.batch_size}`
   （默认 1），配 `max_head_offpolicyness: 0` → 每权重版本只放行 1 个
   在途样本，s0 accepted 后 capacity=1−1=0，P>1 的其余任务永不提交，
   dispatcher wait_results 静默无限等。冒烟 P=1 恰好掩盖（每步只要
   1 个样本）。修复=三 yaml 补 consumer_batch_size（pilot=4、其余=1）。
   78/78 复绿。p1 停车删档清 journal，p2 重发。教训：**r7"漏字段比
   漏值更致命"同族第二例——官方模板的 consumer_batch_size 是 staleness
   闸门的乘数，漏了就把吞吐钳到 1；P>1 首次放大时必须逐字段比对
   resolved_areal.yaml 与官方模板**。

45. **p2 早退 rc=0 死因=epochs 与 updates 数量级失配（consumer_bs 修复
   实证生效后立刻暴露的第二层）**：p2 上卡后 consumer_batch_size 修复
   实证生效——step 0、step 1 连续推进（M=16、n_task_groups=4、
   T_all 14053/14597、16 队全有 token、19:14/19:16 两次 update），P>1
   调度闸门彻底打开。但 STAGE 5 门抓到 `FATAL: arm e2 only 2 steps
   logged` 后脚本 rc=0 早退。根因：`total_train_epochs: 1` 而 fixture
   数据只有 8 个任务、P=4 → **每 epoch 只有 tasks÷P=2 步**，远小于
   `marl.training.updates: 30` → 训练循环把 1 个 epoch 的 2 步跑完就
   正常退出（不是挂死也不是报错，是数量级设计缺口，冒烟 P=1×单任务
   时 epochs=1 恰好够 1 步所以从未暴露）。修复=pilot yaml
   `total_train_epochs: 15`（ceil(30/2)，含少量余量裕度），78/78 复绿，
   p2 停车删档清 journal，p3 重发（t-20261213194527-7abkx）。
   军规：**epochs 与 updates 是两个独立旋钮，必须联立校验
   total_train_epochs ≥ ceil(updates × P ÷ 任务数)——P 从 1 放大到
   >1 会把每 epoch 步数除以 P，所有"单任务够跑"的 epochs 假设全部
   作废；rc=0 早退也要被步数门抓住，不能默认 rc=0=跑够**。

**计划微调（12-12 用户拍板）**：先全力把 E2 臂在两卡冒烟跑通（当前
r13）；**E0 短闭环并入阶段 2**——官方 WebShop 短闭环时顺手用
`--experiment e0` 带一发单人退化路径验证，不再等到阶段 3 才首次跑 E0。

**Phase 1 进展（2026-12-09 深夜，CPU 侧完成、队列自举在轨）**：

- 锁定源码持久化：`third_party/AReaL`（SHA 逐位核对），补丁已应用
  （`rl_trainer.py` +20/−2，ast 通过），`source.lock.json` 补录 5 条新核验事实
  （cluster.fileroot、kl_ctl 解析形态、仓库外路径、backend 文法、scheduler/recover 枚举）。
- **hydra 仓库外 --config 路径实测通过**（CPU 探针 + 冻结校验双形态）。
- 三份 yaml 按官方 countdown 模板重写：cluster.fileroot、嵌套身份插值块
  （saver/recover/evaluator/stats_logger/rollout/actor）、本地底座
  `/mnt/songzijun/models/Qwen3-4B-Instruct-2507`（本地已 staged，3 shards 完整）、
  `attn_impl: eager`（smoke 期避开 flash-attn 编译雷区，vllm 侧不受影响）。
- 全量测试修复后仍 75/75 全绿。
- 队列侧分两步：先 **CPU 自举任务验证整条安装链**（`scripts/areal_env_bootstrap.sh`：
  官方 vllm 变体 `cp pyproject.vllm.toml pyproject.toml && uv sync --extra cuda`，
  venv 在节点 /tmp、uv 缓存落 `/mnt/songzijun/.cache/uv` 复用；安装 + 补丁完整性 +
  hydra 探针 + 75 条测试回归 + env report），任务 **t-20261209234632-ytooc**；
  通过后再发 **2 卡 webshop 冒烟**（1 次真实更新），复用缓存。
- AReaL vllm 变体钉：vllm==0.19.1 + torch 2.10（与节点已验证 torch 2.10.0 吻合）
  + transformers<=5.3.0（镜像默认 5.17.0 会被降到 5.3.0——锁框架口径，env report 记录）。

### 余下待办（两卡冒烟）

1. CPU 自举任务转绿 → 读 env report（torch/vllm/transformers/驱动行），
   回填 `source.lock.json` 的 runtime_env 与模型 revision/chat template hash。
2. 2 卡冒烟：`webshop_2gpu_smoke.yaml`，1 次真实更新，检查
   - 奖励/优势缩放日志（`[marl-areal] step N: {...}`）里 M、T_all 合理；
   - 冻结设置打印与本文档一致；
   - 磁盘 LoRA 权重同步成功（锁定版本官方支持的路径）。
3. 冒烟全绿 → 按 CLAUDE.md 规范在训练队列以优先级 5 发起 pilot
   （`webshop_8gpu_pilot.yaml`，E2 与 E4 两臂、seed 17 先行）。

46. **STAGE 5 门常量写错（p3 在轨时预判，23:30 巡检发现）**：pilot 脚本
   STAGE 5 门 `grep -q "M': 4"` 期待 M=4，但实测步行打印的是
   `'M': 16`（M=总队伍数=P×G=4×4；P=4 显示在 n_task_groups 字段）。
   全量日志 grep `M': 4` 计数=0 → 双臂跑满 30 步后该门必 FATAL
   （`FATAL: arm e2 M != 4`），rc=1 → enableRetry 自动重拉新 attempt
   从 STAGE 0 重跑全程。处置（军规⑫在跑脚本不可编辑）：不干预在跑
   进程；FATAL 后立即 kill 重拉车 → delete → 产物全部在 /mnt 保留
   （console/model_pins/run_dir），STAGE 5 门改为**离线等价判读**：
   双臂 train done 标记 + 步数≥30 + M=16 结构核验 + 身份 pin 与 r18
   比对（STAGE 3 已在车内核验过）。收线后修正脚本门常量为
   `M': 16`（含 n_task_groups=4 副检）。教训：**STAGE 5 门的 grep
   常量来自写门时的猜测值，发车前必须用真实步行样例校准（与
   submit 正则校准同族）**。

47. **p3 死因=trial 身份泄漏 + 旧 checkpoint 未清（比 item 46 预判的
   M 门更深一层，双重污染）**：①pilot yaml `trial_name: e2-seed17`
   硬编码，而 train.py build_areal_config 用 `setdefault`——yaml 值
   挡住按臂派生，`--experiment e4` 只改了 marl 臂设置（e4 的
   team_size/communication 打印正确），AReaL 身份仍是 e2-seed17。
   后果链：e4 臂 5.5 分钟 "train done" rc=0——console 铁证
   `Recover INFO: Recovering from .../e2-seed17 ... global_step=30`
   （recover 模式读到 e2 刚存完的 checkpoint，30≥30 直接完成退出，
   0 新步）；且 e4 进程把 e2 的 run_dir 内 resolved_config.json /
   task_schedule.jsonl 覆写污染。②p2 被 kill 前存的 checkpoint
   （runs/checkpoints/root/s3_webshop_pilot/e2-seed17，step 2）没清，
   p3 的 e2 同 trial 名 recover 接跑 → e2 只跑 step 2~29 共 28 步
   （STAGE 5 "28 steps" 不是 juicefs 滞后，是真只有 28 步）。p3
   整车降级 diagnostic（run_dir 与 ckpt 已归档
   runs/areal_pilot/p3_contaminated_*_archive 供审计）。修复三件：
   a) train.py trial_name 改强制派生 `f"{experiment}-seed{seed}"`
   （yaml 硬编码值死掉，78/78 复绿）；b) pilot 脚本 STAGE 0 增预清
   （rm -rf run_dir + runs/checkpoints/root/s3_webshop_pilot，recover
   保留给平台级 retry）；c) STAGE 5 门修正——M 门常量 4→16（item 46）
   + 新增身份门（每臂 console 须含 `trial-name <arm>-seed17` worker
   启动行）+ fresh 门（console 出现 Recover INFO 即 FATAL）+
   train done 门并入循环。教训：**setdefault 是身份泄漏的温床——
   身份字段（trial_name/experiment_name）必须强制派生不许配置覆盖；
   kill 收线要连 checkpoints 子树一起清，recover 模式会把任何同名
   旧状态接起来；多臂共用一个 yaml 时身份字段必须是臂的函数**。

48. **p4 在轨巡检（04:23）发现 fresh 门误报预约炸弹（同族第三例）**：
   p4 训练本体完全健康——step 0/1/2 齐起步（fresh 实证）、trial-name
   仅 e2-seed17、身份 pin 对 r18 逐位一致、step 27/30 推进、M=16/
   T_all ~14k/n_zero_token_teams=0。但 console 每步含 saver 的存盘
   日志 "Recover INFO: Saved recover checkpoint to ..."（每 2 步
   一条，AReaL recover 模块自身的正常输出），我在 item 47 设的
   fresh 门 `grep -q "Recover INFO"` 会把它当真 recover → 双臂
   跑满后 STAGE 5 必 FATAL rc=1 → enableRetry 重拉车。**该 FATAL
   是已知误报**，按预案：让训练跑完，FATAL 后立即 kill 重拉车→
   delete→STAGE 5 门改离线等价判读（门串须排除存盘行，收线后修正
   为 `Recover INFO: Recovering from`/`Loading recover info` 精确串）。
   教训重申（第三次）：**门 grep 串必须先用真实正向/负向日志样例
   校准——"Saved recover checkpoint"（存盘）与 "Recovering from"
   （接档）是同一模块的相反语义，粗串一杀全杀**。

   **p4 收口（12-14 05:53，formal）**：双臂 e2/e4 各 30 步全满
   （step 0→29、train done、update_successful=1.0、M=16、
   n_task_groups=4、n_zero_token_teams=0、T_all 14-20k、无真
   recover、trial-name 零交叉污染、model_pins.json 与 r18 逐位
   一致）。STAGE 5 自报 FATAL 为双重已知误报：①N_UPDATES 空
   （基座 pod 系统 python3 无 PyYAML——军规㊶坑第二次在本线踩，
   `[ 30 -ge "" ]` 报错走 FATAL 分支，p2/p3 的 "only N steps"
   FATAL 实际也是空值触发）②fresh 门粗串杀掉 saver 存盘行
   （item 48 前半）。两门已修正（updates 改 grep 直读 yaml；
   fresh 门精确串 `Recovering from|Loading recover info`，对
   p4 真实产物回放验证全过）。p4 归类 **formal**：STAGE 5 门
   以离线等价判读全过（数据源=runs/areal_pilot/p4/train_console_*
   .log + model_pins.json）。附注：重拉车在 kill 前已执行 STAGE 0
   预清，p4 的 run_dir（resolved_config/task_schedule/manifests）
   被清；审计链以 per-arm console + model_pins.json + 平台日志
   为准（均完好）。**Phase 3 pilot 由此正式达成：8 卡 E2/E4 双臂
   各 30 步真更新，形式链路（调度/微批/LoRA 同步/身份/审计）
   在 P=4×G=4 放大配置下验收通过；奖励语义验证归 Phase 2
   （官方 WebShop 资产 staging，task_reward fixture 全 0 属预期）。**
