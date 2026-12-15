# GPU 节点 /mnt/songzijun（juicefs）挂载间歇性缺失 — 三连败诊断与升级 — 2026-12-11

## 问题（交由用户处理的部分）

训练队列（<QUEUE_ID>，<GPU_NODE> 8 卡节点）上新提交的任务，pod 启动后 /mnt/songzijun
workspace 挂载**有时根本没有**。不是就绪慢等待能解决的问题，是集群侧
juicefs 挂载服务抖动。同一问题已连续三次导致冒烟任务失败，按规范整理
此文档上报。

## 证据链（全部来自 cml events/logs 实证）

| 任务 | 上卡时刻 | 节点 | 卡数 | 结果 |
|---|---|---|---|---|
| tigyu（本线 smoke r1） | 12-10 13:23 | <NODE> | 2 碎片 | 启动 30s 时无 /mnt，立即死（无等待环） |
| aa9dg（本线 smoke r2） | 12-10 16:46 | **<NODE>** | 2 碎片 | 等满 600s 零 juicefs 挂载，死 |
| **apixs（jslim 线 smoke）** | **12-11 03:09** | **<NODE>（同上！）** | **2 碎片** | **~40s 挂载就绪，全绿成功** |
| otyti（本线 smoke r3） | 12-11 04:36 | <NODE> | 8 整节点 | 等满 600s 零 juicefs 挂载，死 |
| pswih（jslim 线 formal） | 12-11 04:47 | — | 2 | 此刻正常读 /mnt（assets OK） |

关键排除：
- **不是碎片分配问题**：apixs 2 卡碎片成功；otyti 8 卡整节点失败。
- **不是节点个体坏**：aa9dg 在 <NODE> 失败（16:46），11 小时后 apixs
  在**同一节点**成功。
- **不是时间性全局坏**：04:36 otyti 失败，04:47 pswih 成功，相差 11 分钟。
- 结论：**挂载注入是逐 pod 掷骰子**，12-10 下午起抖动开始（12-10 上午
  qhm7o 等历史任务都正常）。失败的 pod 里 `mount | grep juicef` 为空、
  /mnt 只剩 overlay——CSI 卷根本没挂上，不是慢。

## 已采取的防御（r4，本方自主修复，不阻塞用户决策）

1. 等待环 600s → 3600s（180 次 × 20s，每 10 次打一行心跳日志）——容忍
   慢挂载情形。
2. 等待超时仍无挂载 → exit 97 → **retryConfig enableRetry=true
   （JobFailed 策略）**，平台自动用新 pod 重试（新 pod 重新掷骰子挂载），
   最多 5 次。r1/r2/r3 均为 enableRetry=false，所以一击即死。
3. 任务 YAML：`marl-swarm/job_yaml/s3_areal_webshop_smoke_2gpu_20261210.yaml`
   （r4）。

**r4 实测补充（12-11 05:00-11:00，6 把骰子）**：attempt-0 <NODE>、
attempt-1 <NODE>、attempt-2/3/4/5 **连续四次 <NODE>**——全部零挂载。
两个新事实：
- **平台 JobFailed 重试不换节点**（4 连 <NODE>），重试不能重采样节点，
  只有**新提交**才会重新调度（r4 提交落 <NODE>、r3 提交落 <NODE>）。
- 挂载服务没全坏：shc07（16 卡，ALFWorld 线）attempt-5 于 07:22 在
  <NODE> 挂载正常并通过 STAGE 0-4（其 failed 是自家训练健康门，与本
  问题无关）；apixs 03:09 <NODE>、pswih 04:47 也正常。近期新 pod 约
  一半健康一半无挂载。
- 对策（r5）：r4 末把死后**新提交重发**（fresh PodGroup 重新采样节点）
  + maxRetryTimes 提到 10，双保险。

若 r4+r5 的 ~11 把骰子全部撞上挂载缺失（届时 console 留有多组
FATAL 诊断块），说明抖动面过大，必须集群管理员介入。

## 需要用户/管理员侧做的（二选一或并行）

1. 向集群管理员（队列管理员或平台支持）报告 12-10 下午起 <GPU_NODE> 队列
   juicefs workspace 挂载间歇性缺失，附本文档证据表。
2. 若知道本空间 juicefs 卷名/集群名，可告知，我可在任务 YAML 里显式写
   `juiceFsMountConfigs` 强制挂载（模板支持：volume/subPath/juiceFsCluster/
   mountPath），绕过默认注入的不稳定路径。
