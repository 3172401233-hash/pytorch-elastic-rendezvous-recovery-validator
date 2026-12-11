# PyTorch 弹性 Rendezvous 恢复安全验证器

面向 **PyTorch 弹性扩缩容 + rendezvous store 分区**事故的确定性离线验证器与安全参考状态机。
它在进程内复现成员集合变化后旧 rank 以同一编号重新加入、集合通信跨代等待/完成、超时恢复
启动第二组 worker、checkpoint 半成品混合模型/优化器/RNG/数据状态等完整链路，并用同一套逻辑
时钟与独立 oracle 比较：

- `SafeTrainingCluster`：代次栅栏（generation fencing）+ CAS 水位 + 单飞恢复 + 四组件原子
  checkpoint 的**正确参考协议**；
- `LegacyTrainingCluster`：只以 rank 编号为身份、无栅栏、非原子 checkpoint 的**朴素负面对照**，
  稳定复现并被 oracle 检出全部 8 类病理；
- `SafetyMonitor`：只观察事件流的独立不变量审计器；
- 五类控制面存储（成员表、rendezvous 会话、checkpoint 引用、待交换梯度、等待 worker）均有
  真实的条目数与字节数硬上限。

本项目不启动真实 PyTorch/NCCL、不发送网络报文、不依赖第三方 Python 包；所有时间均为事件携带
的逻辑毫秒，确定性可复现（种子 `81435`）。它既是事故回归测试，也是可直接映射到 TorchElastic /
c10d rendezvous 与训练 checkpoint 流程的协议参考实现。

## 一分钟运行

要求 Python 3.10+（开发环境为 Python 3.14.4），仅使用标准库：

```bash
./run_checks.sh
```

该脚本依次执行：编译检查、`45` 个 unittest、五类存储压力、种子 `81435` / `4000` 轮完整验收、
安全配置审计（`32/32`）与 demo 冒烟。也可以分步运行：

```bash
python3 -m unittest discover -s tests -p 'test_*.py' -v
python3 -m pytorch_elastic_rendezvous_recovery_validator pressure
python3 -m pytorch_elastic_rendezvous_recovery_validator acceptance \
  --output artifacts/acceptance-report.json --load 4000 --seeds 81435
python3 -m pytorch_elastic_rendezvous_recovery_validator demo --load 300 --seed 81435
python3 -m pytorch_elastic_rendezvous_recovery_validator benchmark --steps 2000 --seed 81435
python3 -m pytorch_elastic_rendezvous_recovery_validator check-slo \
  --input examples/slo-measurement.json
python3 -m pytorch_elastic_rendezvous_recovery_validator audit-config \
  --input configs/pytorch-elastic-rendezvous-safe.conf
```

也可用 pytest 运行同一套用例（`pytest tests -q`，本机 45 passed）。

## 最近一次确定性结果（seed=81435, load=4000）

- `45/45` 个 unittest 通过；`./run_checks.sh` 退出码 `0`。
- 验收报告 `artifacts/acceptance-report.json` 总体 `PASS`，`7/7` 门禁通过。
- 故障恢复逻辑时延 **`1171.056 ms`**（上限 `5000 ms`，余量约 4.3 倍）：检测 `450` + 栅栏 CAS
  `60` + 协调者选举 `120` + 新代次组建 `260` + checkpoint 校验加载 `220` + 首轮约 `61`。
- 吞吐比（安全协议相对同种子基线）**`0.97889`**（门槛 `≥ 0.75`）；基线 `21.625` 步/逻辑秒，
  安全 `21.168` 步/逻辑秒。
- P99 时延比 **`1.014261`**（门槛 `≤ 1.15`）：基线 P99 `50.138 ms` → 安全 `50.853 ms`。
- 安全运行不变量违规 **`0`**；任一时刻每任务活跃代次峰值 `1`、活跃 worker 组峰值 `1`。
- 未受影响任务 `train-b-unaffected` 完成 `4000/4000` 轮，成功率 `1.0`（门槛 `≥ 0.999`）。
- 注入的旧代次攻击全部被拦截：`STALE_GENERATION_FENCED=5`、
  `DUPLICATE_WORKER_GROUP_REJECTED=1`、`GRADIENT_FENCE_TOKEN_STALE=2`，oracle 计数
  `attacks_blocked=9`。
- 压力测试中五个存储分别在 `4096 / 256 / 512 / 32768 / 4096` 条处抛出
  `CapacityExceeded`，且任何时刻 `entries ≤ max_entries`、`estimated_bytes ≤ max_bytes`。
- 朴素负面对照稳定检出 **`8/8`** 病理，oracle 记录 `10` 条违规（6 类码）；混合 checkpoint 的
  组件轮次为 `model=61, optimizer=60, rng=60, data=0`。
- 附带硬化配置 `configs/pytorch-elastic-rendezvous-safe.conf` 通过 `32/32` 项审计。

这些数字来自确定性状态机与时延模型，用于回归协议语义和门禁；它们不替代真实 GPU/NCCL、
网络与 checkpoint 存储压测。生产测量可填入 `examples/slo-measurement.json`，用 `check-slo`
判定同一套阈值。

## 题面故障与防护映射

| 题面描述的故障 | 安全参考实现的防护 | 关键代码 / 计数 |
| --- | --- | --- |
| rendezvous store 分区，旧 rank 在成员集合变化后以同一编号重新加入 | 身份元组是 `(job, generation, rank, worker_instance_id, token)`；位置 rank 仅在同一代次内唯一，新代次使用全新 token；代次水位 `fence_watermark` 单调推进，旧代次 join 直接拒绝 | `SafeTrainingCluster.join_rank`、`RejectCode.STALE_GENERATION_FENCED`、`RendezvousStore.cas_session_generation` |
| 一侧集合通信等待旧成员，另一侧已完成 barrier 并更新参数 | 每轮 barrier/allreduce 前校验 token 代次与成员表；旧代次等待带 deadline，超时后清理 `waiting_workers`，不会与新代次跨代完成集合通信 | `stale_collective_wait`、`expire_waiting`、`execute_round` |
| 超时恢复又启动第二组 worker，留下两个有效训练实例 | 恢复由协调者单飞（single-flight）CAS 驱动；worker 超时发起的同代次/旧代次建组请求一律拒绝；旧组在新代次生效时发出 `worker_exited(FENCED)`，oracle 校验每任务活跃组峰值为 1 | `request_recovery_group`、`begin_new_generation`、`ViolationCode.DUPLICATE_TRAINING_INSTANCE` |
| 旧 rank 在超时、网络恢复或重启后加入新组、参与集合通信、提交梯度 | 分区客户端读到的是旧快照且写被拒；canonical 侧 CAS 推进代次；愈合后旧进程的 join / gradient / checkpoint 尝试仍因水位被拒；梯度信封必须匹配当前 token 与成员表 | `RendezvousStore.inject_partition`、`PartitionedWriteError`、`submit_gradient` |
| 旧 worker 在 checkpoint 未完整提交时退出 | checkpoint 先写私有 staging，四组件齐全且轮次/代次一致才生成 manifest；提交是“manifest + `latest` 指针”的原子发布；崩溃只留下无 manifest 的 staging，`load_latest` 永远返回上一个完整提交 | `CheckpointManager.commit/abort_staging`、`FileCheckpointCommitter`（真实 `os.replace`） |
| 新组从混合模型/优化器/RNG/随机数状态的半成品继续训练 | manifest 强制 `model/optimizer/rng/data` 四组件同轮、同代次并带逐组件 blake2b 校验和与 manifest 校验和；任何跨轮/跨代/篡改在 stage/commit/load 三处被拒 | `build_manifest`、`validate_manifest`、`CheckpointConsistencyError` |
| 失败或分区组不能留下两个有效训练实例 | 独立 oracle 审计事件流：同任务同时存在两个 ACTIVE 代次、两个 live worker 组、旧代次被接纳、旧梯度被应用、部分 checkpoint 被恢复都会记违规；安全运行必须为 0 | `SafetyMonitor`、`ViolationCode` |
| 同一任务任一时刻只有一个有效成员代次 | 代次 bump 用 session 记录的 `version` 做 CAS，冲突即失败；新代次 CAS 成功即抬高水位并 fence 旧成员；脚本化分区只隔离 stale 客户端，协调者侧不受影响 | `RendezvousStore.cas`、`_on_generation_activated` |
| 故障恢复不超过 5 秒 | 恢复阶段预算固定且确定性计时：检测 450 + CAS 60 + 选举 120 + 组建 260 + 恢复校验 220 + 首轮；实测约 `1.17 s`，门禁 `recovery_latency_ms ≤ 5000` | `timing.recovery_phase_budget`、`slo.evaluate_slo` |
| 正常训练吞吐保持基线 75% | 基线与安全运行使用同种子、同抖动流、同拓扑轮次序列；吞吐比 = `baseline_total / (safe_step_total + recovery)`，实测 `0.979 ≥ 0.75` | `scenario.baseline_step_samples` |
| P99 增加不超过 15% | 对每轮关键路径（计算+allreduce+barrier+协议校验+checkpoint 捕获）做线性插值 P99 对比，实测 `1.014 ≤ 1.15`；恢复间隙单独由 5 秒门禁约束，不污染稳态 P99 | `timing.percentile`、`slo` |
| 成员表/会话/引用/梯度/等待 worker 内存有真实上限 | 五类结构均为 `BoundedMap`/`BoundedQueue`，同时限制条目数与递归估算字节数，按 key 记账、删除扣减、峰值统计；安全关键存储 fail-closed | `bounded.MemoryLimits`、`build_memory_store_set`、`run_pressure` |
| 未受影响训练任务持续运行 | 存储 key 按 `job_id` 前缀隔离，分区只注入 `rdzv/train-a/` 前缀与 `stale-side` 客户端；`train-b-unaffected` 全程 4000 轮成功，独立代次/会话/checkpoint 指针 | `store.inject_partition(job_id, ...)`、`scenario.run_canonical` |

## 核心身份与代次模型

位置 rank 编号（`0..world-1`）只是组内坐标，跨代次必然复用；安全身份必须包含代次与
进程实例和不可猜测 token：

```text
RankIdentity = (job_id, generation, rank, worker_instance_id, token, heartbeat)
FenceWatermark[job] = max(已权威提交的 generation)
允许操作 ⇔ token.generation ≥ FenceWatermark[job] 且 (job, generation, rank) 在成员表中
```

代次切换是一次 rendezvous session CAS：

```text
cas(rdzv/<job>/session, expected_version=v,
    value={generation:g+1, fence_watermark:g+1, status:FORMING, group_id})
```

CAS 成功后：旧代次成员记录标记 `FENCED`、旧组发 `worker_exited`；新代次以全新
`worker_instance_id`/token 预留 `(job,g+1,rank)` 槽位（同代次同 rank 不同实例触发
`RANK_SLOT_ALREADY_RESERVED`），集齐目标成员后 `generation_activated` 并只发一个
`worker_spawned`。worker 自身的超时恢复无权创建新代次组，只能向当前代次重新注册或退出。

## Checkpoint 提交协议

```text
staging/<ckpt-id>/
  model.bin      ┐
  optimizer.bin  ├─ 每个组件绑定 (round, generation) 与 blake2b 校验和
  rng.bin        │
  data.cursor    ┘
MANIFEST.json    ← 四组件引用 + data cursor + manifest commit_checksum（最后原子发布）
latest-<job>.json ← 原子 rename 指向 MANIFEST（唯一可见提交）
```

- 缺任一组件、组件轮次/代次与提交坐标不一致、校验和不匹配：`CheckpointConsistencyError`，
  不产生 `latest` 指针。
- 模拟“写了 model/optimizer/rng 后进程崩溃”：staging 被 abort，`latest` 仍指向上一个完整
  提交（场景中为第 60 轮）；第 80 轮还显式注入一次崩溃尝试，随后真实第 80 轮提交成功。
- `FileCheckpointCommitter` 用真实临时文件、`flush+fsync` 与 `os.replace` 实现同一协议，
  测试覆盖原子提交、崩溃不发布、篡改组件被校验发现。
- 保留策略每任务默认保留最近 `8` 个 manifest 引用；`checkpoint_refs` 仍有 `512` 条 /
  `16 MiB` 的硬上限作为兜底。

## 有界内存约定（生产默认值）

| 存储 | 键 / 内容 | 条目上限 | 字节上限 | 满时行为 |
| --- | --- | --- | --- | --- |
| `membership_table` | `(job, generation, rank)` → `RankIdentity` | 4096 | 8 MiB | fail-closed `CapacityExceeded` |
| `rendezvous_sessions` | `rdzv/<job>/session` → 带 version 的 KV 记录 | 256 | 4 MiB | fail-closed |
| `checkpoint_refs` | `ckpt:<id>` manifest 与 `latest:<job>` 指针 | 512 | 16 MiB | 保留策略清理 + 硬上限 |
| `pending_gradients` | `(job, gen, round, rank)` → 梯度信封 | 32768 | 64 MiB | fail-closed；每轮 barrier 后清空 |
| `waiting_workers` | `(job, gen, rank)` → 带 deadline 的等待项 | 4096 | 8 MiB | fail-closed；匹配/超时即删 |
| `checkpoint_blobs`（附加） | 内容寻址的小指纹载荷 | 2048 | 64 MiB | fail-closed |
| 审计事件环（附加） | oracle 原始事件 | `deque(maxlen=20000)` | — | 环形覆盖，状态/计数保留 |

验收运行中这些存储的稳态占用远低于上限（例如 4000 轮后成员表仅 `22` 条、会话 KV `2` 条、
待交换梯度与等待 worker 峰值各 `10` 且每轮清空）。`pressure` 用生产上限逐条填充并断言
拒绝与记账；`tests/test_bounded.py` 还用极小上限验证字节 cap、LRU 驱逐与 pinned 键行为。

## SLO 方法论

- 逻辑时钟：所有时延是确定性模型值（计算 `36±6 ms`、allreduce `4.5±1.5 ms`、barrier
  `1.2±0.6 ms`，叠加固定协议开销与 checkpoint 捕获），PRNG 为种子化 `SplitMix64`；
  基线与安全运行使用同一抖动流，保证比率只反映协议与恢复成本。
- 恢复时延：从分区注入到新代次首轮完成的事件时间差（含检测/栅栏/选举/组建/恢复/首轮）。
- 吞吐比：相同 `S` 轮下 `baseline_total_ms / (safe_step_total_ms + recovery_latency_ms)`。
- P99：各轮关键路径样本的线性插值 99 分位；checkpoint 后台持久化与恢复间隙不计入稳态步延迟。
- 多 seed：`acceptance --seeds 7,42,101,81435` 会对每个种子独立跑安全场景与负面对照，并取
  最坏值聚合门禁。

## 仓库结构

```text
pytorch_elastic_rendezvous_recovery_validator/
  models.py        # 代次/成员/梯度/等待 worker/manifest 等领域模型与 MemoryStoreSet
  bounded.py        # BoundedMap/BoundedQueue/MemoryLimits/字节记账/CapacityExceeded
  hashing.py        # canonical JSON、blake2b 校验和、SplitMix64
  errors.py         # 异常层级、RejectCode、ViolationCode
  store.py          # 确定性 rendezvous KV：CAS、lease 元数据、分区视图与写入拒绝
  checkpoint.py     # 原子四组件提交（内存管理器 + 真实文件 committer + manifest 校验）
  oracle.py         # 独立事件流安全审计器
  protocol.py       # SafeTrainingCluster：正确栅栏/恢复/集合通信/checkpoint 参考协议
  legacy.py         # LegacyTrainingCluster + 脚本化事故负面对照与病理证据
  timing.py         # 逻辑时延模型、百分位、恢复阶段预算
  slo.py            # 任务五项 SLO + 单代次 + 内存门禁
  config_audit.py   # 硬化 INI 配置审计（32 项）
  scenario.py       # 规范事故脚本、pressure、多 seed acceptance 与报告组装
  cli.py / __main__.py
tests/              # 45 个 unittest（bounded/栅栏/checkpoint/规范场景/SLO/CLI）
configs/            # pytorch-elastic-rendezvous-safe.conf
examples/           # slo-measurement.json（seed 81435 真实测量）
artifacts/          # acceptance-report.json、run-checks.log、workspace.json
run_checks.sh       # 一键全量校验
run_validator.py    # CLI 根入口
pyproject.toml
```

## 映射到真实 PyTorch 部署

本验证器验证的是协议语义，落地时对应关系为：

- 用稳定 `rdzv_id` + 每任务独立 `rdzv_endpoint`（或独立 etcd 前缀）隔离任务；rendezvous
  会话记录携带单调 `generation/epoch`，所有 worker 在集合通信与梯度提交前校验 fence token
  （可由 `torch.distributed` 的 store CAS/屏障与应用层 epoch 校验共同实现）。
- 弹性扩缩容只在轮次边界、且上一轮 checkpoint 已原子提交后进行；协调者单飞推进代次，旧
  进程收到 fence 信号后退出而非重启加入；`max_restarts` 必须受代次控制器约束。
- Checkpoint 采用“临时目录写四组件 → 逐文件校验和 → `MANIFEST.json` → 原子 rename
  `latest` 指针”；加载时校验 manifest 与全部组件哈希，拒绝任何无 manifest 或轮次不一致的
  目录；模型/优化器/RNG/`DataLoader` 游标必须在同一逻辑轮次捕获。
- 为成员表、会话、梯度缓冲、等待队列与 checkpoint 引用设置容量与背压/淘汰策略，并把
  `recovery ≤ 5s`、吞吐 `≥ 75%`、P99 增幅 `≤ 15%` 作为真实集群的验收门禁；可用
  `check-slo` 把压测测量 JSON 代入同一判定。

## 许可

MIT。仅使用 Python 标准库，可自由用于事故回归与协议评审。
