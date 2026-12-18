# Basalt 实测

## A. 本机（WSL2 / 26 GB RAM / 5080 Laptop）：Qwen4-35B-A3B

> **本文回答**：Basalt 在本机跑多快、哪套配置、哪些形态起不来、为什么、什么被推翻了。
> **本文不回答**：资源方程与系数（`../MODEL.md` §1）、质量（`../QUALITY.md` §3）、选型（`../SELECT.md`）。
> **读法**：§1 结论与配置 → §2 放置 → §3 吞吐 → §4 agent → §5 容量 → §7 墓碑 → §8 限制。
> 表里每个 `label` 都对应 `results/<label>.json`；§1 的规范数字全部来自同一晚、同一套 flags 的一次批量。

引擎：Basalt `0.7.1`（`~/basalt`，git `03718b9`），`-DBASALT_MODELS=qwen4exp` 构建。
**本节全部数字都是 03718b9 的实测**；`c8a5f32`（12-06）的旧数字已作废，见 §7 墓碑。
工件：`Qwen4-35B-A3B-NVFP4.basalt`，34,384,266,513 B（32.0 GiB），sha256 `82d6bdee…dba86`。
机器：RTX 5080 Laptop 16 GB（175 W）、WSL2、Linux 可见 26 GB RAM、8 GB swap、24 线程。

---

## 1. 结论：一套配置，全场景

```bash
cd ~/qwen4/basalt && ./start.sh
# = --kv int8 --max-context 65536 --max-running 8 --prefill 8192
#     --checkpoint-pool-mib 1024 --ram-reserve-mib 4096 --vram-reserve-mib 400
```

换负载只动 `LANES` / `CTX` 两个数，**参数集不变**：

| 负载 | 命令 | 依据 |
|---|---|---|
| 1–8 路、最长 64K（默认） | `./start.sh` | §3 |
| 8 路 32K | `LANES=8 CTX=32768 ./start.sh` | §3 |
| 单路长会话（到 128K） | `LANES=1 CTX=131072 ./start.sh` | §3 |
| 16 路短 | 不用改（8 槽排队即可，聚合更高） | §3 |
| 16 路 32K | 不如 8 路 64K 同 token 量（50.61 s 对 41.16 s） | `n16_32k` |

只有四个量是人定的，其余（专家放置、KV 弹性、草稿窗口、batch 窗口）全是引擎自适应：

| 旋钮 | 值 | 为什么只能是人定 |
|---|---|---|
| `--prefill` | 8192 | `auto` 按 `--max-context` 要一份放不下的暂存；16384 没有更快（§5） |
| `--checkpoint-pool-mib` | 1024 | 引擎默认 4096 在 8×64K 上直接起不来；留给 RAM 上限又会让池静默消失（§5） |
| `--vram-reserve-mib` | 400 | 引擎默认 700 会饿死专家缓存：32K 单流 decode 196→242、copy1 366→497。200–500 等价（§5.6） |
| `--ram-reserve-mib` | 4096 | 03718b9 的自动专家缓存按总 RAM 预算算，在 26 GB 的机器上会把显存填满，KV 池直接 map 失败（§5.0）。默认 2048 起不来 |

**客户端侧唯一硬要求**：多轮用 messages + assistant 角色回传 + session id（§4）。

## 2. 引擎放置了什么（一次典型启动）

权重放在这两处是恒定的（数值与方程见 `../MODEL.md` §1.1），随负载变的只有 KV 与专家缓存：

| 配置 | KV 池 | expert cache（引擎日志） | VRAM |
|---|---:|---|---:|
| 1 slot × 32K | 0.2 GiB | 6652 slots = 10.96 GiB | 14.6 GiB |
| 8 slot × 64K（默认） | 6.7 GiB | 每槽先背 4096 格，其余借专家槽（弹性） | 15.2 GiB |
| 8 slot × 32K | 3.8 GiB | 5228 slots = 8.62 GiB | — |

~11 GiB 的 n-gram 表从不加载（`--ple-io direct` 按行读文件）。

## 3. 吞吐（规范数字：同一晚、同一套 flags、逐场景独立冷启动）

**四个量，不能混**：`墙钟` = 整批请求从发到全部结束（含 prefill 与排队）；`聚合` = Σ生成token/墙钟；
`每流 decode` = 单条流自己的生成速度（服务端 `predicted_per_second`，不含排队）；
`prefill` = 提示token/TTFT（读提示的速度，多流时给区间，宽区间代表排队）。

| 场景 | 并发 | 提示 tok | 生成 tok | 墙钟 s | TTFT s | prefill tok/s | 每流 decode tok/s | 聚合 tok/s |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| 代码改写 copy1 | 1 | 746 | 300 | 0.88 | 0.25 | 2960 | **499.6** | 342.3 |
| 短提示 | 1 | 535 | 256 | 1.16 | 0.31 | 1743 | **308.9** | 220.4 |
| 8 路短 | 8 | 4278 | 2048 | 6.02 | 0.19–0.29 | 1854–2825 | 45.5–61.9 | 340.4 |
| 16 路短 | 16 | 6968 | 4096 | 10.88 | 0.02–0.22 | 2454–3123 | 46.4–63.0 | 376.4 |
| 32K | 1 | 32029 | 128 | 3.24 | 2.63 | 12155 | **240.8** | 39.6 |
| 8 路 32K | 8 | 256261 | 1024 | 22.28 | 2.34–2.88 | 11111–13676 | 6.5–56.7 | 46.0 |
| 8 路 64K（互不相同） | 8 | 512276 | 512 | 41.16 | 4.61–5.18 | 12365–13901 | 1.8–42.5 | 12.4 |
| 64K | 1 | 60023 | 64 | 5.50 | 5.09 | 11797 | **167.5** | 11.6 |
| 128K | 1 | 128035 | 64 | 11.28 | 10.54 | 12148 | **133.8** | 5.7 |
| 4 会话第 1 轮 | 4 | 128096 | 512 | 12.15 | 2.43–2.74 | 11670–13189 | 13.8–85.2 | 42.1 |
| 4 会话第 2 轮 | 4 | 160 | 434 | 1.89 | 0.10–0.18 | 0 | 50.7–106.3 | 229.5 |
| 会话恢复 resume | 2 | 32034 | 128 | 9.46 | 0.03–2.63 | 12164 | 185.7–191.4 | 13.5 |

label：`f2_solo`（copy1 / 短提示 / 32K）、`f2_short`（8/16 路短）、`f2_64k`（8×32K / 8×64K）、
`l128_1`（64K / 128K，两次取样：128K decode 98–134、64K 165–183）、`f2_conv`（两轮会话 / resume）。读法：

- **prefill 跨槽并行**：8 条 64K 全冷 46.44 s，TTFT 只有 4.9–5.5 s——8 条提示同时在读，
  不是排队。prefill 11.2–13.3K tok/s 与单流 11.7K 同量级。
- **8 路 64K 时每流 1.6–21.9 tok/s**：46 s 里 44 s 在读提示，每流只生成 64 token。
  这是**上限压力测试**，不是典型负载（真实流量错峰到达）。
- **饱和点**：8 路短 322.9、16 路 337.0（+4 %，噪声内）；16×32K（54.04 s）比 8×64K
  （46.44 s）同 token 量更慢。加槽只增加排队。
- **短提示的 prefill 只有 2.2–2.4K tok/s**：提示只有 535 token，一个 chunk 都没填满，
  几何不占优；这不是引擎问题，是 token 数太少。

### 3.1 投机：DFlash2 是正确默认

同一 flags，只改 `--drafter`（`mtp_drafter` vs 规范配置）：

| 场景 | DFlash2（默认） | MTP | 倍率 | label |
|---|---:|---:|---:|---|
| copy1（按指令改写整段文件） | **324.0** | 175.0 | 1.85× | `finsht` / `mtp_drafter` |
| 短提示 | **227.4** | 145.2 | 1.57× | `finsht` / `mtp_drafter` |
| 32K | **240.1** | 155.6 | 1.54× | `finsht` / `mtp_drafter` |

用引擎自己的 fixture 逐项核对（`basalt-bench -t conv,struct,prose`，同配置只换 `--drafter`）：

| drafter | conv | struct | prose |
|---|---:|---:|---:|
| **DFlash2（默认）** | **237**（接受 65.1 %） | **563**（94.3 %，6.79 token/窗口） | 197（58.5 %） |
| MTP | 224（74.6 %） | 320（76.1 %，2.98 token/窗口） | **211**（60.8 %） |

**文档的结论逐字成立**：DFlash2 在结构化输出上快 1.76×，在散文上慢 6.6 %。
（早前用 `c1_short` 的 535 token 编程提示当"散文"，得出"连散文也更快"，那是错的：那不是散文。）
关掉投机是 135.5（`bs_1slot_spec0`），DFlash2 相对不投机是 2.05×。

**文档"greedy 输出与开关投机 bitwise 相同"也已直接验证**：同一提示、同一 seed 固定 greedy，
`--spec 0` 与默认两次输出的字符串完全一致（copy1 1121 字符、短提示 1106 字符，逐字节相同）。

**草稿窗口宽度（`--spec`）在工作负载之间摆动，默认 8 是平衡点**：

| `--spec` | copy1 | 短提示 | 32K | label |
|---|---:|---:|---:|---|
| 4 | 253.5 | 174.7 | 201.4 | `spec4` |
| **8（默认）** | 324.0 | 227.4 | **240.1** | `finsht` |
| 12 | 230.4 | 182.4 | 117.6 | `spec12` |
| 16 | **359.1** | **270.3** | 171.3 | `spec16` |

16 在短提示/copy 上高 11–19 %，但在 32K 上低 29 %（每窗口的 attention 随上下文变贵）；
12 反而三项都更差（窗口与 7 token 的块不对齐）。按本课题"平均 32K、长前缀"的负载，
**默认 8 就是最平衡的选择**，不引入旋钮；若某个部署只跑短提示，16 是免费的 +15–19 %。

### 3.2 槽数：8 槽不比 1 槽慢，所以没有"单流专用配置"这回事

同一 flags，只改 `--max-running`（引擎按 N 槽预分配 batch 窗口，担心 N 大反而拖慢单流）：

| 场景 | `--max-running 8`（出货） | `--max-running 1` | label |
|---|---:|---:|---|
| copy1 | **324.0** | 300.4 | `finsht` / `lane1` |
| 短提示 | **227.4** | 217.6 | `finsht` / `lane1` |
| 32K | **240.1** | 207.9 | `finsht` / `lane1` |

1 槽不但没更快，32K 上还低 13 %。所以"8 槽是为并发付单流代价"这个假设不成立：
**一套 `--max-running 8` 同时是单流最优与 8 路最优**，不必按负载切换。

### 3.5 与社区同款硬件的对照（同一把尺子：`basalt-bench`）

仓库自带 `basalt-bench`，社区表就是它生成的（`docs/community/runs/qwen4-35b-a3b/`，69 条，字段固定）。
用它的协议（三个 decode fixture + 16K/64K 两个 prefill，每个都在新进程里冷跑）测我们：

```
bin/basalt-bench --model <pack> -t conv,struct,prose -p 16384,65536 -r 2 -- \
  --kv int8 --max-context 66661 --prefill 8192 --ram-reserve-mib 4096 --vram-reserve-mib 400
```

两次重复，均值 ± 标准差：

| 项 | 本机（5080 Laptop 16G / 26 GB） | 社区 5080 Laptop 16G / 30 GB（`bf55f01`，12-06） | 社区 5090 Laptop 24G（`chang110`，12-08） |
|---|---:|---:|---:|
| prefill 16K | **12 560 ± 1 521** | 10 829 | 11 360 |
| prefill 64K | **13 202 ± 107** | 11 665 | 13 029 |
| decode conv | 242 ± 10（接受 65.2 %） | 266.6（65.7 %） | 274.6（66.5 %） |
| decode struct | **564 ± 1**（94.6 %） | 563.3（94.5 %） | 625.8（95.6 %） |
| decode prose | 202 ± 1（60.6 %） | 216.8（61.0 %） | 233.4（59.4 %） |

- **社区行的 `decode_tps` 是三个 fixture 的 token 加权合计**（9385 tok ÷ 三段用时）：他们是 **429**，
  本机 **413**（−3.4 %）。所以"差 429"这件事的真实差距是 3.4 %，不是 100 %；单看 struct 甚至打平。
- **prefill 超过社区同款 5–14 %**；结构化 decode 打平（564 对 563）。
- conv / prose 低 8–9 %，而**草稿接受率与草稿长度都相同**（65.2 % 对 65.7 %，2.43 对 2.4 token/窗口），
  所以差的是每轮验证的耗时（10.0 ms 对 8.9 ms），不是草稿质量。可查的差别只有内存：
  社区那台 30 GiB，本机 26 GiB，权重包的 19.6 GiB 在页缓存里更紧。这一项改配置改不动。
- 重复性：decode 的两次重复标准差 0.2–4 %，prefill 16K 是 ±12 %（第一次冷、第二次热）。

## 4. Agent 负载：会话复用与其边界

### 4.1 四条 32K 会话，按真实 agent 发法跑两轮

| 场景 | 墙钟 | 聚合 | prefill 聚合 | 每流 decode | cached | label |
|---|---:|---:|---:|---|---:|---|
| 第一轮（4×32K 冷读） | 12.84 s | 39.9 | 9980 | 13–72 | 0 | `fincnv` |
| **第二轮（messages 带 assistant 角色 + session id）** | **2.01 s** | **249.2** | 80 | **70–85** | **128 604 / 128 764** | `fincnv` |
| 第三轮（同会话再加一轮） | **1.76 s** | 290.7 | 90 | 78.8–105.9 | 129 231 | `n_conv3` |
| 把回复拼进 user 文本（blob 形态） | 11.20 s | 45.7 | 11 497 | 15–101 | **0** | `bs_conv4t` |
| resume（同会话隔 3 s 再问） | 9.47 s（两轮） | 13.5 | 3382 | 211 / 195 | 32 024 | `fincnv` |
| shared4（4 路共享 30K 前缀） | 11.05 s | 46.3 | 10 868 | 15–89 | **0** | `bs_agent4x32k` |

- **增量复用成立且极好**：第二轮 TTFT 0.11–0.14 s、前缀命中 99.9 %，墙钟是冷读的 1/6。
- **两个前提缺一不可**：① 助手回复按 assistant 角色回传（拼进 user 文本则 `cache_n=0`）；
  ② 带 session id 让请求落到持有该 KV 的槽。
- **没有跨槽前缀共享**：4 路共享 30K 的提示被各读一遍。但并行 prefill 把它的墙钟压到与本机
  NInfer 的"3/4 命中 + 串行 prefill"相近水平。

### 4.2 会话多于槽：停泊（parking）是净零，不是白拿

20 条 32K 会话（共 640K 位置）挤 524 288 位置的池，第二轮必然有会话已离开池：

| `--conversation-cache-mib` | slots | 第一轮 | 第二轮 | 第二轮 cached | label |
|---|---:|---:|---:|---:|---|
| 0（出货默认） | 4 | 62.49 s | 50.99 s | 128 539 / 640 608 | `park0` |
| 8192 | 4（默认上限） | 65.19 s | 51.57 s | 128 660 | `park8192` |
| 8192 | **20** | 72.43 s | **40.93 s** | **385 642** | `park8192_s20` |

- 把 `--conversation-cache-slots` 抬到 20 真能把命中从 20 % 提到 60 %，但**第一轮变慢 16 %**
  （每次停泊要拷快照），两轮总墙钟 113.5 s 对 113.4 s——**净零**。
- 停泊的真实上限是主机 RAM 的地板线：`parking refused ... host free 2921 MiB < required 3049 MiB
  (need 489 MiB + floor 2560 MiB)`。本机只装得下约 5 条 32K 会话的快照。
- 结论：**在这台 26 GB 的机器上保持默认关闭**：收益与代价抵消，而它引入两个参数和一条 RAM 压力路径。
  换机器时这条会变：125 GB 那台的单价见 B.2 的“会话保留”表（机制相同，快照上限不同）。

## 5. 容量：边界在哪里（每条都是单变量）

### 5.0 0.7.1 的新构建在 26 GB 机器上需要显式 `--ram-reserve-mib 4096`

`03718b9` 的自动专家缓存先按总 RAM 预算决定"多少专家进显存"，再建 KV 池。在 26 GB 的机器上它把显存
填到只剩几十 MiB，KV 池的第一次 `cuMemMap` 直接失败：

```
[server] error: elastic KV: the driver has no VRAM for the KV pools (13503 MiB free, 40 MiB wanted)
[server] error: dflash2: the weights do not fit on the device (13455 MiB of 16275 MiB VRAM free)
```

把主机侧的预留抬到 4096 MiB（`--ram-reserve-mib 4096`）后，专家少进显存约 0.5 GiB，1 槽与 8×64K 都能起。
默认 2048 在 1 槽 32K 上就失败，与并发无关。`c8a5f32` 没有这个问题。

### 5.6 显存预留 700 MiB 会饿死专家缓存（`--vram-reserve-mib 400`）

同一个二进制、同一晚，只改这一个值：

| `--vram-reserve-mib` | 32K 单流 decode | copy1 | 8×64K 墙钟 |
|---|---:|---:|---:|
| 700（引擎默认） | 195.6 | 366.4 | 42.24 s |
| 500 | 225.5 | 490.9 | — |
| **400** | **240.8** | **499.6** | **41.16 s** |
| 300 | 210.0 | 469.2 | — |
| 200 | 243.7 | 484.5 | — |

700 MiB 的预留从专家缓存里扣掉约 12 %，于是 32K 的命中率掉到 93.6 %（400 时 96 %+），每 token 多搬专家。
200–500 之间不可分辨；取 400 兼顾"KV 池能 map"与"缓存够大"。低于 200 未测。

### 5.1 checkpoint 池是 8×64K 能否启动的决定项

引擎默认 `--checkpoint-pool-mib 4096` 在 8×64K 上**必挂**（两次复现，报错文本不同、
都是 VRAM）：

```
[server] warning: deferred checkpoint copy off: cannot create the deferred checkpoint stream: out of memory
[server] error: startup: the GPU reported out of memory after the checkpoint pool (2335 MiB page-locked, 8756 MiB of host RAM free)
[server] error: engine reported zeroing slot 0's state: out of memory        ← 同一配置的另一种失败形态
```

| 池 | 8×64K | 备注 | label |
|---|---|---|---|
| 4096（默认） | ✗ OOM | 复现 2 次 | `chunk8192`, `chunk8192_repro` |
| 2048 | ✓ 45.52 s | 相同吞吐 | `cp2048_p8k` |
| 1024 | ✓ 45.73 / 46.44 s | 多轮复用完好（§4.1） | `cp1024_p8k_b`, `fin64k` |
| RAM 上限把它关掉 | ✓ 51.75 s | 静默：`cache_n` 仍能命中，但少了检查点 | `bs_8x64k_def` |
| `--prompt-cache 0` | ✓ 45.90 s，但**多轮复用全废** | `cache_n=0` | `pc0_8x64k`, `pc0_conv` |

`--prompt-cache 0` 不是"省一点内存"的选项：它把 `cache_n` 打成 0，agent 的第二轮重新读 128K。

### 5.2 prompt chunk：8192 已饱和

| `--prefill` | 8×64K 墙钟 | prefill 聚合 | label |
|---|---:|---:|---|
| 8192 | **45.73 / 46.44 s** | 11 202 / 11 032 | `cp1024_p8k_b`, `fin64k` |
| 16384 | 47.55 s | 10 773 | `cp1024_p16k` |
| `auto` | ✗ 起不来（暂存缓冲按 `--max-context` 要） | — | `bs_1x64k`, `bs_2x64k` |

更大的 chunk 不再更快。新构建上重测（`--vram-reserve-mib 400`）：8192 → 41.16 s / 12 445 tok/s，
16384 → 41.69 s / 12 289，32768 → 46.27 s / 11 070。引擎会按可用缓存槽把 chunk 钳到「读一次需要的槽数」，
8192 已越过拐点，32768 反而明显更差。

### 5.3 KV 格式：int8 就是最好，更小反而更慢

| `--kv` | 每 cell | 8×64K 墙钟 | prefill 聚合 | label |
|---|---|---:|---:|---|
| **int8** | 1056 B | **46.44 s** | **11 032** | `fin64k` |
| k8v4 | 816 B | 68.27 s | 7504 | `kvfmt_k8v4` |
| nvfp4 | ~528 B | 78.13 s | 6556 | `kvfmt_nvfp4` |

省下的显存给了专家缓存，但 attention 的多读/解量化代价远大于收益。**显存不是 8×64K 的瓶颈，
prefill 的算力才是**——这条也解释了为什么 §3 的聚合被 prefill 钉住。

### 5.4 其它形态

| 配置 | `--prefill` | 结果 | label |
|---|---|---:|---|
| 1 × 32K / 4 × 32K / 8 × 8K | auto | 起 | `bs_1slot` 等 |
| 8 × 32K | auto | ✗ `out of memory after the checkpoint pool` | `logs/bs_8slot_32k.log` |
| 8 × 32K / 8 × 64K | **8192** | **起** | `bs_8x32k_def` / `fin64k` |
| 1 × 64K / 2 × 64K | auto | ✗ staging / `mapped staging allocation failed` | `bs_1x64k` / `bs_2x64k` |
| 1 × 64K / 2 × 64K | 8192 | 起 | `bs_1x64k_p8k` / `bs_2x64k_p8k` |
| 1 × 128K | 8192 | 起，12.20 s | `fin128k` |
| 8 × 32K，`--expert-cache 4600 --resident-budget-gib 5` | 8192 | 起但更慢（错误方向，§7） | `bs_8x32k_rb5` |

机制（引擎日志原文；前半句是 pin 的降级路径，真正撞的是主机内存与显存总量，见 `../MODEL.md` §1.2）：

```
FileExpertSource: mapped pinned cache complement ready: resident 17.55 GiB, pinned 15.01 GiB in 102 s;
  registered 15374 MiB in 15 ranges; CUDA registration refused (out of memory); mlock failed (raise ulimit -l)
basalt batch: a read lends cache slots for a part of 32024 tokens (chunk 8192): its buffers need 1.57 GiB
```

### 5.7 热前缀 8 流的匹配对照（与 NInfer 同日、同构、各 3 次）

场景 `conv8`：8 条 32K 会话，第二轮带 assistant 角色 + session id，各生成 128 token，同时到达。
两引擎用同一个场景定义（脚本已同时加进两个 bench）。

| | Basalt（`warm8_b1..3`） | NInfer IQ1_S（`warm8_n1..3`） |
|---|---|---|
| 前缀命中 | 99.88 % | 99.83–99.88 % |
| 墙钟 | 3.44 / 3.57 / 3.95 s | 5.11 / 5.27 / 5.53 s |
| 聚合 Σgen/墙钟 | 298 / 287 / 251 | 200 / 194 / 185 |
| decode 合计 | 378 / 362 / 324 | 271 / 257 / 262 |
| 每流中位数 | 46.6 / 45.0 / 40.7 | 33.7 / 32.4 / 31.4 |

**Basalt 快 1.39×（每流中位数）/ 1.48×（墙钟）**，三次重复的区间不重叠。
由此撤回"Basalt 8 路 decode 只有 NInfer 的 1/9.5"——那是冷提示下 prefill 切碎 decode 造成的假象。

### 5.8 上限清单：引擎硬限、本机默认、物理边界

`start.sh` 里的 `CTX=65536` / `LANES=8` **不是引擎限制**，是本机实测过的点。引擎侧（源码/文档为证）：

| 项 | 值 | 来源 | 性质 |
|---|---|---|---|
| `--max-context` | 默认 8192，文档范围 8192..1048576（模型原生 1M） | `~/basalt/docs/models/qwen4-35b-a3b.md`；解析器只拒 ≥2^31（`src/models/qwen4exp/cli/options.cpp:94`），适配器不按 pack 的 `context_length` 拒绝 | 参数层几乎无硬限；1M 是模型/文档的范围，不是引擎强制 |
| `--max-running` | 1..64 | `serve/config.py:21`（RUNNING_MAX）、`include/basalt/models/qwen4exp/kernels/verify_kernels.hpp:33`（kMaxBatchSlots=64） | 硬限 64 槽，server 与引擎同一个数 |
| `--prefill` | 默认 `auto`，ceiling 65536 | `src/models/qwen4exp/cli/options.cpp:40` | 只影响一次读的暂存；`auto` 按 chunk 要缓冲，本机必须给 8192（§5.2） |
| `--max-payload-mib` | 默认 256，无上限 | `serve/config.py:701` | 与上下文无关：100K token 的提示约 0.4 MB 文本；只有大图 data URL 才接近 |
| `--fit-max-tokens` | 默认关 | `serve/config.py:677` | 关 = 超上下文的请求回 400 并报出长度，不静默截断 |
| `--penalty-last-n` | ≤4096 | `serve/config.py:411` | 内核惩罚窗口 |
| `--video-max-tokens` | 默认 12288，≤262144 | `docs/models/qwen4-35b-a3b.md` | 视频预算 |
| MTP 草稿表 | 按 `min(ctx,262144)` 分配 | `src/models/qwen4exp/load/sessions.cpp:505`、`load/decode.cpp:232` | 只用 `--drafter mtp` 时相关；DFlash2 的环按 `--spec` 窗口、与 ctx 无关 |
| 多卡 prompt 分块区 | 按 131072 格规划 | `src/models/qwen4exp/load/prompt_split.cpp:149` | 单卡不受影响 |
| 弹性 KV 底仓 | 每槽 4096 格（单槽 32768） | `include/basalt/core/elastic_kv.hpp:14-15` | 启动时 K/V 只占这些格，剩下的按需从专家缓存借 |

**真正限制长度的是乘积，不是参数**：int8 每位置约 12.6 KiB（方程与系数在 `../MODEL.md` §1.1），本机池的
`ceiling=` 行实测 `524288` 格（`logs/ab_new.log`、`logs/edge64_b_default.log`），恰好等于 8×64K；1 槽 128K 的
那次是 `ceiling=131072`（`logs/f2_1lane.log`）。引擎把 ceiling 钳在 `N × ctx`，所以该行既是池的物理上限，
也是这次配置想用的总位置数。各长度需要多少、在别的卡上怎么算 `LANES`：`../MODEL.md` §1.1 的池天花板不等式。

实测到的边界：1×128K 起得来（`fin128k`）；8×128K 起不来；8×64K 正好把池填满（§3）。`CTX` 抬到超过
「池 ÷ LANES」不会为各槽预留完整 K/V。实际准入要看共享池剩余空间，单条满长也要校验最终的
`elastic_kv_ceiling`（见 Win11 一节）。但这一条不能当成
「高 CTX 启动一定没事」——见下面的 8×131072。

**8×131072 起不来的实测**（`logs/edge_ctx131072_b.log`）：权重放完后 `kv 0.1GiB cuda0 slots=8x131072`，
随后 `error: reading the model: copy to device 0: out of memory`——失败发生在 load 的读入后的分配/拷贝步
（`core::place_start`），不是参数被拒。因池底仓只有 0.1 GiB，这不是「KV 预留」引起；具体是 `late_b` 里哪一项
估少了**未定位**。下次用单变量试：`SPEC=0`（关草稿环）、`CPOOL=2048`、`LANES=4 CTX=131072`。
在定位前，>64K 的用法取 `LANES=1..4`。复现脚本：`experiments/longctx.sh`（SPEC=0 / 无检查点池 / 4 槽 / 96K 四个单变量）。

## 6. `basalt-probe`（引擎自带，只打印不落 JSON）

```
5080 Laptop GPU 507 GB/s | PCIe 53.3 GB/s | RAM 90 GB/s
decode cold  prose 180  conv 203  struct 399 tok/s      （cold = 加载后第一个请求）
adapt test  1/96/0.85 260 | 64/256/0.70 248 | 1/160/0.85 265 | 1/12/0.85 262  (band 3.0%)
suggested: --pool-workers 16；--adapt-swaps 160 (+3%)
```

- 结构化输出 399 vs 散文 180：DFlash2 的收益集中在代码/JSON/工具调用，与 §3.1 一致。
- **两个建议都没采纳**：`--adapt-swaps 160` 的 +3 % 落在 probe 自己的 3.0 % 噪声带内；
  `--prefill-cpu-share` 0.50 是 −6 %。

## 7. 被推翻的假设（墓碑）

| 曾经写下的 | 实际情况 | 证据 |
|---|---|---|
| "8×32K 装不下，需要 `--expert-cache 4600 --resident-budget-gib 5`" | 装得下；真因是 prompt chunk 缓冲 → 主机 pin 失败。压专家缓存是错误方向：短并发 286→138 | `bs_8x32k_def` vs `bs_8x32k_rb5` |
| "8×64K 在本卡不可能" | 46.44 s 跑完 512K token | `fin64k` |
| "64K 提示三种形态都失败" | 只在 `--prefill auto` 下失败 | `bs_1x64k_p8k` |
| "带 session id 就能复用前缀" | 还要按 assistant 角色回传；拼进 user 文本则 `cache_n=0` | `fincnv` vs `bs_conv4t` |
| "16 路会更快" | 16×32K 比 8×64K 同 token 量更慢（54.04 对 46.44 s） | `fin16x32k` |
| "更大的 prompt chunk 能再快一点" | 16384 反而略慢（10 773 对 11 032 tok/s） | `cp1024_p16k` |
| "更小的 KV 格式能腾出专家缓存、加速" | k8v4/nvfp4 的 prefill 掉 32–41 % | `kvfmt_k8v4` / `kvfmt_nvfp4` |
| "停泊会话能省掉重复 prefill" | 命中率 20→60 %，但第一轮慢 16 %，总墙钟净零；且 RAM 地板卡在 ~5 会话 | `park8192_s20` vs `park0` |
| "MTP drafter 在散文上更好" | 三个场景都输给 DFlash2（1.54–1.85×） | `mtp_drafter` |
| "`checkpoint-pool-mib 0` 可以关掉检查点" | 引擎拒绝（<2 个检查点）；关检查点要 `--prompt-cache 0`，那会连前缀复用一起废掉 | `chunk8192_cp0`, `pc0_conv` |
| "投机窗口越大越好（16 > 8）" | 只在短提示成立；32K 上 16 比 8 低 29 %。默认 8 是最平衡的单值 | `spec16` / `spec12` / `finsht` |
| "8 槽会为并发牺牲单流速度，需要一套单流配置" | 1 槽在三个场景上都不更快（32K 低 13 %） | `lane1` vs `finsht` |

| 旧 build（`c8a5f32`）的整套数字 | 已作废：新构建 8×64K 42.11 s（旧 46.44）、短提示 278（旧 227）、copy1 366（旧 324）、128K 10.83 s（旧 12.20）；但单流 32K decode 反而掉了（183–208 对 240） | `nb_*` 对 `fin*` |
| "自动专家缓存可以直接用" | 26 GB 机器上要显式 `--ram-reserve-mib 4096`，否则 KV 池 map 失败 | §5.0 |
| "`--vram-reserve-mib` 保持引擎默认 700" | 700 让 32K 单流 decode 掉 18 %、copy1 掉 27 %；400 恢复 | §5.6 |
| "新构建的 decode 退化是引擎变慢" | 是预留值的问题：换 400 后新构建全面快于旧构建 | `ab_*` 对 `f2_*` |

## 8. 限制与未测

1. **8×64K 同时 decode 时每流 1.6–21.9 tok/s**（§3 总表）：512K token 的 prefill 占满 46 s。
   真实流量错峰到达，不会 8 条 64K 同时冷启。
2. **主机内存 26 GB 是硬边界**：pin 本身不受 `ulimit -l` 限制（`cudaHostRegisterMapped` 到 8 GiB
   实测成功）；auto chunk 失败是因为暂存缓冲按 chunk 线性放大，撞的是内存总量与显存。
3. **没有跨槽前缀共享**（§4.1）；停泊（§4.2）是唯一跨槽保留机制，且是净零。
4. `--ple-io ram`（把 11 GiB 表锁进 RAM）在 26 GB 里装不下，未测；WSL 把 NVMe 报成 rotational 是误报。
5. **本机** `--kv` 的 `q4_0`、`k8v5`、`fp16` 未测（q4_0 在 Win11 上测过，见 B.2）；`k8v5` 需要 `kv-resident` 之外的路径，收益方向同 §5.3。
6. `--spec` 已扫 4/8/12/16（§3.1）；`--suffix-draft` 宽度与 `--relaxed-drafting` 未测。
7. **本机** `--expert-profile-save`、`--vram-elastic`、`--conversation-cache-disk-mib` 未测（磁盘层在 Win11 上测过，见 B.2）。
8. 单次运行；同配置 `c1_short` 见过 227–236 tok/s（跨 run 10–15 %），`c8_64k_x` 见过 45.5–46.9 s。
9. **>128K 与 >16 槽未测**：引擎给出 `--max-context` 到 1,048,576、`--max-running` 到 64，本机只验证了
   1×128K、8×64K、16×32K。8×131072 的一次失败见 §5.8（环节未定位）。
10. `--mtp-window`（默认 32768）与 `--drafter mtp` 在 >32K 上下文上的取舍未测；DFlash2 不受它影响。

---

### WSL2 回归补充

**0.7.2 回归**（36ce9ad 构建）：`refresh072_typical` conv8 热轮 8.98 s / 113.99 tok/s（命中 192,916，
重读 64,619）；`refresh072_cp1536` 池抬到 1536 MiB 后反而只命中 96,455、17.12 s——**不据此推断池越大越差**，
默认仍 1024；`refresh072_dflash2` 热 64K 命中 513,292、整批 219.99 tok/s（同实例后测，不作跨版胜负）。

**Vision**：`vision_agent8` 三轮 44.13 / 2.56 / 4.64 s；`vision_agent8_v072` 37.38 / 2.15 / 4.55 s；
`vision8_clean` 首批 30.90 s、原样重放 2.45 s（重放另有约 600 token 前缀命中，不能把差异全归给 Vision 编码）。

**扩展复核**：`edge64_b_default` / `_paired` 的 `conv8_64k` 冷读 47.19 / 49.41 s，第二轮均命中 513,292、
只读入 319 token、118.06 / 122.79 tok/s；`paired` 随后测 `conv8` 只有 100.07 tok/s（同实例先后，非等价状态），
独立启动的 `edge_ctx65536_b` 同场景 274.91 tok/s。`edge_ctx131072_b`（8 槽 / 131072）首请求 `copy to device 0: out of memory`。

## B. Win11 桌面（125 GB RAM / 桌面 5080 16 GB / `D:\basalt`）

本节是这台机器上 Basalt 的唯一事实来源（三个模型：Qwen4-35B-A3B、Qwen3.8-Flash-Next、
DeepSeek-V4.1-Flash）。标签 → 数据在 `results/<label>.json`；本机专用脚本
`experiments/win11-run.py`（新增场景使用远端 p2/hot-probe.py，旧 roll 使用 p2/run.py），容量探针 `experiments/win11-capacity.ps1`。

### B.0 机器、工件、放置

| 项 | 值 |
|---|---|
| 机器 | Win11 IoT LTSC，Ryzen 9 9950X3D（win11_audit_dec14.cpu），**125.3 GB RAM**，RTX 5080 桌面 16 GB / 360 W；2026-12-18 C: 剩 126.4 GiB、D: 剩 125 GiB |
| 引擎 | **0.8.0**（`D:\basalt\bin\basalt.exe`；桌面原生构建，需 cuBLAS 13 两个 DLL）；2026-12-18 起支持多模型 config/router |
| Qwen4-35B-A3B | `Qwen4-35B-A3B-NVFP4.basalt` 32.02 GiB；专家 VRAM 13.2 + RAM 6.4 GiB |
| Qwen3.8-Flash-Next | `Qwen3.8-FN-UD-IQ1_S.basalt` 65.57 GiB；48 层（36 GDN / 12 QSA）、512 专家 top-10；maxContext **262144**；专家全驻留（RAM 22.5 + VRAM 13.1 GiB，盘上 0）；启动 24.7 s |
| DeepSeek-V4.1-Flash | 当前包 `DeepSeek-V4.1-Flash-1214-UD-IQ1_M.basalt` 242.1 GiB（历史 B.3 的 1017 包结果不可直接当作 1214 结果）；40 层、384 专家 top-6+1、128 窗口、top-512 indexer、Engram；maxContext **1048576**；装不进内存（盘上专家 19.6–53.6 GiB，取决于 `--ram-reserve-mib`）；启动 45–67 s |
| 其它 D: 工件 | `Swift-Qwen4-35B-A3B-NVFP4` / `Qwen4-35B-A3B-NVFP4` 32.02 GiB；`Qwen4-35B-A3B-STQ-2.500bpw-8GB` 24.68 GiB；`Qwen3.8-FN-UD-IQ1_S` 65.57 GiB、`IQ3_XXS` 81.59 GiB、`Q4_K_XL` 107.39 GiB；`Qwen3.8-27B-QUASAR-NVFP4` 19.7 GiB（maxContext 262144） |

### B.1 Qwen4-35B-A3B（既有，唯一一份）

**启动容量**（`win11-capacity.ps1`）：

| 形态 | `elastic_kv_ceiling` | label |
|---|---:|---|
| 8 槽 / 64K / int8 | 524288 | `win11_s8_ctx65536_int8` |
| 32 槽 / 1M / int8 | 905728 | `win11_s32_ctx1048576_int8` |
| 32 槽 / 1M / q4_0 | 1505536 | `win11_s32_ctx1048576_q4_0` |

**32 槽 / 1M / q4_0，1 / 8 / 32 条独立的约 32K 历史，各两轮**（`win11_agent_s32_ctx1048576_q4_0`）：

| 同时到达 | 冷轮墙钟 | 续聊墙钟 | 续聊聚合 | 续聊每流 decode 中位 |
|---:|---:|---:|---:|---:|
| 1 | 2.95 s | 0.44 s | 287.78 | 329.5 |
| 8 | 21.68 s | 3.47 s | 294.95 | 63.7 |
| 32 | 87.97 s | 17.48 s | 234.33 | 8.25 |

32 路冷读 TTFT 2.8–87.5 s；32 路续聊专家命中 47.6 %，8 路 92.4 %。
近 1M 单条（`…_long`）：1,048,400 冷 token + 16 生成 = 104.52 s，KV 扩张借出 7104 MiB，专家槽 6515 → 2276。

**日用两形态**（各 1、8 路两轮）：8 槽 64K int8 冷读/续聊 17.25 / 2.52 s（`win11_agent_s8_ctx65536_int8`）；
8 槽 1M q4_0 报 1,530,880 格，同场景 21.96 / 2.32 s（`win11_agent_s8_ctx1048576_q4_0`）。
该实例 c1 / c8 的 turn2.agg_tps 约 255 / 441。32 槽实例 c32 续聊复用 1,028,883 token，只新增 896；
不能用 int8 的容量解释 q4_0 的降速。专家命中下降与吞吐下降同时发生，未隔离因果。

**缓存压力**（分别 512 / 448 / 512 条，平均约 3377 token，再 recall 64 条，见 win11_audit_dec14.pressure；不可推断 32K；`win11_cache_pressure_*`，`--kv q4_0`、8 槽）：

| RAM 缓存 | 灌满墙钟 | recall 墙钟 | recall 命中 中位 / 均值 |
|---:|---:|---:|---:|
| 64 GiB | 227.3 s | 12.4 s | 99.3 % / 71.4 % |
| 70 GiB | 200.0 s | 9.0 s | 99.3 % / 88.4 % |
| 96 GiB | 231.7 s | 11.7 s | 99.3 % / 74.5 % |

`win11_cache_pressure_64g_branches`（320 条含分支）只跑到 canary，recall 未执行。

**历史异常**（win11_audit_dec14，experiments/win11-audit.ps1）：12 月 10 日有三次原生 C++ 异常，其中两次发生于 prompt 读取。现场仍有 22–36 GiB 左右空闲 RAM。整份日志 12642 条 done 中 10 条 end=error，不能换算成 HTTP 500 率。桌面 serve/handler.py 将 EngineError 映射为 500，具体崩溃原因未定位。

**待处理 prompt 丢失**（hot_q4_100.rows[1].errors）。100 条各约 32K，第一轮按 8 路补位全部成功；同时追加单 token 请求时 98 条成功，2 条 HTTP 500，均为 `the held prompt is gone`。conversation.evictions、refused 均为零。
v0.7.2 的 src/program/serve/state.hpp 中 prompts_cap() = 64 + 4 × 槽数；prompt_handles.cpp 的 hold_prompt 在满时删除最旧句柄。
serve/engine/process.py 的 generate_batched 在等待执行前就创建句柄，原 8 槽最多保有 96 个。此处与 KV、RAM 会话淘汰以及 12 月 10 日的进程崩溃是不同故障。
[桌面修复](README.md#桌面并发修复与复现) 为每个引擎增加一个最多 64 份的 semaphore，等到有位置才发 PROMPT，直至清理 PFREE 才释放。超额请求等待，不限制会话总数。无新增常驻进程或配置开关。

**修复后**（hot_q4_guard.rows，客户端 reqs[].wall 的 p95 取第 95 个顺序统计量）。
100 条独立会话冷轮 3204469 新 token、226.72 s。保持 session_id 并追加真实回复，每次生成 1 token。

| 客户端在途上限 | 成功 | 整批墙钟 s | 客户端 p95 s | 复用 token | 新读 token |
|---:|---:|---:|---:|---:|---:|
|100|100|11.44|11.417|3204469|2000|
|8|100|9.54|0.919|3206469|2000|
|100|100|6.87|6.864|3208469|2004|

三轮均未发生会话淘汰或拒绝。P95 只计提交后时间，8 路补位未计尚未提交的等待。轮序影响明显，不能据此判定哪个宽度吞吐更高。
随后 hot_q4_mix 的 mixed16x16x512 两轮共 32 个热请求全部成功，交替 1 和最多 512 token。单 token 客户端最慢 4.881 s，长生成实际 161–512 token。此次没有复现原生进程崩溃，不能证明长期消失。

### B.2 Qwen3.8-Flash-Next

口径同 `AGENTS.md`：`agg = Σgenerated/wall`（含 prefill 与排队）、每流取 `timings.predicted_per_second`、
TTFT 取 `timings.prompt_ms`；命中率 = `cached/(cached+new)`。冷 prefill 只采信**独立启动的第一波**
（早期"同一实例内递增 N"的 p8=30.75 s / p16=80.17 s 是前序小 N 预热后的读数，已废弃）。

**冷轮：输入 token / 整轮墙钟，含生成，非纯 prefill**（32K 提示，每个并发数各自独立启动，取第一波）：

| 并发 | int8 墙钟 | int8 聚合 / TTFT | q4_0 墙钟 | q4_0 聚合 |
|---:|---:|---:|---:|---:|
| 1 | 6.26 s | 5.11K tok/s / 5.44 s | — | — |
| 8 | 51.29 s | 4.99K / 5.41–6.2 s | 55.96 s | 4.58K |
| 16 | 104.13 s | 4.92K / 5.44 s | 112.29 s | 4.56K |
| 32 | 206.53 s | 4.96K / 5.42–6.1 s | 226.03 s | 4.53K |

**decode**：单流 32K 176.6–183.9 tok/s（`d_fn_smoke`）；8 路全命中合计 127–150（`d_fn_int8_s8` conv8 第二轮
7.81 s / 131.2；`d_fn_int8_s32_hot` 7.03 s / 145.7；`d_fn_q40_s8` 6.84 s / 149.6）。短提示单流 179.6、8 路合计 152–207。

**KV 容量**：`ceiling = min(显存允许量, 槽数 × max-context)`。

| 配置 | ceiling 格 | 换算 | label |
|---|---:|---:|---|
| int8 / 8、16、32 槽 / ctx 262144 | 609,536 · 612,864 · 602,624 | ≈0.63 GB | `d_fn_int8_s8`、`_s16`、`_s32_hot` |
| q4_0 / 8、16、32 槽 | 1,040,896 · 1,031,168 · 1,029,632 | ≈0.60 GB | `d_fn_q40_s8`、`_s16`、`_s32` |
| fp16 / 8 槽 | 324,864 | ≈1.04 GB | `p_fp16_s8` |
| int8 / 8 槽 / **ctx 32768** | **262,144 = 8 × 32,768** | 逻辑上限卡住 | `d_fn_seq16_ctx32k` |
| int8 / 8 槽 / `--vram-reserve-mib 400` | 636,160（对默认 +4 %） | — | `p_int8_s8_r400` |

固定 8 条 conv8_t2，int8 开 8 / 16 / 32 槽时墙钟聚合 131.16 / 125.88 / 126.66 tok/s（d_fn_int8_s8、d_fn_int8_s16、d_fn_int8_s32_hot）。前序请求不同，未分辨明显槽数损失。q4_0 开 8 / 16 槽对应 149.61 / 141.01，冷轮较慢。未据此判断质量等价。

**会话保留的三层与"停泊管道"**（32 条互不相同的 32K，8 槽，每档独立启动，各两遍）：

| 在手数 | 停泊预算 | 第二遍墙钟 | 命中 | `parked` / `evictions` | label |
|---:|---:|---:|---:|---|---|
| 串行（1） | 8 GiB + 磁盘 16 GiB | 46.8 s | 100 % | — | `d_fn_seq32_disk` |
| 2 | 0 + 磁盘 12 GiB | 127.8 s | 50.0 % | 8 / 39 | `d_fn_roll32w2` |
| 8 | 0 + 磁盘 12 GiB | 116.64 s | 56.2 % | 8 / 36 | `d_fn_roll32w8` |
| 16 | 0 + 磁盘 12 GiB | 92.3 s | 68.7 % | 8 / 35 | `d_fn_roll32w16` |
| 16 | 8 GiB + 磁盘 12 GiB | 98.7 s | 68.7 % | 12 / 46 | `d_fn_roll32w16_cbm8g` |
| 16 | **32 GiB** + 磁盘 12 GiB | **37.7 s** | **100 %** | 27 / **0** | `d_fn_roll32w16_park32g` |
| 16 | 0 + 磁盘 12 GiB（**100 条**会话） | 650.6 s | **0 %** | 8 / 187 | `d_fn_roll100w16` |
| 16 | **60 GiB** + 磁盘 12 GiB（**100 条**） | **126.5 s** | **100 %** | 90 / 8 | `d_fn_roll100w16_park60g` |

旧 roll 是按组等待的相同提示重放（远端 p2/run.py），非持续补位的多轮对话。表中 100% 为四舍五入。
100 会话两配置首轮均有命中，同时改变 RAM、缓存槽数和空闲下限。成功组合有复用价值，不能推出最低预算、单次恢复均值或磁盘失效机制。
d_fn_seq16_diskonly 在 RAM 预算为零时第二轮仍接近全命中。桌面 docs/running.md 说明磁盘有独立写入队列，Flash-Next 还支持分块读写。

**追加对话与短决策**（hot_fn16.rows，16 槽 int8，16 条约 32K，持续补位）。
单 token 冷轮 89.58 s，追加后 5.38 s，复用 512535 token，新增 352。
后续将上限放宽到 64，但全部自然停止于 2 token。客户端宽度 8 → 16 → 8，整轮分别 4.42 / 8.22 / 3.27 s，
每轮都保留长前缀。短请求不宜盲目增加实际在途数，未测出长输出的最优并发。没有比较两个最大槽数。

### B.3 DeepSeek-V4.1-Flash（历史 1017 包）

> 本节数字来自旧 `1017-UD-IQ1_M` 包与 0.7.x；当前 1214 包在 0.8.0 上未完成新测量，不可混用。

- `d_ds_fp8_s32` 的 32 槽默认计划首个长请求失败，桌面 p2/results/ds_fp8_s32/server.log 有 RAM low。
  `d_ds_fp8_s8_r8g` 同时减少槽数并显式留出 8192 MiB 后可用。两项变化无法分离因果。
  后者的 p1 墙钟 34.84 s，hot1 原样重复 4.41 s、复用 32482 token。short8 墙钟聚合 20.67 tok/s。
- `hot_ds8`，使用相同启动参数，启动时仍有 25 GiB 专家在 SSD，放置依可用 RAM 浮动。
  前两行 probe4x4x1，四个独立约 32K，固定 session_id，每次只生成一个 token。
  修改最后一段用户消息中的编号后，第二轮与首轮一样 cache_n 全零，墙钟 81.57 / 84.98 s（第二轮 / 首轮）。
  不能以原样重放估计前缀被修改的成本。后续场景由操作者主动中止，连接错误不计入故障。
  未证明 8 路饱和，也未验证 100 个会话可热恢复。

### B.4 当前桌面部署：v0.8.0 多模型 config（2026-12-18）

配置文件：远端 `D:\basalt\basalt_config.json`，本地存档 [`experiments/win11-multi-config.json`](experiments/win11-multi-config.json)。计划任务入口 `D:\basalt\start-at-boot.cmd` 现为 `bin\basalt serve --config basalt_config.json --python runtime\python.exe --api-key qkaiteam`，默认加载 `models` 第一项 Swift；8 个 D: 工件全部配置，别名 = 文件名去 `.basalt`。`max-loaded-models: 1`（单卡不能同时驻留两个）；切换是同一 server 进程内换 engine。

公共顶层：`resident-budget-gib 96`、`checkpoint-pool-mib 1024`、`prefill 8192`（DeepSeek/27B 自动跳过）、`vram-reserve-mib 512`、`conversation-cache-disk-mib 32768`（每模型上限，各自默认 C 盘目录）、`conversation-cache-disk-queue-mib 4096`、`conversation-cache-min-free-mib 8192`、`conversation-cache-slots 2147483647`、`vision dynamic`、`host 0.0.0.0:8080`、`cors-origin "*"`。

| 模型 | kv | max-context | max-running | spec/draft | conversation-cache-mib |
|---|---|---:|---:|---|---:|
| Swift-Qwen4-35B-A3B-NVFP4 | nvfp4 | 1048576 | 8 | 默认（DFlash2/spec8） | 98304 |
| Qwen4-35B-A3B-NVFP4 / STQ-2.500bpw-8GB | nvfp4 | 1048576 | 8 | 默认 | 98304 |
| Qwen3.8-FN-UD-IQ1_S | nvfp4 | 262144 | 8 | 默认 | 81920 |
| Qwen3.8-FN-UD-IQ3_XXS | nvfp4 | 262144 | 8 | 默认 | 65536 |
| Qwen3.8-FN-UD-Q4_K_XL | nvfp4 | 262144 | 8 | 默认 | 40960 |
| Qwen3.8-27B-QUASAR-NVFP4 | int8 | 131072 | 1 | spec 0、`kv-resident 1`、`vram-reserve-mib 256` | 98304 |
| DeepSeek-V4.1-Flash-1214-UD-IQ1_M | fp8 | 1048576 | 8 | spec 0；resident-budget-gib 104；ram-reserve-mib 512 | 0 |

Qwen4 系用 nvfp4 的小 KV 换容量；DeepSeek 只接受 fp8/fp16；Qwen3.8-27B 在 16 GB 卡上无法用 nvfp4 装下最小 KV（1024 上下文需 380 MiB，可用 0 MiB），只能 int8 + KV 流式驻留 RAM；`max-context 131072` 时短提示快（约 0.14 s TTFT / 52 tok/s），32K 提示约 4.1 s TTFT / 19 tok/s，262K 短提示也约 47 s；按 131072 配置。

### B.6 2026-12-18 多模型实测（典型 1/8 路 32K）

**Phase III 审计注记**：本节 `mm_*` 由旧测量脚本采集；其预热请求带具名 session，占住 3/8 槽，且 p8/hot8 工件请求不带 session，因此 **8 路与热轮数据无效**（实际最多约 5 槽）；仅 `solo32` 等单流数据可用。正确结果见 §B.9；本节保留作历史证据，不再用于结论。

原口径：`p8` 为 8 条独立 32K 冷读，`hot8` 为同 8 条第二轮，`solo32` 为单流 32K，`short8` 为 8 条短提示。标签 `results/mm_*.json`。

| 模型（label） | p8 墙钟/聚合/解码中位 | hot8 墙钟/聚合/解码中位 | solo32 墙钟/解码中位 | short8 墙钟/聚合/解码中位 |
|---|---|---|---|---|
| Swift（`mm_swift_default`） | 18.65 s / 54.91 / 77.3 | 3.22 s / 318.34 / 46.0 | 1.98 s / 246.4 | 6.36 s / 322.06 / 68.3 |
| Qwen4 NVFP4（`mm_qwen4_default`） | 18.52 s / 55.29 / 72.0 | 3.12 s / 328.16 / 48.4 | 1.87 s / 303.7 | 6.06 s / 337.81 / 73.9 |
| Qwen4 STQ（`mm_stq_default`） | 33.87 s / 30.23 / 91.2 | 2.10 s / 488.77 / 70.7 | 4.04 s / 289.9 | 6.11 s / 335.29 / 72.3 |
| FN IQ1_S（`mm_fn_iq1_default`） | 55.07 s / 18.60 / 33.7 | 7.78 s / 131.66 / 19.3 | 6.38 s / 144.9 | 17.22 s / 106.17 / 20.9 |
| FN IQ3_XXS（`mm_fn_iq3xxs_default`） | 67.00 s / 15.28 / 28.1 | 11.55 s / 88.67 / 13.1 | 7.47 s / 99.3 | 24.82 s / 73.85 / 15.0 |
| FN Q4_K_XL（`mm_fn_q4_default`） | 73.26 s / 12.79 / 9.5 | 16.34 s / 57.83 / 9.1 | 8.50 s / 59.5 | 33.01 s / 49.20 / 11.7 |
| DeepSeek 1214（`mm_ds_default`） | 231.05 s / 3.45 / 6.4 | — | 27.66 s / 25.2 | 72.16 s / 25.32 / 4.6 |

- **NVFP4 Qwen4 系**：Swift/Qwen4/STQ 的典型 32K 单流 ~246–304 tok/s，8 路冷读 ~18–19 s（STQ 33.87 s，prefill 约一半），热 8 路 318–489 tok/s。STQ 冷 prefill 慢于 NVFP4 包，但热轮 decode 合计更高。
- **Qwen3.8-Flash-Next**：IQ1_S > IQ3_XXS > Q4_K_XL；Q4_K_XL 虽更高质量档，但本机 8 路 32K 冷读 73.26 s、热 8 路 57.83 tok/s，明显慢于 IQ1_S。
- **DeepSeek 1214**：8 槽 1M fp8 + `resident-budget-gib 96` 能加载并跑完 8×32K，但读盘/专家代价决定其极慢（p8 231.05 s），符合“可用但非优化重点”。

**draft 实测（不猜）**：

| 模型 | 对照 label | 结果 |
|---|---|---|
| Swift | `mm_swift_dflash2` / `mm_swift_spec0_cold` vs `mm_swift_default` | dflash2≈默认 dmtp（p8 18.04/18.65，hot8 3.15/3.22，solo32 2.00/1.98）；关 draft：p8 18.48 持平，hot8 2.70 s/379.91 更快，但 solo32 decode 190.5 对 246.4（−23 %），short8 也略低；保留默认 dmtp/spec8 兼顾单流。 |
| FN IQ1_S | `mm_fn_iq1_spec0` vs `mm_fn_iq1_default` | 关 draft：p8 58.75 s 对 55.07 s，solo32 解码 109.7 对 144.9（−24 %）；默认 spec8 保留。 |
| DeepSeek | `mm_ds_draft6` vs `mm_ds_default` | 默认 DSpark/spec6 的 short8 73.32 s / 24.92 / 4.3 对 spec0 72.16 s / 25.32 / 4.6，无收益；保留 spec0。 |
| Qwen3.8-27B | — | 16 GB 卡上必须 spec0；`kv-resident 1` 仅能保证 262K 可启动，prompt 读极慢，未纳入性能主表。 |

**极压排队与 v0.8.0 prompt 修复**：1000 条同时到达的小请求在 Swift 上，修复前 103 成功 / 897 条 HTTP 500 `the held prompt is gone`（`mm_queue_swift_1000_before_patch`）；v0.8.0 的 Python 层没有旧 0.7.2 补丁，engine handle 上限 `64+4×槽` 会淘汰排队请求已持有的 prompt。把 `generate_batched` 用 64 槽 semaphore 包住、持有到 `PFREE` 后（[`experiments/win11-prompt-guard.py`](experiments/win11-prompt-guard.py)，备份 `process.py.before-multimodel-guard` / `process_batch.py.before-multimodel-guard`），1000/1000 成功、墙钟 35.75 s、p95 35.21 s（`mm_queue_swift_1000_after_patch`）；DeepSeek 100/100 成功、墙钟 65.0 s（`mm_queue_deepseek_100_after_patch`）。切换模型后默认 Swift 已加载，`/v1/models` 8 个模型均无 failed。

限制：本轮未重跑 1000 条互不相同的 32K/1M 冷会话；125 GB RAM 与每模型 32 GiB 磁盘预算下，超预算会话按 LRU 淘汰后仍需重新 prefill。`mm_swift_spec0_cold` 的 short8 行受同模型前缀缓存污染（cached 4238），不用于 cold short 比较。

### B.7 Swift L1/L2 Draft 与测量口径（已按 Phase III 修正）

旧 §B.7 的 warm/no-session 解释和旧并发/MR 表已被 Phase III 审计推翻；以下为修正后的口径。原始结果在 `basalt/results/`。

- 旧 `mm-probe`/`run_workload` 预热使用 `warm0..2` 具名 session，占住 3 槽；无 session 请求只能用剩余 5 槽。因此旧“无 session 时 Draft 失效/热 8 路关 Draft 更快”是测量伪影，不是引擎/Draft 行为。
- 修正后（预热不带 session），Swift 32K high 8 路热前缀 128 输出：same/no-session/new-session 墙钟 0.917/0.953/0.930 s，聚合 1117/1074/1101 tok/s，decode 中位 152/141/146，cached=235801（`fixsess8_*`）；单流热前缀 same/no/new 0.179/0.167/0.244 s（`sess1_*`）。OpenAI-compatible 无 session_id 请求自动复用前缀；多轮追加测试 `mt_*` 均 cached 29045 token。
- L2 修正后（`l2f_swift_def` vs `l2f_swift_spec0`，8 类，c1 均值 / c8 聚合：default vs spec0）：
  code_gen 359/914 vs 186/666；code_edit 444/947 vs 192/682；json_struct 643/1311 vs 199/776；sql_config 452/1002 vs 196/709；tool_call 247/384 vs 143/327；doc_analysis 302/684 vs 184/569；math 477/1154 vs 197/727；open_prose 261/790 vs 197/702。默认 Draft（Swift pack 无 DMTP section，默认是 DFlash2 + spec8）全面更快。
- Holdout L1（`ho1f_swift_def` vs `ho1f_swift_spec0`）：high c1 decode 645 vs193、c8 聚合 240 vs201；low c1 263 vs190、c8 238 vs209。
- Holdout L2 默认（`ho2f_swift_def`）性能与接受率分布一致；L3 v2 真实轨迹：`l3v2_swift_def` c1 8 条墙钟合计 20.0 s、decode 均值 332，spec0 24.9 s/180；c8 两者接近（36.2 vs 37.5 tok/s，均有任务输出长度差异/缓存差异），holdout `l3v2_swift_ho` c8 83.1 tok/s、cached 187655。真实轨迹接受率约 0.46–0.68。
- 修正后 32K 并发曲线（`curve_fixed_swift_def_32k`，每族 8 条）：high 聚合 c1/2/4/8 =244/241/248/256；medium 205/224/232/156；low 163/205/228/222。单次 c8 medium 偏低受任务组成波动影响，需结合重复实验。
- 8 条积压 `max-running` 重复实验（`mrf_swift_mr{1,2,4,8}_c8`，3 次/族，v2 tune）：相对每波最佳的平均/最大损失：
  mr1 8.1%/24.6%；mr2 9.5%/16.9%；mr4 6.8%/25.6%；**mr8 4.0%/10.8%**。
  热前缀 128 输出（`mrw_swift_mr*`）：high 聚合 mr1/2/4/8 =431/434/633/1139 tok/s；low =230/306/453/706 tok/s。MR8 在冷读混合负载最稳且在热轮大幅领先；无自适应改造收益证据。

### B.8 其它模型、KV、内存、Draft 与极压（已按 Phase III 修正）

**KV（Swift 32K high/low，`kv_swift_*`）**
- nvfp4：high c1 2.17 s/771、c8 241；low c1 3.06 s/304、c8 205。
- int8：high c1 2.35 s/756、c8 212；low c1 3.45 s/276、c8 197。nvfp4 更小更快，保留。
- 快速 screen（`swq_kv_*`，high c1 2 条 128 输出；墙钟 / 首 token）：nvfp4 1.47–1.62 s / 1.27–1.32 s；k8v4 2.22–2.39 / 2.01–2.11 s；k8v5 2.27–2.45 / 2.04–2.10 s。此前“数字与结论不一致”已核对：三者墙钟对应值明确，k8v4/k8v5 均慢于 nvfp4；不再用。

**其它模型（修正后标签）**
- Qwen4 NVFP4：`l1_qwen4_def_32k` high c1 2.17 s/766、c8 241；low c1 3.16 s/284、c8 204。L2 子集 `l2_qwen4_def_256` vs `spec0_256` 仍全面优于 spec0。
- STQ：`l1_stq_def_32k` high c1 4.07 s/774、c8 32.64 s/126；low c1 4.98 s/312、c8 37.27 s/110；prefill 慢于 NVFP4 Qwen4；`stq_kv_nvfp4_quick` vs `int8` 的 TTFT 3.27–3.34 s vs 3.43–3.48 s（int8 更慢）。`basalt-bench` 证明 STQ `pp16384` 7121 tok/s vs Swift 17389（2.44×慢），decode 376/811/273 vs Swift 325/783/284，瓶颈是 STQ prefill dequant GEMM 路径。
- Flash-Next IQ1_S：`fn_adapt_*` L2 json/open（256 输出）：c1 spec0/def/spec4/spec16 = json 99/177/174/177、open 112/147/149/147 聚合；c8 = json 256/254/260/252、open 271/253/260/250。Draft 在 c1 显著正收益，c8 静态 Draft 与 spec0 互有 ≤7% 波动；保留默认 Draft，自适应潜力小。`fn_pf*_quick` prefill16384 仅约 +4%。
- DeepSeek：Draft 默认 DSpark spec6 在 L2 high/low 仍慢于 spec0（`l2_ds_draft_128` vs `l2_ds_spec0_128`），保留 spec0。浅深度 spec2/4：`ds_spec2_clean`/`ds_spec4_clean` json c1 略快约 3–5%，open_prose 不优，c8 基本持平；保留 spec0。
- 27B：按 B.4 的 131072 配置；见 B.4 与 §B.9。

**共享/前缀（修正）**
- 旧 `shared/partial` 用户消息前缀 `cached_tokens=0` 是引擎 checkpoint 只在 system prompt 根与 turn 边界所致；错误地当作“跨会话能力缺失”不准确。公共 system prompt + 工具定义可跨会话共享（见 §B.9）。
- 旧 `shared_*_skip` 等基于旧预热数据；结论以 B.9 为准。

**Swift 调优项**
- `--ple-io ram` 无稳定收益（`tuning_swift_ple_ram` high c1 1.92 s 但 low 3.30 s、c8 230/207）；`--prefill 16384` 基本持平（`tuning_swift_p16k` c8 246/203）；保留 `ple-io direct`、`prefill 8192`。
- Draft 算法（`basalt-bench --seed 1 -r 2`）：DFlash2/default vs MTP：conv 359.6 vs353.6 tok/s（持平），struct 793.2 vs758.6（DFlash2 +4.5%），prose 269.9 vs300.9（MTP +11.5%）；L2 子集 `l2a_dflash2` vs `l2a_mtp`（code_gen/json/open_prose/math，c1/c8）：DFlash2 315/750、528/1042、232/661、406/912；MTP 289/575、489/731、248/580、390/704。代理编码负载以 DFlash2 默认最稳；Swift pack 无 `dmtp` section，不能选 dmtp。

### B.9 Phase III：Session/前缀根因、并发、物理瓶颈与审计

- **Session/Draft 根因**：旧测量预热具名 session 占 3 槽；修正后（`fixsess8_*`、`sess1_*`、`mt_*`）same/no/new session 的冷读、热前缀与追加多轮性能一致（8 路热 0.92–0.95 s、cached 235801；单流热 0.17–0.24 s；追加轮 cached 29045）。Draft 收益变化来自测试槽位饥饿，不是 session_id 或 Draft 缓存键；无 session_id 的 OpenAI-compatible 请求自动复用前缀/会话；无引擎改动。稳定 session 仍建议用于多轮槽位亲和。
- **跨会话前缀**：`shared_sys_swift`（system prompt 约 27488 token，不同 session）：c1 首条 cold，其余 7 条各 cached 27488；`shared_sys_swift_c8fresh` c8 新服 cached 192416 = 7×27488，墙钟 5.60 s（对照用户前缀 shared c8 约 18 s）。`shared_tools_swift_c8fresh`（公共 system+tools，约 6380 token）c8 fresh cached 44660 = 7×6380。原生已支持公共 system prompt/tools 跨会话（含并发）共享；用户消息中的任意共享前缀不共享（`shared_swift_nosess_c1/c8`、`shared_swift_keepcache_*`、`shared_swift_pce8192_*` 均 cached=0）。最小使用策略：把公共知识/工具定义放 system message；不修改引擎。
- **32K 8 路与并发解释**：修正并发曲线与 MR 重复表明 8 路并非普遍低于 1–4 路（high c8 256 > c4 248；medium 单波偏低受任务波动；MR 重复中 MR8 平均/最大损失最低）。冷 32K 的瓶颈是 **prompt prefill 串行化**：引擎日志 TTFT 依次约 1.4/3.9/5.8/7.8/10.8/12.8/14.9/16.4 s，单 prompt 29K 约 1.3–2.0 s，8 条合计 ~16 s；prompt 读取总吞吐约 14–15K tok/s，decode 与之重叠。热前缀/短任务 decode 主导时 MR8 远优于低 MR（`mrw_swift_mr*` high 1139 vs431）。没有证据支持动态 active-batch 改造超过静态 MR8（冷 high 的 MR1 优势约 5–9%，但热轮损失 >60%）。
- **物理瓶颈**：`basalt-bench --hardware`：AMD Ryzen 9 9950X3D 16 核，RAM read 61.6 GB/s；GPU RTX 5080 16 GB，360 W，bench 下 SM 约 2780–2820 MHz、mem 14801 MHz。Swift bench：pp16384 17.4K tok/s；conv/struct/prose 325/783/284 tok/s，接受率 58/93/51%，tokens/window 2.6/7.4/2.2，ms/window 7.9/9.5/7.6；verify 1→8 row 5.05→8.52 ms；expert hit 98.5–99.6%，SSD 0。瓶颈是 per-window 固定开销+行数成本；Draft 把可预测 token 摊到同一 window。STQ prefill 走 dequant GEMM（7021 tok/s），因此比 Swift 17.4K 慢 2.4×；decode 与 Swift 同量级。
- **DeepSeek 96/104/108/112 根因（更正）**：旧“96 优于 104”是假象：旧 104 启动时仅 31.7 GiB free（上一进程 pinned RAM 未释放），只放 28.5 GiB RAM 专家、11800 SSD 专家；不是预算本身。等待 free>112 GiB 后重测：96 放 95.9 GiB RAM/3400 SSD（27.3 GiB）、14/40 层 pageable；104 放 103.9 GiB RAM/2400 SSD（19.2 GiB）、16/40 层 pageable；两者 16/16 请求成功，104 在 L2 c1 与 32K 上约快 3–5%（`ds_rb96_clean` vs `ds_rb104_clean`；`ds32_rb96` 16.63 s vs `ds32_rb104` 16.11 s）。108/112 触发 RAM low guard 并出现 HTTP 500（`ds_rb108_clean` / `ds_rb112_clean`，112 为 9 ok/7 err）；最终 DeepSeek 用 **104**。不要用过低 free RAM 启动 DeepSeek；108/112 不可用。
- **Draft/Flash-Next/DeepSeek 补充**：Swift DFlash2 默认优于 MTP（L2 子集 c8 高 12–30%）；DeepSeek 修正后 clean 对照（`ds_rb104_clean` spec0 vs `ds_draft6_clean` 默认 DSpark spec6）：json c1 5.22 s/25.0 agg vs 4.94 s/26.6，open_prose c1 5.44 s/24.0 vs 5.81 s/22.0，c8 open 16.17 s/31.7 vs 18.36 s/27.9，Draft 命中率更低；spec2/4 无实质收益，保留 spec0；Flash-Next c1 Draft 大幅正收益，c8 静态差异 ≤7%，保留默认 Draft。连续接受长度与窗口数据见 `basalt/results/bench_*.json`（Swift struct 94% 窗口落在 8 rows；DFlash2 struct 793 vs MTP 759，prose 270 vs301）；原始 engine/draft log 保留在远端 `D:\basalt\p2\benchlogs`。
- **极压/长会话**：`long100f_swift` 100 条独立 ~30K：cold 100/100、140.40 s、91 evictions、disk 写 87 个/21.39 GiB（22,968,614,912 B）；warm 100/100、20.75 s、cached 2,796,957、disk_restored 100/22.34 GiB（23,990,083,584 B）、refused 0/evicted 0。`ds_long8_press`（DeepSeek，8 条约 10K token）：cold 8/8、86.36 s；warm 8/8、2.18 s、cached 70,962（会话在槽内保留）。`long50_ds_cold` 冷轮 50/50 成功、墙钟 407.4 s、TTFT 中位 8.55 s（提示约 1.5K token、<8192 默认磁盘阈值，未进入磁盘缓存；warm 未完成，不作结论）。`cache_switch_swift_qwen4`：Swift 32K cold→warm 0.06 s→切 Qwen4→切回 Swift 恢复 29049 token，`prompt_ms` 147 ms。
- **审计修正**：旧 `L2/L3/holdout/mm/long100` 的 8 路与热轮数据凡在 §B.6–B.8 出现均以本节修正结果为准；`workloads/run_workload.py` 已修复预热 session、保存 raw timings/`predicted_ms`/metrics conversation、每波增量落盘。
- 当前服务恢复：配置 `basalt/experiments/win11-multi-config.json`（DeepSeek resident 104，27B max-context 131072），默认 Swift loaded，8 模型无 failed。剩余限制：L2 为模板化代表任务；L3 扩大后仍仅少数会话；27B 16 GB 卡物理限制；STQ prefill 算子路径；未做引擎 C++ 改造；1000 条全长 32K 极压未跑。

#
### B.10 2026-12-18 Phase IV：生产 Reasoning、DeepSeek 缓存/稳定性、边界与极压

**口径**：生产推理使用各模型 checkpoint 默认采样：Swift/Qwen4 `temperature=1.0, top_p=0.95, top_k=20`；DeepSeek `/props` 默认 `temperature=1.0, top_p=1.0`（无 top_k）。`/props` 报告 Swift 支持 reasoning effort，DeepSeek 支持 `max/high/low/none`、默认 `high`；请求字段 `enable_thinking`、`reasoning_effort` 经实测生效，`usage.completion_tokens_details.reasoning_tokens` 记录真实 reasoning token。可控 temp0 结果保留在 `p4_sw_t0_*`、`p4_sw_l3p_high_*` 等。

**参数生效验证（`p4_sw_eff_*`，8 条自然终止 prompt，max_tokens 4096，c1）**：同一批 prompt，low/high/xhigh 的 reasoning token 合计 **563 / 3583 / 4769**，总生成 token 3632 / 7168 / 8596，墙钟合计 15.4 / 22.6 / 27.7 s；`enable_thinking=false` 在 L2/L3 全部行 reasoning_tokens=0。DeepSeek probe（`p4_ds_probe`）`none`/off 为0，default/high/max 均产生 reasoning 且 prompt 模板 token 由26增至51。Qwen4 high/xhigh 在短 max_tokens 的 L2 行会撞 answer-room 上限（reasoning 占约0.65–0.68），因此 effort 长度差异用自然终止探针衡量。

**Swift L2 Reasoning（`p4_sw_l2_{off,high,xhigh}`，code/tool/research/math，c1/4/8，counts 1=2,4=4,8=8）**
| 模式 | c1 聚合 / reasoning 比 / acc | c4 聚合 / reasoning 比 | c8 聚合 / reasoning 比 / acc | tool_calls(c1/c4/c8) |
|---|---:|---:|---:|---:|
| off | 360 / 0 / 0.65 | 637 / 0 | 840 / 0 / 0.73 | 4/6/12 |
| high | 346 / 0.64 / 0.65 | 649 / 0.66 | 944 / 0.67 / 0.71 | 3/5/14 |
| xhigh | 340 / 0.68 / 0.65 | 669 / 0.64 | 914 / 0.65 / 0.71 | 2/7/13 |

全 56/56 请求成功、0 errors；tool 调用真实发生（OpenAI tools schema 下产生 tool_calls）。Thinking On 的聚合吞吐与 Off 同级（c8 high 944 vs 840），但生成 token 中约2/3是 reasoning（high c8 25115/37530）。

**Swift 真实 Agent 轨迹（`l3prod_*`，真实 Pi 会话，≤32K token；`p4_sw_l3p_*` tune，`p4_sw_l3ho_*` holdout）**
- tune（16条中取 c1=2、c8=8）：off c8 167 agg、gen2717、prompt113443；high c8 162 agg、gen2545、reason989、prompt129817；xhigh c8 147 agg、gen1918、reason1294、prompt113442（输出为 temp1 随机长度，聚合受输出长度影响）。c1 高/xhigh wall3.5–3.6 s、decode261–328；high/xhigh 的 reasoning 多撞512上限。
- 热续聊（`--warm-followup`，追加真实上一轮 assistant 答案）：high c8 warm **467 agg**、cached129937、prompt新增1534、TTFT91ms（冷读TTFT914ms、wall15.7→4.4 s）；xhigh c8 warm 524 agg、cached130029、TTFT57ms（冷→热 wall13.0→5.1 s）。
- holdout（14条真实会话，未参与选参）：high c1 decode296/290、c8 260 agg、prompt143217、cached25511；xhigh c1 decode276/239、c8 275 agg、prompt168736；全 10/10 成功；c8 中跨任务复用同会话前缀，最大单 prompt 27K <32K。真实轨迹中 tool_calls 出现（finish=tool_calls 或文本中）。

**Swift 长生成 / 多轮增长 / 共享前缀（生产采样）**
- `p4_sw_longgen_*`（4条 code/research，max4096，自然 stop）：off gen2446、wall7.2 s、339 agg；high gen9495（reasoning5188）、wall28.3 s、335 agg；xhigh gen11010（reasoning7467）、wall33.8 s、325 agg。全部 `finish=stop`，单请求最长3929 token；Thinking On 单请求完成时间约为 Off 的2.5–4.7×，聚合吞吐保持在325–339。
- `p4_sw_multiturn_high`（4条 L3 轨迹，连续4轮 followup，c4）：round0 cold prompt52052、cached0、wall8.4 s、agg270；round1/2/3 cached各52036，新 prompt 851/681/786，wall4.9/7.6/7.3 s，agg392/280/474，TTFT94/150/148 ms；KV 随每轮 answer 增长持续保留在 98K RAM cache，无错误。
- `p4_sw_sharedsys_high`（共享 27.5K system prompt，8条不同问题，thinking high，max512）：c8 fresh cached **192416 = 7×27488**，新 prompt27820，wall9.23 s、425 agg、TTFT118ms、reason2048；跨会话公共 system 前缀在 Reasoning 下仍复用。
- `p4_sw_partial_high`（分支替换最后一条 user，其余历史相同）：base/branch 均 cached0：该分支在最后 user 前没有可用的 assistant-turn checkpoint（且 l3 历史以 user 结束），说明原生缓存按 system 根/assistant 轮边界，非任意 token 前缀；部分命中通过热续聊（cached129937/new1534）与共享 system 前缀实现。

**Swift 机制复核（temp0 受控，`p4_sw_t0_*`，c1=2/c8=8 + warm；与生产采样趋势一致）**
| 配置 | c1 decode 中位 / tok/dec_ms | c8 冷 wall / agg / tok/dec_ms | c8 warm wall / agg / cached |
|---|---:|---:|---:|
| 默认 DFlash2（MR8） | 324 / 324 | 16.4 s / 183 / 53.4 | 3.3 s / 482 / 129871 |
| `--spec 0` | 200 / 205 | 16.4 s / 137 / 41.7 | 4.0 s / 371 / 129874 |
| `--spec 4` | 307 / 312 | 15.9 s / 135 / 60.8 | 3.9 s / 481 / 129868 |
| `--kv int8` | 316 / 316 | 16.2 s / 191 / 62.2 | 3.6 s / 416 / 128699 |

- Draft 在 Reasoning 下继续明显正收益（单流 decode/每 token 速率约 +58%，c8 冷 +28%；accept 0.54–0.61，低于结构化输出0.9）；spec8 默认与 spec4 接近，不重开调参。
- nvfp4 vs int8：decode 速率/预填相当，nvfp4 在 warm 与显存占用上不差，保留 nvfp4。
- **MR 同口径（`p4_sw_t0_mr{1,2,4,8}`，cold c8 / warm c8）**：MR1 cold agg145、warm222、warm wall10.5 s；MR2 172 / 315 / 5.7 s；MR4 165 / 297 / 6.2 s；**MR8 183 / 482 / 3.3 s**。MR8 冷读聚合最高、热轮大幅最高；与最佳静态相比无显著提升空间，保留静态 MR8，不做动态批调度改造。
- 生产采样下 `p4_sw_l3p_high_{spec0,spec4,int8,mr1,2,4}` 也给出相同的正/负方向（随机长度导致聚合波动，不作为参数选择证据）。

**Swift Prefill 边界（`p4_sw_prefill`，cold，max_tokens8）**：3,750 / 9,236 / 18,458 / 27,590 prompt token 的 `prompt_ms`=251 / 452 / 825 / 1205 ms，即 **14.9K / 20.4K / 22.4K / 22.9K tok/s**；`basalt-bench pp16384`=17.4K。服务路径在 ≥9K token 时达到/超过微基准，小 prompt 低是 chunk 几何；未发现显著且低成本的额外预填开销，无改动。

**DeepSeek 稳定性根因与修复（`p4_ds_reason_*`）**
- 原最终配置（`resident-budget-gib 104` + 默认 `ram-reserve-mib 2048` + `spec 0`）：thinking high/max 在 c1 成功（wall62.7/67.5 s），但 c8 全部 **8/8 HTTP 500**：`RAM critical/low: free 687–1940 MiB; other programs took 6247–10907 MiB since the engine was ready`（`p4_ds_reason_high`、`p4_ds_reason_max`；rb100+2048 也 7/8失败 `p4_ds_reason_high_rb100`）。这是 Windows `GlobalMemoryStatusEx` 将 19–23 GiB SSD 专家文件缓存计为不可用 + 运行期宿主分配使可用内存跌破 guard；降低 resident-budget 并不解决（SSD 读越多文件缓存越多；100 比 104 反而 other 更高）。
- 修复：**DeepSeek 保留 `resident-budget-gib 104`，将 `--ram-reserve-mib` 由 2048 降到 512**（缓存可回收；实际物理内存仍有约12GB由 OS 管理）。相同生产采样 compact 矩阵 c1/c8：off/high/max 全部 **12/12、0 errors**（`p4_ds_reason_{off,high,max}_spec0_r512`；`p4_ds_reason_high_rb104_r512` 等）；engine free 在 ~500–600MiB波动但不再杀请求。最终配置采用该组合。
- **DeepSeek Reasoning 矩阵（最终 spec0 + reserve512，recommended temp1/top_p1.0；`p4_ds_reason_*_spec0_r512`，compact code/tool/research/math，c1=2、c8=8）**
| 模式 | c1 wall / gen / reason / answer / agg / decmed | c8 wall / gen / reason / answer / agg / decmed |
|---|---:|---:|
| off | 59.6 s / 1619 / 0 / 1619 / 27.2 / 31.85 | 92.6 s / 2784 / 0 / 2784 / 30.1 / 6.10 |
| high | 65.1 s / 1760 / 1028 / 732 / 27.0 / 30.95 | 119.5 s / 3620 / 2064 / 1556 / 30.3 / 4.65 |
| max | 72.5 s / 2048 / 1028 / 1020 / 28.2 / 31.75 | 124.8 s / 3895 / 2064 / 1831 / 31.2 / 4.35 |

- DeepSeek 吞吐由 CPU/RAM 专家读取决定，c1/c8 聚合均 ~30 tok/s，Thinking On 增加 token 量与时间近似线性；reasoning 占 high/max 约57%（2064/3620、2064/3895），accept 在 spec6 时0.74–0.91，但 spec0 整机 c8 更快。
- **Draft 复核**：相同 high 配置下，默认 spec6（`p4_ds_reason_high_rb104_r512`）c8 wall169.5 s、agg21.9、decode3.25；spec0（`p4_ds_reason_high_spec0_r512`）c8 wall119.5 s、agg30.3、decode4.65；c1 几乎相同（65.1 vs66.8 s）。Reasoning 负载下 DeepSeek 关闭 Draft 仍明显更快，保留 `spec 0`。
- 真实 L3 轨迹（`p4_ds_l3_{high,max}`，2条真实会话，c2，2轮）：high round0 wall53.8 s、prompt18371、TTFT17.1 s、gen776/reason423；round1 cached18369、new prompt287、TTFT1.13 s、wall28.7 s、agg28.8；max round0 53.2 s、round1 cached18369、TTFT1.10 s、wall22.5 s、agg29.4；出现真实 `finish=tool_calls`，0 errors。长生成 `p4_ds_longgen_max` 单条 max2048：gen2048（reason1538）、wall64.0 s、decode33.7、32.0 agg（`finish=length`）。

**DeepSeek 缓存生命周期（conversation-cache-mib=0 + disk 32GiB，最终 spec0/reserve512/rb104）**
| 场景 | round0 wall / cached | round1 wall / cached / hit | disk written/files | disk restored / evicted / refused | TTFT med r0→r1 |
|---|---:|---:|---:|---:|---:|
| 16×~8.5K（`p4_ds_cache16`） | 186.0 s / 0 | 24.5 s / 138593 / 99.47% | 16 / 16 | 15 / 0 / 0 | 11701→824 ms |
| 32×~8.5K（`p4_ds_cache32`） | 397.7 s / 0 | 49.0 s / 277186 / 99.45% | 32 / 32 | 32 / 0 / 0 | 12550→817 ms |
| 16×~6K（`p4_ds_cache16_6k_def`） | 332.8 s / 0 | 23.5 s / 96580 / 99.21% | 16 / 16 | 16 / 0 / 0 | 22227→793 ms |

- RAM cache=0 时：8个槽保留最近会话，其余离开槽位的会话按内容写盘（`disk_files`/`disk_written`）；下轮同 session 续聊全部从磁盘+槽恢复（99.2–99.5% token 命中），16/32 全部0错误、0 refused、0 evicted。无磁盘缓存时 round2 只能重算（round0 即基线；未重启额外 no-disk 对照，因时间取消）。
- 阈值：文档称大多数模型 floor 8192，但 DeepSeek 实测 **6K token 会话已被写入磁盘并恢复**（16/16 files），说明 DeepSeek 模型 floor 低于 ~6037；`--conversation-cache-disk-min-tokens` 可显式覆盖：若希望短会话不落盘、把阈值抬到8192即可；若希望中等会话可缓存，保留默认或设更低。旧的“6K 不足以落盘”推断不适用于 DeepSeek；准确 floor 未逐 token 二分（源文档未给 DeepSeek 专项数值）。
- **100 条独立长会话**：见下方运行结果；**Swift 1000 条**：见下方。
- **Swift 1000 条独立长请求（`p4_sw_long1000`，一次性洪峰，concurrency=500，32K 内）**：1000/1000 成功、0 errors；总 prompt token **8,333,745**（每条 8,266–8,399 token）；总墙钟 **620.6 s**（服务端 prompt 吞吐约 13.4K tok/s，含排队/缓存淘汰；聚合生成 32,000 token=51.6 tok/s，decode 中位19.9）；client wall 中位166.5 s、p95 535.3 s、max620.5 s（队列等待中位165.3 s），prompt read TTFT 中位0.435 s；Draft 接受率0.574。缓存：conversation parked峰值543/103.96 GB，evictions277，refused0；disk 写448次/56.14 GB、disk_files 274/34.34 GB（顶满32 GiB预算）、disk_evicted174、disk_dropped0、disk_refused_*=0；无丢失/失败。说明一次性洪峰按排队消化、磁盘与 RAM 缓存按LRU淘汰且无请求因饱和失败。
- **DeepSeek 100 条独立长会话**：100/100 成功、0 errors（最终 spec0/reserve512/rb104）；round0 冷读墙钟 **1294.1 s**（866,179 prompt token；TTFT中位12.99 s；queue中位640 ms；client wall中位661 s/p95 1236 s），disk_files 92、disk_written 91/1.00 GB；round1 墙钟 **149.3 s**、cached **866,079/866,179=99.45%**、new prompt 4800、TTFT中位805 ms、client wall中位85 s/p95 143 s、agg21.4 tok/s；disk_files100（1.10 GB）、disk_restored100、disk_read_bytes1.09 GB、disk_evicted0、refused0/dropped0。说明100条独立长会话在8槽+32GiB磁盘层下全部可排队恢复，无HTTP500/缓存丢失。

**最终配置变化与停止标准**：Phase IV 唯一必要配置变更是 DeepSeek 增加 `ram-reserve-mib: 512`（保留 rb104/spec0/disk32768/ram-cache0）；其余保留 Phase III 最终配置。结论：Swift Draft、KV nvfp4、MR8 在真实 Reasoning/长生成/热续聊/共享前缀/极压上均泛化；DeepSeek spec0、rb104+reserve512 稳定；Swift prefill 无显著可消除差距；自适应调度/参数细调剩余收益已落入个位数百分比且会牺牲热轮/可靠性，研究关闭。剩余限制：DeepSeek 1000 条长上下文未跑（需数小时，100条已跑）；精确磁盘 floor 未二分；L3 真实会话来自少量 Pi 会话；未做 C++ 引擎改造。

### B.5 作废与未决

**作废**（不再引用）：`d_fn_int8_s32`（跑挂无 rows）、`d_fn_seq16_ramonly_probe`（端口冲突连错实例）、
`d_fn_wide32_int8_gap`（gap 未接在第二波之后）、`p_int8_s1` 与 `p_int8_s8_r2000` 与 `ds_ctx256k_s32`（未到 READY）、
早期"递增 N"的 p8/p16 冷读数、DeepSeek 的 `--prefill` 尝试（参数不被接受）。

另作废 `d_fn_roll100w8_park60g`（rows 为空），不能推断客户端 8 路和 16 路的差距。
