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
| 机器 | Win11 IoT LTSC，Ryzen 9 9950X3D（win11_audit_dec14.cpu），**125.3 GB RAM**，RTX 5080 桌面 16 GB / 360 W，D: 剩 419 GB |
| 引擎 | **0.7.2**（`D:\basalt\bin\basalt.exe`；桌面原生构建，需 cuBLAS 13 两个 DLL） |
| Qwen4-35B-A3B | `Qwen4-35B-A3B-NVFP4.basalt` 32.02 GiB；专家 VRAM 13.2 + RAM 6.4 GiB |
| Qwen3.8-Flash-Next | `Qwen3.8-FN-UD-IQ1_S.basalt` 65.57 GiB；48 层（36 GDN / 12 QSA）、512 专家 top-10；maxContext **262144**；专家全驻留（RAM 22.5 + VRAM 13.1 GiB，盘上 0）；启动 24.7 s |
| DeepSeek-V4.1-Flash | `DeepSeek-V4.1-Flash-1017-UD-IQ1_M.basalt` 242.12 GiB；40 层、384 专家 top-6+1、128 窗口、top-512 indexer、Engram；maxContext **1048576**；装不进内存（盘上专家 19.6–53.6 GiB，取决于 `--ram-reserve-mib`）；启动 45–67 s |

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

### B.3 DeepSeek-V4.1-Flash

- `d_ds_fp8_s32` 的 32 槽默认计划首个长请求失败，桌面 p2/results/ds_fp8_s32/server.log 有 RAM low。
  `d_ds_fp8_s8_r8g` 同时减少槽数并显式留出 8192 MiB 后可用。两项变化无法分离因果。
  后者的 p1 墙钟 34.84 s，hot1 原样重复 4.41 s、复用 32482 token。short8 墙钟聚合 20.67 tok/s。
- `hot_ds8`，使用相同启动参数，启动时仍有 25 GiB 专家在 SSD，放置依可用 RAM 浮动。
  前两行 probe4x4x1，四个独立约 32K，固定 session_id，每次只生成一个 token。
  修改最后一段用户消息中的编号后，第二轮与首轮一样 cache_n 全零，墙钟 81.57 / 84.98 s（第二轮 / 首轮）。
  不能以原样重放估计前缀被修改的成本。后续场景由操作者主动中止，连接错误不计入故障。
  未证明 8 路饱和，也未验证 100 个会话可热恢复。

### B.4 由本节导出的配置

Qwen4 采用 [桌面计划任务](README.md#win11-桌面) 的 8 槽 q4_0、1M context、70 GiB 会话缓存上限、20 GiB 可用内存下限。
保留 1M 单条能力是选择 q4_0 的理由。int8 的 32 槽启动容量低于单条满长，未做两种格式同配置 100 会话对照。
客户端可提交更多会话，无需为排队或等工具的每条会话保留执行槽。

```powershell
# Qwen3.8-Flash-Next：100 个热会话的候选，8 个执行槽
bin\basalt.exe serve D:\Qwen3.8-FN-UD-IQ1_S.basalt --python runtime\python.exe `
  --max-running 8 --max-context 262144 --kv int8 --prefill 8192 --checkpoint-pool-mib 1024 `
  --conversation-cache-mib 61440 --conversation-cache-slots 128 `
  --conversation-cache-disk-mib 12288 --conversation-cache-min-free-mib 8192

# DeepSeek-V4.1-Flash：8 槽，长上下文容量未验证
bin\basalt.exe serve D:\DeepSeek-V4.1-Flash-1017-UD-IQ1_M.basalt --python runtime\python.exe `
  --max-running 8 --max-context 1048576 --kv fp8 --checkpoint-pool-mib 1024 --ram-reserve-mib 8192
```

Qwen3.8 保留已验证过大规模轮转的组合。DeepSeek 的 fp8 和 RAM 余量沿用已成功的起点，单条 1M 是配置上限。不要向 DeepSeek 传 --prefill。
预算是上限，给不同工件留出的会话空间需扣除实际专家占用，不能把 Flash-Next 预算直接套到 DeepSeek。

### B.5 作废与未决

**作废**（不再引用）：`d_fn_int8_s32`（跑挂无 rows）、`d_fn_seq16_ramonly_probe`（端口冲突连错实例）、
`d_fn_wide32_int8_gap`（gap 未接在第二波之后）、`p_int8_s1` 与 `p_int8_s8_r2000` 与 `ds_ctx256k_s32`（未到 READY）、
早期"递增 N"的 p8/p16 冷读数、DeepSeek 的 `--prefill` 尝试（参数不被接受）。

另作废 `d_fn_roll100w8_park60g`（rows 为空），不能推断客户端 8 路和 16 路的差距。
