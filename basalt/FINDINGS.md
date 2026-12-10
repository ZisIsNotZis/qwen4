# Basalt 实测

### Win11 桌面 RTX 5080：32 槽与 1M

桌面原生 Basalt `c696074aa1` 起初在 Windows 加载器报 `0xC0000135`。按 PE 导入表补入 NVIDIA cuBLAS 13 的两个 DLL，并在项目目录内安装 Python 和锁定依赖后，引擎和 HTTP 服务均可启动。模型工件为桌面 `qwen4_35b_a3b`，引擎识别为 NVFP4。

| 启动形态 | 最后一次 `elastic_kv_ceiling` | 结果 |
|---|---:|---|
| 8 槽、64K、int8 | 524288 | [启动 JSON](results/win11_s8_ctx65536_int8.json) |
| 32 槽、1M、int8 | 905728 | [启动 JSON](results/win11_s32_ctx1048576_int8.json) |
| 32 槽、1M、q4_0 | 1505536 | [启动 JSON](results/win11_s32_ctx1048576_q4_0.json) |

三组都到达 `READY`。32 槽 int8 虽宣告单请求上限 1M，但共享池小于一条满长请求，也小于 32 条独立 32K 历史的总需求。q4_0 的启动容量可覆盖其中任一形态，运行中随其他显存分配变化。增长的 KV 会借用 GPU 专家缓存，容量天花板由此高于能维持高吞吐的容量。使用 [win11-capacity.ps1](experiments/win11-capacity.ps1) 复现，三个配置的参数见各 JSON。

32 槽、1M、q4_0 使用相同实例依次发 1 / 8 / 32 条独立的约 32K 历史，各做冷读与续聊两轮。结果来自 [HTTP JSON](results/win11_agent_s32_ctx1048576_q4_0.json) 的 `scenarios[].wall`、`.agg_tps`、`.reqs[].timings`、`.console_done`。已有启动读盘和三条短请求预热，此轮未另行顺读整个工件。各场景首轮 `cache_n=0`。

| 同时到达请求 | 冷轮墙钟 | 续聊墙钟 | 续聊聚合 tok/s | 续聊每流 decode 中位数 tok/s |
|---:|---:|---:|---:|---:|
| 1 | 2.95 s | 0.44 s | 287.78 | 329.5 |
| 8 | 21.68 s | 3.47 s | 294.95 | 63.7 |
| 32 | 87.97 s | 17.48 s | 234.33 | 8.25 |

32 路冷读的服务端 TTFT 范围为 2.8–87.5 s。续聊 32 条全有长前缀命中，专家命中率为 47.6%，8 路续聊的中位数为 92.4%。两组用了相同的 32 槽启动形态，差异发生在实际活跃负载和历史驻留上。32 路可作为请求到达与会话保留容量，常态活跃并发应低于该值。复现用 `runtime\python.exe win11-agent.py prompts.json --slots 32 --context 1048576 --kv q4_0`。

同配置独立启动、顺读工件后，请求 1048400 个冷前缀 token，生成 16 token，墙钟 104.52 s。KV 扩张向专家缓存借出 7104 MiB，GPU 专家槽由 6515 降到 2276。见 [近 1M JSON](results/win11_agent_s32_ctx1048576_q4_0_long.json) 的 `scenarios[0].usage`、`.wall`、`.console_done` 和 `.console_kv_growth`。复现给上述命令追加 `--long-only --warm-pack`。接近 1M 的单请求已跑通，与多路并发混跑的尾延迟尚未实测。

日用形态独立启动后顺读工件，各测同一套 1 路、8 路两轮输入。8 槽 int8 / 64K 的 8 路冷读、续聊墙钟分别为 17.25 s、2.52 s。8 槽 q4_0 / 1M 报 1530880 格，8 路同场景为 21.96 s、2.32 s。两种配置分别用于优先冷读和保留 1M 上限，续聊差值仅单次观测。复现给脚本传 `--slots 8 --counts 1 8 --warm-pack`，另按 [int8 JSON](results/win11_agent_s8_ctx65536_int8.json) 或 [q4_0 JSON](results/win11_agent_s8_ctx1048576_q4_0.json) 的 `flags` 选择上下文与 KV 格式。

### v0.7.2 更新回归

测试二进制由 `36ce9ad` 构建；工作树 `3a05eb2` 只多两份社区结果。`results/refresh072_typical.json`：独立启动后 `conv8` 热轮 8.98 s / 113.99 tok/s，命中 192916，重读 64619 token；`refresh072_dflash2.json` 按 `c1_short,conv8,conv8_64k` 顺序热 32K 也有缺失，但热 64K 命中 513292、整批 219.99 tok/s（单次、同实例后测，不作跨版胜负）。将 checkpoint 池单独提高到 1536 MiB（`refresh072_cp1536.json`），32K 热轮反而只命中 96455，17.12 s；**不改默认 1024，不推断池越大越差**。两种预算均有重读，不能拿热轮墙钟落差当纯 decode 回退。复现用本页扩展复核命令、`--drafter dflash2` 和 `--scen conv8`；池大小以 JSON 的 flags 为准。DMTP 在现有 pack 启动报 `has no dmtp section`，未测其性能。

`results/vision_agent8_v072.json` 同下述视觉脚本，三轮为 37.38 / 2.15 / 4.55 s，旧前缀最低命中量不变；两版媒体计时没有一致改善，不能归因于 embedding 复用补丁。

### Vision：dynamic

**典型长会话**：同启动方式，用 `vision_probe.py 18084 8 results/vision_agent8.json --agent`。八条约 32K 历史，各带一图建会话、仅续文字、追加新图，整批墙钟分别 44.13 / 2.56 / 4.64 s（444 / 399 / 367 输出 token）；两轮续聊仍保留约 32.6K/流的旧前缀，见 JSON 的 `usage.prompt_tokens_details`。一次观测，不用于判定纯 decode 排名。

`PORT=18084 EXTRA='--vision dynamic' ./start.sh` 配合 `../tools/vision_probe.py`。`results/vision8_clean.json`：8 张不同 768×768 图首批 30.90 s / 367 输出 token，原样重放 2.45 s / 352。`logs/vision8_clean.log` 中重放既有零前缀命中也有约 600 token 命中；重放 media 计时显著短，不能把整批差异都归给 Vision 编码。早先的 `vision8_dynamic` 是内存竞争下 SSD 专家路径超时，不作为性能对照。

### 扩展复核：8 路长历史与配置上限

`results/edge64_b_{default,paired}.json` 的 `conv8_64k` 用八条不同历史和真实两轮 messages。首轮冷读墙钟 47.19 / 49.41 s；第二轮均命中 513292 token，只读入 319 token，整批墙钟生成吞吐 118.06 / 122.79 tok/s。各运行 64K 第二轮均完整生成 1024 token。`paired` 随后测 `conv8`，尽管第一轮 `cached_tokens=0`，其第二轮只有 100.07 tok/s；独立启动的 `edge_ctx65536_b.json` 同场景为 274.91 tok/s（实际生成量见 `rows[].reqs[].gen_n`，可提前 EOS）。不能把两者之差归因于长度，场景先后不是等价状态。

同 flags 仅将 `--max-context` 改成 131072、保留 8 槽：`results/edge_ctx131072_b.json` 无有效场景，`logs/edge_ctx131072_b.log` 在首请求加载时 `copy to device 0: out of memory`。不是可用的宽上限配置，也不能据此断定原因是 KV 或排除其他放置方案。单槽长上下文已测见下文。复现：`./bench.py --label LABEL --flags '--kv int8 --max-context CTX --max-running 8 --prefill 8192 --checkpoint-pool-mib 1024 --ram-reserve-mib 4096 --vram-reserve-mib 400' --scen SCEN`，`SCEN` 分别为 `conv8_64k`、`conv8_64k,conv8`、`conv8`、`conv8,c1_128k`；按 JSON 对应的 CTX，每组独立启动，外层限时。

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
- 结论：**保持默认关闭**。收益与代价抵消，而它引入两个参数和一条 RAM 压力路径。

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
5. `--kv` 的其他值（`q4_0`、`k8v5`、`fp16`）未测；`k8v5` 需要 `kv-resident` 之外的路径，收益方向同 §5.3。
6. `--spec` 已扫 4/8/12/16（§3.1）；`--suffix-draft` 宽度与 `--relaxed-drafting` 未测。
7. `--expert-profile-save`（跨重启学习放置）、`--vram-elastic`、`--conversation-cache-disk-mib` 未测。
8. 单次运行；同配置 `c1_short` 见过 227–236 tok/s（跨 run 10–15 %），`c8_64k_x` 见过 45.5–46.9 s。
9. **>128K 与 >16 槽未测**：引擎给出 `--max-context` 到 1,048,576、`--max-running` 到 64，本机只验证了
   1×128K、8×64K、16×32K。8×131072 的一次失败见 §5.8（环节未定位）。
10. `--mtp-window`（默认 32768）与 `--drafter mtp` 在 >32K 上下文上的取舍未测；DFlash2 不受它影响。
