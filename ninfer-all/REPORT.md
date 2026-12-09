# NInfer：本赛道唯一的性能事实来源

### 更新回归：9b965cc

旧 warm8 命令不改 flags，label `warm8_n_9b965cc`：`results/warm8_n_9b965cc.json` 的热轮命中 257215 token，墙钟 5.26 s，整批 194.77 tok/s。在历史匹配对照区间内，host + MTP 的本地收益未分辨。

### Vision：IQ1_S overlay

**典型长会话**：用下述启动命令与 `vision_probe.py 18085 8 results/LABEL.json --model qwen4-35b-a3b --agent`。`vision_agent8.json`、`vision_agent8_overlay.json` 两次 overlay 的整批墙钟（建会话 / 仅续文字 / 追加新图）为 66.30 / 2.94 / 5.78 s 和 60.16 / 3.02 / 5.83 s；`vision_agent8_resident.json` 只换 `--vision-residency resident` 得 62.10 / 3.09 / 6.20 s。第二轮每请求至少命中 32604 token，第三轮至少 32630。未观察到 resident 的墙钟收益；保留已验证的 overlay。不是等输出长度的纯 decode 或塔编码对照。启动、容量和轮次日志为同名 `logs/*.log`。

本地 IQ1_S 工件含视觉塔。`PORT=18085 ./start.sh --vision --vision-residency overlay --vision-max-merged 1024`，设备工作窗口见 `logs/vision8_retry.log`（181 MiB）。运行 `../tools/vision_probe.py`（用 `~/.venv/bin/python`，模型名 `qwen4-35b-a3b`）。`results/vision8_retry.json`：8 张不同 768×768 图片首批 5.35 s / 407 输出 token，同图重放 2.06 s / 416。随后同实例 8 槽提交 16 请求（`--offset 16`），`results/vision16_queue.json`：新图 9.81 s / 795，重放 9.27 s / 803；重放日志仍有多个零前缀命中。此为到达压力而非 16 槽测试；未隔离首次调用成本、编码缓存与前缀缓存。

### 扩展复核：IQ1_S 8 路长历史

`results/edge64_n_{default,paired}.json` 的 `conv8_64k` 首轮冷读墙钟 128.87 / 122.90 s；真实 messages 续聊均命中 513292 token，只新增处理 310 token，整批生成吞吐 178.11 / 193.29 tok/s（各生成 1024 token）。`paired` 随后的 `conv8` 热续聊为 200.82 tok/s。复现：在本目录使用 `../SELECT.md` 的 warm8 Ninfer 命令，保持模型和 flags，改 label 与 `--scen conv8_64k` 或 `--scen conv8_64k,conv8`，外层限时。这里只验证了两轮和这套工件/预算，不代表满池后长期无淘汰。

> **本文回答**：NInfer `ninfer-serve` 在本机各量化档上的包络、推荐配置、每个 flag 的依据、被否决的方向。
> **本文不回答**：资源方程与系数（`../MODEL.md` §2）、质量数字（`../QUALITY.md`）、跨引擎选型（`../SELECT.md`）。
> **读法**：§1 推荐配置与包络 → §6 各档前沿（含 GSQ 与投机对照）→ §9 墓碑。

硬件：RTX 5080 Laptop 16 GB（175 W）、WSL2、26–27 GB RAM + 8 GB swap、24 核。
引擎：NInfer `ninfer-serve` 2026-12-06.7（`3c96c35`）。脚本：`bench.py` / `sweep.py` / `ctx_test.py` / `experiments/`。

> **先读这一行**：所有数字都是**单次运行**，同一 flags 跨 run 的离散是 **20–40%**（§2）。
> 只有大于 40% 的差异才当结论；其余写成"未分辨"。每组数字后面都标了 `results/<label>.json`。

---

## 0. 证据分级

| 标记 | 含义 |
|---|---|
| **A** | 同一协议下的对照（同一晚、清缓存、只改一个变量），差异 > 40%，或引擎直接拒绝/报错 |
| **B** | 有 `results/*.json`，但跨 run 单点，差异 20–40% |
| **C** | 单次运行、无对照，只能说明"没坏" |
| **未测** | 没跑过。外推一律标"未测" |

---

## 1. 推荐配置与实测包络

本节只写 NInfer + IQ1_S 这一档。跨引擎怎么选见 [`../SELECT.md`](../SELECT.md)（Basalt 在同场景快约 3 倍），
容量判据的方程见 [`../MODEL.md`](../MODEL.md) §2.2。

这条赛道的价值不是"最快"，而是：**质量可用发布方 agent 基准指认**、**容量判据不依赖主机 pin**、
**有跨槽前缀共享**，以及它把 17 GiB 档也跑通了。

`start.sh` 默认（`UD-IQ1_S`，8 lane × 64K）：

```
--expert-residency disk --host-cache-mib 512 --max-context 65536 --max-concurrency 8
--kv-capacity 524288 --kv-dtype rk8v4 --kv-resident 8192 --prefill-chunk 4096
--fast-prefill-kernel --spec mtp --draft-tokens 2
```

（`--adaptive-mtp` 已于 §6.3 移除：它在 `--draft-tokens 2` 下每轮只能验证 `3..2` 个草稿，
不可能自适应，实测与固定 2 无差异。）

| 场景 | wall | 聚合 | 每流 decode | TTFT | 冷启动 | label |
|---|---:|---:|---|---:|---|---|
| 1 流，535 tok，生成 256 | 2.8 s | 91 | **124** | 0.6 s | 是 | `H_512` |
| 1 流 32K | 10.4 s | 12 | **120** | 10.4 s（prefill 3096 t/s）| 是 | `H_512` |
| 8 流短 | 9.8 s | **209** | 30–32 | 1.2 s | 是 | `H_512` |
| 8 流 32K（池 262144）| 88.6 s | 11.6 | 44–112 | 24–63 s | 是 | `R_iq1` |
| **8 流 64K 全冷（8 条互不相同）** | **170.2 s** | 3.0 | 26–113 | 21–163 s | 是（512276 tok）| `K_iq1` |
| 4 流 60K | 73.9 s | 3.5 | 96/99/88/105 | 22–68 s | 是 | `C8_64k` |
| 1 流 128K（`LANES=1 CTX=131072`）| 40.1 s | 1.6 | 88 | 39.3 s | 是 | `L128` |
| 会话恢复（32K 后再问）| 21.2 s 两轮 | — | 103 / **113** | — / 0.1 s | cached 32022 | `RE_hc512` |
| 续写 | **1.44 s** | 67 | 101 / 104 | — | 63510 命中 | `RE_hc512` |
| 共享前缀 4 路（30K 公共）| 12.7 s | 40 | 46–55 | — | **3/4 命中**（各 29440）| `RE_hc512` |

同一套 flags 的**同日规范复测**（`FIN_iq1s`，与 Basalt 的规范数字同一晚、同机、冷启动）：

| 场景 | wall | 聚合 | 每流 decode | prefill 聚合 | label |
|---|---:|---:|---|---:|---|
| 8 流 64K 全冷 | 143.4 s | 3.6 | 26–113 | **3572** | `FIN_iq1s` |
| 1 流短 | 2.50 s | 102 | **113.5** | 214 | `FIN_iq1s` |
| 8 流短 | 9.83 s | **208.3** | 29.5–31.9 | 381 | `FIN_iq1s`（528 tok 命中：`SHORT[0]` 被前一行读过）|
| 16 流短 | 19.16 s | 205.7 | 26.5–37.3 | 226 | `FIN_iq1s`（4222 tok 命中：含上面 8 条）|
| 1 流 32K | 9.54 s | 13.4 | **122.5** | 3359 | `FIN_iq1s` |
| 8 流 32K | 77.2 s | 13.3 | 33–114 | 3321 | `FIN_iq1s` |

跨 run 的离散（20–40 %）见 §2；上表与上方历史表同档同 flags，取哪个都行，但**不要混着引用**。

口径：**聚合** = `Σ生成token / wall`（含 prefill 与排队）；**每流 decode** = 服务端
`timings.predicted_per_second`（不含排队）。短场景里两者差 3–5 倍是正常的。

---

## 2. 方法（它现在还支撑不了什么）

1. **清缓存协议**（2026-12-07 起）：`experiments/evict.py` 用 `POSIX_FADV_DONTNEED` 把
   其它工件的页缓存丢掉 → `cat` 目标工件与 n-gram 表 → 起服务 → 3×128 预热 → 跑场景。
   不清缓存时，**上一个工件留在 RAM 里的 20 GB 会让本次结果整体慢 2–3 倍**——这是本报告
   早期版本最大的系统性错误（详见 §9）。
2. **场景切片有重叠**（旧缺陷，已修）：`c2_32k`/`c4_32k` 共用 `LONG[3]`，`c4_32k`/`c8_32k`
   共用 `LONG[7]`，`c4_short` 定义两次，`long64[]` 只有 3 条。现在 `c8_64k_x` 用 8 条互不
   相同的 64K 提示（`LONG[0]+LONG[1]`, …）专测满容量。看 `cache_n` 判断是否命中。
3. **噪声**：同 flags 跨 run 的 wall 离散 20–40%（8×32K：68.7 vs 97.5 s）。所以本报告用
   "同协议对照"来取得 A 级结论，跨 run 的差异一律降级。
4. 质量不在本地测量（`ninfer-perplexity` 在本 build 崩溃：`bad optional access`），只用
   发布方公布的 WikiText-2 PPL。
5. 请求体没有 `ignore_eos`（温度 0，`enable_thinking=false`）。

---

## 3. 结论

### 3.1 唯一的大杠杆：主机侧 pinned 预算（A）
`--host-cache-mib` 是**启动时就用掉**的 pinned RAM 上限（引擎自己的日志：`context cache |
host images N MiB`）。同一套 flags、同一协议、只改这个数（`results/H_512/1024/2048.json`）：

| host-cache | 1 流短 | 1 流 32K prefill | 1 流 32K decode | 8 流短聚合 |
|---|---:|---:|---:|---:|
| **512** | **124.2** | **3096** | **120.2** | **208.7** |
| 1024 | 93.5 | 2529 | 120.6 | 188.3 |
| 2048 | 86.1 | 1952 | 115.8 | 178.2 |

**512 全面胜出（+17%…+59%）**，而会话复用一点没变差（`RE_hc512`：resume 113 tok/s、
extend wall 1.44 s、shared4 3/4 命中）。原因很直接：这台机器 RAM 26 GB，而
**host KV 本身固定占 4488 MiB**（`sparse-attention KV in pinned host memory (4488 MiB)`，
由 pool=524288 决定，和 `--host-cache-mib` 无关），加上 10.10 GiB 工件 + 10.73 GiB n-gram 表：
2048 时 pinned 合计 6.5 GB → 20.8+6.5 = 27.3 GB **超过物理内存**，内核在每个 prefill 里
从盘上补 2.6 GiB（实测 `DW_iq1 pass1`：2626 MiB / 29 s），prefill 从 3096 掉到 ~1000。
512 时 25.3 GB，装得下。

### 3.2 n-gram 表是第二大项，`--ngram-io direct` 能把它从页缓存里摘出去（A/B）
表 10.73 GiB，每 token 只读 16 行（≈1.2 KB）。默认走页缓存 → 和工件抢 RAM。
`--ngram-io direct`（O_DIRECT）把它挪出页缓存：对 17/20 GiB 工件，32K prefill 从
524–806 提到 1222–1644 t/s；对小工件没好处（会多付 O_DIRECT 的固定开销，1 流短 124 → 38）。
`--ngram-residency ram-hot` 需要 profile 文件（`--ngram-hot-profile`，由 `ninfer-ngram-profile`
生成），未测。

### 3.3 专家驻留：不是 SSD，是显存里的专家缓存（B）
`--expert-residency disk` 走带缓存的 `pread`（`src/core/expert_delivery.cu:615`），命中时
SSD 不参与；本次 `DW_iq1` 对照里，页缓存装得下时一次 32K prefill 只从盘读 16 MiB，
装不下时读 2626 MiB 且 prefill 掉 3 倍。真正决定 tok/s 的是 **7.8 GiB 的显存专家缓存**
与"每 token 要碰多少专家字节"的比值：工件越小、并发越低，命中率越高。
`--expert-residency host` 在 WSL2 pin 失败（`cudaMallocHost ... 7553 MiB free`，A）。

### 3.4 KV 4-bit 对 16-bit：真实的大效应（A）
同一 IQ1_S、同一 flags：

| KV | c1_short | c1_32K decode | c1_32K prefill | 8×32K wall | label |
|---|---:|---:|---:|---:|---|
| bf16 | 94.0 | 101.1 | 1936 | 108.0 s | `kv_bf16` |
| int8 | 116.9 | 123.6 | 3245 | 81.6 s | `kv_int8` |
| **rk8v4** | 124 | 120 | 3096 | 88.6 s | `H_512` / `R_iq1` |
| rk4v4 | 123.2 | 127.9 | 3368 | 76.3 s | `kv_rk4v4` |
| nvfp4 | 121.8 | 115.9 | 3450 | 73.5 s | `kv_nvfp4` |

bf16 明确慢 25–35%；int8 慢 5–10%；rk8v4/rk4v4/nvfp4 在噪声内不可分辨。
选 rk8v4 是因为精度最高（文档 −0.08% vs int8）且每 token 仅约 6.9 KB，不是因为更快。

### 3.5 `--expert-residency host`：比 disk 快 20–140%（同工件、同 flags）

AGENTS 里那条"host 在 WSL2 失败"是**误判**：当时是 17 GiB 工件 + 10.7 GiB n-gram 表同时驻留内存，
26 GB 装不下。配 `--ngram-io direct`（表从磁盘读）后，10.1 GiB 与 17 GiB 两个工件都能 host 驻留。

| 场景 | IQ1_S disk | **IQ1_S host** | GSQ IQ3_S disk | **GSQ host** |
|---|---:|---:|---:|---:|
| 1 流短 decode | 129.1 | **203.2** | 66.8 | **159.8** |
| copy1 decode | 154.1 | **248.4** | 61.4 | — |
| 1 流 32K decode | 125.6 | **189–196** | 93.1 | **145.1** |
| 8 路短聚合 | 203.7 | **223.7** | 109.2 | **174.7** |
| 8×32K 墙钟 | **69.40 s** | 78.32 s | 103.58 s | **78.96 s** |
| 8×64K 墙钟 | 134.00 s | **117.65 / 121.01 s** | 185.64 s | **149.13 / 142.30 s** |
| 1 流 64K decode | 未测 | **178.8**（15.88 s） | 未测 | **160.7**（17.32 s） |
| 1 流 128K decode | 88.2（40.08 s，disk） | **165.9**（31.05 s） | 未测 | **143.7**（36.75 s） |

label：`ch4096*`（disk）、`host*`（IQ1_S host）、`gsq_host*`（GSQ host）。**只有 IQ1_S 的 8×32K 略差
（−11 %），其余全部变快，单流 decode 高 50–60 %。** 出货脚本已改 `RESIDENCY=host`。

`--kv-resident`：host 专家下 8192 与 auto(32768) 不可分辨（c1_32k 两次：9.16/8.26 对 9.46/8.07 s，
decode 189/196 对 189/194），所以直接用引擎默认 `auto`，少一个旋钮。

### 3.6 `--prefill-chunk`：文档给的 4096 比我们原先的 2048 快 14–24%

引擎文档写"disk/host 专家用 4096"（默认 1024 是给设备专家的）。我们一直用 2048。补测：

| chunk | 1 流 32K 墙钟 | 1 流 32K prefill | 8×32K 墙钟 | 8×32K prefill | 8×64K 墙钟 | label |
|---|---:|---:|---:|---:|---:|---|
| 2048（原先） | 11.36 s | 2821 | 79.39 s | 3228 | 143.42 s | `ch2048`, `FIN_iq1s` |
| **4096** | **9.17 s** | **3491** | **69.40 s** | **3692** | **134.00 s** | `ch4096`, `ch4096_b` |
| 8192 | 9.18 s | 3490 | 69.93 s | 3665 | — | `ch8192` |

4096 与 8192 不可分辨；取 4096（文档值）。出货脚本已改。

### 3.7 MTP 投机：少流约 2×，高并发是负收益（A/B）
单流 60.7–66.8 → 107.7–126（`iq1` / `H_512`）。8 路短：无投机 170–195 → 带 MTP 195–209。
8×32K：无投机 73.8 s vs MTP 68.7–97.5 s（不可分辨）。`--spec` 与 `>8` 并发在引擎里不共存。

### 3.8 未分辨的开关（C）
- ~~`--adaptive-mtp`~~ **已结案（§6.3）**：早期两次对照互斥，是因为当时固定档与 adaptive 档的
  草稿数不同；`--adaptive-mtp` 每轮验证 `3..--draft-tokens` 个草稿，在出货的 2 草稿下根本不可能
  自适应。固定 2 > 固定 7 > adaptive(3..15)。**出货关闭。**
- **`--prefill-chunk`**：4096 单流 prefill 2628 vs 2260（+16%），8 路 82.3 vs 96.8（−15%）。
  1024 与 2048 不可分辨。保持 2048。
- **`--fast-prefill-kernel`**：文档推荐，隔离效应未测（旧报告"+37%"混淆了 chunk 与 KV）。

### 3.9 容量：能装下，代价是分钟级冷启动（A）
8×64K = 524288 token 恰好装满池。8 条互不相同的 64K 同时冷启：`prompt=512276`、
`cached=0`、wall **170.2 s**、每流 26–113 tok/s、prefill 聚合 3009 t/s（`K_iq1`，hc512）。
prefill 聚合恒定 2.0–3.5K t/s，不随并发增长，所以 N 条同时到达时最后一条的 TTFT ≈ N×单条；
agent 流量是错峰到达的，这才是 64K 的真实用法。4 路 60K 冷启 73.9 s。

**引擎行为（易踩）**：`--kv-capacity` 会被钳到 `max_concurrency × max_context`；请求
262144 而 `--max-context 65536` 时，日志仍打印 `KV 524,288 tokens`。想省显存必须**同时**
降 `--max-context`（或降 `--max-concurrency`）。

### 3.10 8 车道比 16 车道快（A）
同池、无投机短场景：8 车道聚合 **209**（`H_512`）/ 16 车道 **136**（`C16_short_nospec`，
每流 13.6–13.8，非常公平）。原因不是调度而是显存：16×32K 的 per-slot 状态把专家缓存压小。
旧报告的"16 流 203"没有任何落盘证据，已删。


### 3.11 `--expert-residency host`：17.0 GiB 可用，18.3 / 20.2 GiB 在这套 flags 下失败

同一台机器、同一个 flag、只换工件：

| 工件 | 体积 | host 驻留 | 证据 |
|---|---:|---|---|
| UD-IQ1_S | 10.1 GiB | **可用**（本轮 warm8 的对照臂就是它） | `warm8_n1..3` |
| GSQ IQ3_S | 17.0 GiB | **可用**（8 路短 109→175、8×64K 186→149） | `gsq_host`, `gsq_host_full` |
| UD-IQ3_XXS | 18.3 GiB | **不可用**：`cudaMallocHost failed to pin 16 MiB (device has 7595 MiB of 16275 MiB free)` | `hp_UD-IQ3_XXS_host` |
| UD-IQ4_XS | 20.2 GiB | **不可用**：同错，`32 MiB` | `hp_UD-IQ4_XS_host` |

**这两个失败证明的是这两套配置不成立，不是"18 GiB 是通用门槛"**：失败发生在 `cudaMallocHost`
映射进 GPU 地址空间这一步（当时 7.5 GiB 显存空闲），而我们没有扫 `--host-cache-mib`、`--kv-resident`
或更小的 chunk——所以门槛在哪、换参数能否过，都**未确定**。可以确定的只有一条：在当前出货 flags 下，
17.0 GiB 能起、18.3 GiB 与 20.2 GiB 起不来。两个档的 disk 两臂已按同条件重测：

| 场景 | IQ3_XXS disk（本轮） | IQ4_XS disk（本轮） |
|---|---|---|
| 8 路短 | 55.88 s，聚合 36.65，每流 4.9–5.6 | 52.60 s，聚合 38.94，每流 6.0–6.3 |
| 8×32K | 106.60 s，聚合 9.61，每流 13.0–47.7 | 109.35 s，聚合 9.36，每流 13.1–49.8 |

（label：`hp_UD-IQ3_XXS_disk`、`hp_UD-IQ4_XS_disk`。）

---

## 4. 逐 flag 依据

| flag | 值 | 依据（证据级） |
|---|---|---|
| 工件 | UD-IQ1_S 10.10 GiB | 同一协议下 1 流短 124 vs 17 GiB 档 32–57、20 GiB 档 40（A/B）；质量代价见 `../QUALITY.md` §1 |
| `--expert-residency` | disk | `host` 在 WSL2 pin 失败（A） |
| `--host-cache-mib` | **512** | 512 > 1024 > 2048，全面胜出（A）；复用不受影响（A） |
| `--kv-capacity` | LANES×CTX | 8×64K=524288 实测可装（A）；注意引擎会钳到 mc×max_ctx（A） |
| `--kv-dtype` | rk8v4 | bf16 慢 25–35%，int8 慢 5–10%，4-bit 三兄弟不可分辨（A/B） |
| `--kv-resident` | 8192 | 16384 慢 9–10%（B）；0 被拒（A） |
| `--prefill-chunk` | 2048 | 4096 单流略快、8 路略差，1024 无差异（B） |
| `--fast-prefill-kernel` | on | 文档推荐；隔离效应未测（C） |
| `--spec mtp --draft-tokens 2` | on | 单流 +80~100%（A） |
| `--adaptive-mtp` | **off** | 在 `--draft-tokens 2` 下它只能验证 `3..2` 个草稿 → 不可能自适应。§6.3：固定 2 与 adaptive-2 无差异，adaptive-3..15 慢 20–30 % |
| `--ngram-io` | buffered（≤14 GiB 工件）/ direct（≥17 GiB） | §3.2、§6.1（A/B）——`start.sh` 按工件大小自动选（`NGIO=auto`）|
| `--max-concurrency` | 8（64K）/16（32K，无投机）| `--spec` 与 >8 不共存（A） |

---

## 5. 优化项全表

### 5.1 已验证有效（按效应排序）
| 项 | 效应 | 证据 |
|---|---|---|
| `--host-cache-mib` 2048 → 512 | 1 流短 +44%、32K prefill +59%、8 流短 +17% | A |
| 4-bit KV（bf16 → rk8v4）| +25~35% 单流与 prefill | A |
| MTP-2 投机 | 单流 +80~100%，8 路短 +15~23% | A/B |
| 小工件（17→10 GiB）| 1 流短 ×3，32K/8 路 ×1.2–1.5 | A/B |
| `--ngram-io direct`（大工件）| 32K prefill ×1.5–3 | B |
| 共享 KV 池 + 跨槽前缀 | shared4 3/4 命中（llama.cpp 为 0）| A |
| 会话恢复 | TTFT 0.1 s vs 冷 10 s | A |
| 8 车道而非 16 | 短场景聚合 209 vs 136 | A |

### 5.2 试过、在噪声内（不要写进收益）
`--concurrent-prefill` · `--expert-dma-share 0.25/0.5`（−4~−10%）·
`--expert-misses staged`（−3.8%）· `--prefill-chunk 1024/4096` · `--host-cache-mib 1024/2048`
（对 17/20 GiB 档）· `--kv-resident 16384`（−9%）· `--kv-dtype rk4v4/nvfp4` ·
`--lm-head-q6 --embedding-q6` · `--lookup-ngram 8 --lookup-draft-tokens 7`（MTP 旁 115.6 vs 126.1）·
`--mlp-a8-decode`（+3~6% 单流，质量未验证）· `--expert-hc 4096`

### 5.3 被引擎/硬件拒绝
`--cuda-graph`（WSL2+磁盘专家：请求不返回）· `--expert-cache-adaptive`（仅 Flash-Next 原生专家）·
`--expert-tail-skip`（需 host 专家）· `--expert-residency host` / `--embedding-residency host`（pin 失败）·
`--kv-resident 0` · `--expert-profile/-out`（需 host 专家）· `--expert-mirror`（单盘）·
`--expert-direct`（WSL2 无 P2PDMA）· `--nvfp4-w4a8-int`（无 NVFP4 权重）·
`--expert-prefill-buffers 2` · `--expert-placement`（仅 tensor-parallel 架构）·
`--expert-misses mapped` · `--ngram-draft-tokens`（本模型只有 MTP 块）·
`--ngram-residency ram-hot`（需要 profile 文件，未生成）· `--ngram-residency ram`（11.5 GB 表挤掉工件）

### 5.4 未测
`--gpu-clock-floor` / `--device-profile calibrate` · `--rope-yarn`（>128K）· Q4_K_M / IQ2_S 档 ·
DFlash2 挂到 IQ1_S（GSQ 工件上已测，见 §6.2） · `--release-diverged-checkpoints` · `--decode-rounds-per-prefill` ·
`--prefill-stall-budget-ms` · 磁盘 KV 层（`--disk-kv-path`）

---

## 6. 质量—吞吐前沿

质量数字**不在本报告**：三家的公开质量数据（Unsloth 11 集 KLD/准确率、ISTA-RCO 5 个 agent 基准、
Basalt NVFP4 pack 的分域 KLD）都在 [`../QUALITY.md`](../QUALITY.md)，指标定义和"不可横比"的局限也在那里。
本表只放**本机实测吞吐**，`质量` 一列只写"相对同发布方基线的损失"这一共同量。

吞吐为同一协议实测（清缓存 + 预热），每档用 `--host-cache-mib 512`；≥17 GiB 档加 `--ngram-io direct`。

| 档位 | GiB | 质量 | 1 流短 | 1 流 32K | 8 流短聚合 | 8 流 32K | 8×64K 全冷 | 状态 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **UD-IQ1_S** | 10.10 | `QUALITY` §1 | 见 §1 | 见 §1 | 见 §1 | 见 §1 | 见 §1 | 已测（最快档）|
| GSQ IQ3_S | 16.98 | `QUALITY` §2 | 67 | 93 | 109 | 103.6 s | **185.6 s** | 已测（`GSQ_*`、`GSQ_c8_64k_x`）|
| UD-IQ3_XXS | 17.04 | `QUALITY` §1 | 32 | 62 | 86 | 118.5 s | 205 s | 已测（`S_IQ3_XXS`/`R_iq3`/`K_iq3`）|
| UD-IQ4_XS | 20.15 | `QUALITY` §1 | 40 | 37 | 68 | 122.2 s | 238 s | 已测（`S_IQ4_XS`/`R_iq4`/`K_iq4`）|
| UD-Q4_K_M | 23.11 | `QUALITY` §1 | — | — | — | — | — | 未测（23 GiB > RAM，必然进磁盘抖动）|
| GSQ IQ2_S / Q2_K_XL | 13.9 / 12.9 | `QUALITY` §2 | — | — | — | — | — | 未下载；更差且不更小到值得 |
| Q8_0 | 36.67 | 基线 | — | — | — | — | — | 36.67 GiB > RAM，无实用价值 |

**读法**：
- **所有档都能跑**，包括 20 GiB 档；没有"不能用"的档，只有代价不同的档。
- 代价集中在**短提示单流**（124 vs 32–40，约 3×）和 **8 路短**（209 vs 68–86）；
  长上下文与 8×64K 只差 **1.2–1.4×**（170 / 205 / 238 s）。原因是短提示时全部时间花在
  "每 token 碰多少专家字节"上，而长上下文里 attention/KV 占的比例上升，工件大小被稀释。
- 质量轴上的取舍（IQ1_S 对 IQ3_XXS/IQ3_S/IQ4_XS）见 `../QUALITY.md`；本机的代价是 2–3 倍吞吐。
- 上表的 8×64K 数字包含 pinned host KV（§3.1 的量，由 pool 决定），已经是最小可行值；
  想再快只能减小 pool（即降低并发或每路上下文），那是另一条轴。

### 6.1 GSQ-RCO IQ3_S（16.98 GiB）实测

同一协议、同一 flags（`--max-context 65536 --max-concurrency 8 --kv-capacity 524288 --kv-dtype rk8v4
--kv-resident 8192 --prefill-chunk 2048 --expert-residency disk --fast-prefill-kernel --host-cache-mib 512
--spec mtp --draft-tokens 2 --adaptive-mtp`），只改 n-gram I/O 与工件。IQ1_S 是当天重测的对照。

| 配置 | label | 1 流短 wall / decode | 1 流 32K wall / decode | 8 流短聚合 | 8 流 32K wall / 聚合 | TTFT 32K |
|---|---|---:|---:|---:|---:|---:|
| IQ1_S（对照）| `GSQ_ctl_iq1` | 2.67 s / **129** | 9.99 s / **118** | **213** | **81.2 s** / 12.6 | 8.9 s |
| GSQ IQ3_S `buffered` | `GSQ_buffered` | 8.85 s / 56 | 17.61 s / 67 | 104 | 114.8 s / 8.9 | 15.4 s |
| GSQ IQ3_S `direct` | `GSQ_direct` | 7.11 s / 67 | 14.32 s / **93** | 109 | 103.6 s / **9.9** | 12.9 s |

**结论（A：同协议对照，差异远超 20–40% 离散）**

1. **17 GiB 档在 NInfer 上是可用的**，不是"只能跑小工件"：单流短提示 67 tok/s、32K 单流 93 tok/s、
   8 路 32K 103.6 s。比同体量的 `UD-IQ3_XXS`（单流短 32–57、32K 57–62）**更快**——同尺寸下 GSQ 的
   专家量化类型组合对这套内核更友好；两者质量同级（见 `../QUALITY.md`）。
2. **`--ngram-io direct` 在 17 GiB 档是必须的**：17 GiB 工件 + 10.7 GiB 表 = 27.7 GB > 26 GB RAM，
   buffered 模式每个 prefill 都在补盘（prefill 1818 → 2237 t/s），单流短 56 → 67 tok/s。
3. **对 IQ1_S 的代价**：单流短 2.0×、8 路短聚合 2.0×、8 路 32K wall 1.27×。
   并发越高差距越小（工作集被 attention/KV 稀释），与 §6 的读法一致。
4. **8 路 64K 全冷已测**（`GSQ_c8_64k_x`，cold 协议，512 276 prompt token，`cached=0`）：wall **185.6 s**，
   prefill 聚合 2760 tok/s，每流 18–87 tok/s，TTFT 29–177 s。对照 IQ1_S 170.2 s（`K_iq1`）、
   IQ3_XXS 205.0 s（`K_iq3`）、IQ4_XS 238.3 s（`K_iq4`）——**满容量冷启时 17 GiB 档只比 10 GiB 档慢 9 %**，
   远小于单流短提示上的 2.0×。工件大小在长上下文里被 attention/KV 稀释，与 §6 的读法一致。

### 6.2 投机解码：MTP / DFlash2 / context lookup（GSQ IQ3_S，disk 专家）

同一工件、同一 flags，只改 `--spec`；`direct` n-gram。三个 workload：短提示、32K、8 路短、
以及 copy1（746 token 的提示里嵌一段 C++，要求按编辑指令改写后整段输出——Coding Agent 的抄写/改写形态）。

| 投机 | 1 流短 | copy1 | 1 流 32K | 8 路短聚合 | label |
|---|---:|---:|---:|---:|---|
| MTP 2 草稿 + adaptive | 67 / 76 | **61.4** | **93.1** | **109** | `GSQ_direct` / `CP_gsq_mtp` |
| DFlash2 4 草稿, floor 0.7 | 71.8 | 80.4 | 66.9 | 87.7 | `GSQ_df2` |
| MTP + lookup 8/7 | 71.6 | **50.1** | — | — | `CP_gsq_lookup` |

**结论**：
- **DFlash2 只在短提示上略好（+7%，在噪声内）**，在 32K 掉 28%、8 路掉 20%。与本机 16 GB 显存 +
  磁盘专家的组合一致：drafter 的权重和 verify 宽度都要挤专家缓存。默认仍用 MTP。
- **context lookup 在这个 workload 上是负收益（−18%）**。引擎文档里"copy 快 1.86×"指的是
  *逐字重复上文*；本场景是"按指令改写后整段输出"，草稿几乎不被接受，验证开销白付。
- copy1 上 IQ1_S 是 133 tok/s、GSQ 是 61 tok/s，与两者在普通短提示上的比值一致（2.0–2.2×）：
  **没有哪种投机方式能弥补工件大小带来的差距**。

### 6.3 草稿数本身：2 是这台机器上的最优（IQ1_S，`runs29`/`runs30`）

同一工件、同一 flags，只改 `--draft-tokens` / `--adaptive-mtp`。`c1_short` / `copy1` / `c1_32k`：

| 投机设置 | 1 流短 | copy1 | 1 流 32K | label |
|---|---:|---:|---:|---|
| **固定 2**（出货值） | **130.0** | **155.3** | **125.7** | `mtp_fix2` |
| 2 + `--adaptive-mtp` | 125.7 | 149.4 | 122.4 | `mtp_ad2` |
| 固定 7 | 89.2 | 104.3 | 79.2 | `mtp_fix7` |
| `--adaptive-mtp --draft-tokens 15` | 100.7 | 115.7 | 99.7 | `mtp_ad15` |

- **`--adaptive-mtp` 在 `--draft-tokens 2` 下是空转**：它每轮验证 `3..--draft-tokens` 个草稿，
  上界 2 时无法自适应，实测与固定 2 无差异。出货脚本已把它关掉（少一个 flag）。
- **引擎文档的"抄写型输出 11–15 草稿快 1.85×"不是本模型的结论**：那组表在
  `performance.md#mtp-draft-count-by-content`，测的是 **Qwen3.8-27B + RTX 3090 + 设备专家**；
  `cli.md` 的 "Choosing a draft count" 是通用建议。`copy1`（按指令改写整段文件、整段输出）
  正是"抄写型"，实测 15 草稿比 2 慢 1.6×、7 慢 1.5×——对本模型引擎自己的默认值就是 2 草稿
  （盘/主机专家时 3），与实测一致。所以这不是矛盾，是适用范围不同。
- 结论：**固定 2，不再动**。这是 §6.2 里所有 NInfer 数字所用的设置。

### 6.4 与发布方推荐不一致的两处（结论仍成立，但必须记下）

翻 `docs/qwen4-35b-a3b.md` 后确认：

1. **n-gram 表配对 —— 已补齐并复测**：文档要求 GSQ-RCO 档配 **BF16 表**（38.15 GiB，只占磁盘），
   并明确 "Do not use IQ4_NL with the GSQ-RCO builds…does not recommend 4-bit tables under any
   circumstances"。表已下载（sha256 `2dae8282…` 40,960,921,600 B 校验通过，用 `tools/pget.sh`
   并行分块，HF 客户端在这个网络上 1.3 MB 就断且不续传）。GSQ IQ3_S + BF16 表实测：

   | 场景 | IQ4_NL（旧） | **BF16（合规）** |
   |---|---:|---:|
   | 1 流短 decode | 66.8 | 62.3 / 64.8 |
   | 8×32K 墙钟 | 103.58 s | **91.89 / 94.39 s** |
   | 8×64K 墙钟 | 185.64 s（disk） | 142.30 s（同一档 IQ4_NL 的 host 复测） |

   结论：**表格式对速度没有实质影响**（与发布方自己的 169.0 对 169.3 tok/s 一致）；GSQ 档现在
   按文档配 BF16 表，`start.sh` 已按工件自动选表（GSQ → BF16，Unsloth 档 → 它自己命名的 IQ4_NL）。

   附带一条容量事实：**BF16 表 + 17 GiB host 驻留装不下**——`cudaMallocHost failed to pin 128 MiB
   (device has 5527 MiB free)`，WSL2 的 pinned 主机内存要映射进 GPU 地址空间，两者抢空间。
   所以 GSQ 档配 BF16 表时用 `--expert-residency disk`（92–94 s 的 8×32K 就是 disk 模式），
   IQ1_S（10.1 GiB）才用 host 驻留（8×64K 117–121 s）。

2. **MTP 块在 2026-12-07 被 Qwen 换掉**（`e45bb952`），九个模型文件同日更新；文档注明
   "The MTP speeds and acceptance rates in this document were measured with the old block."
   本地三个 `.ninfer` 工件都在 12-07 之前/当天转出，**带的是旧 MTP 块**。§6.3 的草稿数结论
   （2 最优、7/15 更差）是在旧块上测的，换新块需要重测才能外推。

另外两处文档与我们设置不同、尚未验证：

- **GSQ 档配 BF16 表时用 `--expert-residency disk`**：17 GiB 的 pinned 专家 + 38 GiB 表的直读缓冲
  在 26 GB 里装不下（`cudaMallocHost failed to pin 128 MiB`）。`start.sh` 按工件体积已在文档里写明：
  IQ1_S → host，17 GiB 档 → disk。
- **`--kv-resident` 与文档默认不一致，且我们的值更好**：文档说 `auto` = 32 768（盘/主机专家）。
  本机 16 GB 上 KV 驻留抢的是专家缓存，实测 8192 比 32 768 好：1 流 32K 墙钟 9.30 对 9.52 s、
  decode 124 对 110（各两次）。保持 8192（`k32_8192_*` 对 `k32_32768_*`；8×64K 冷 132.9 对 138.6 s）。
- 文档说**盘/主机专家时 MTP 每轮起草 3 个**，设备专家且单并发时 2 个。补测了 3（`d3_3` 对 `d3_2`）：
  短提示 126.5 对 121.7、copy1 150.0 对 159.3、32K 120.4 对 126.8——三项互有胜负，在噪声内，保持 2。
- 文档的示例配置是 `UD-Q4_K_M + BF16 表`（23.11 GiB 工件）；本机 26 GB 装不下，才用 IQ1_S/GSQ。

注意：该工件声明的是 Q8_0 n-gram 表（sha `3d2a20b5…`），本地只有 IQ4_NL 表（`cd720cc0…`）。
引擎接受（哈希常数与几何一致）但会 WARN；两份表的行值不同，**严格说这不是发布方配的那一对**。
要消掉这个不确定性得再下 21.8 GB 的 Q8_0 表，见 §7。

### 6.5 四个档在同一套出货配置下的横向结果

`--prefill-chunk 4096 --kv-resident auto`，表与驻留按工件自动选（IQ1_S → host + IQ4_NL；
17 GiB 档 → disk + BF16；两个 Unsloth 档 → disk + IQ4_NL）。冷启动，`c8_64k_x` 打头。

| 档 | 体积 | 单流短 | 1 流 32K | 1 流 64K | 8 路短（和） | 8×32K | 8×64K |
|---|---:|---:|---:|---:|---:|---:|---:|
| UD-IQ1_S | 10.1 | **203–213** | **189–194** | **178.8** | **283.2** | **72.8–78.3 s** | **117.7–121.0 s** |
| GSQ IQ3_S | 17.0 | 62–65 | 56.3 | 82.3 | 62–69 | 91.9–94.4 s | 168.63 s |
| UD-IQ3_XXS | 17.0 | 44.1 | 46.4 | 53.2 | 42 | 103.43 s | 183.94 s |
| UD-IQ4_XS | 20.2 | 43.0 | 46.6 | 59.8 | 49 | 107.70 s | 187.21 s |

- **IQ1_S 每一格都最快**，代价是 11 集准确率 −5.8 pt。
- **GSQ IQ3_S 在 17 GiB 档里全胜**（对 IQ3_XXS 快 15–40 %），且它是唯一有 agent 基准的档。
- IQ4_XS 与 IQ3_XXS 被支配：更大/更慢，质量只领先 0.4 pt。
- 两个 Unsloth 档的 8 路短 decode 只有 5–6 tok/s/流（GSQ 是 8–9），因为 17–20 GiB 的专家在磁盘上，
  每 token 的缺专家读取压在小请求上。

---

## 7. 已知限制
1. 8 路同时冷启 64K：wall 170 s，TTFT 21–163 s。错峰到达才可用。
2. KV 池 524288 是上限：8×64K 恰好占满，第 9 个会话必须等淘汰。
3. `--spec` 与 `>8` 并发不共存；`--max-context` 决定 `--kv-capacity` 的下限。
4. `ninfer-perplexity` 在本 build 崩溃 → 无本地质量数字。
5. 所有数字单次运行，离散 20–40%；`~/qwen4` 不是 git 仓库，无法回溯历史版本。
6. 页缓存状态会改变结果 2–3 倍（§2）；只有本报告的"清缓存协议"内部可比。
7. `--expert-direct` / `--expert-mirror` 在本机不可用；换到原生 Linux + 双盘 + ReBAR 需重评。
8. GSQ IQ3_S 档的 8×64K 全冷**已测**（§6.1 第 4 条）；该档容量判据见 `../MODEL.md` §2.2。
9. GSQ IQ3_S 用的是本地 IQ4_NL n-gram 表，不是该工件声明的 Q8_0 表（引擎会 WARN）。两者几何与
   哈希常数相同、行值不同；对本报告的所有吞吐数字没有可测影响（表都从磁盘随机读），但**文本会不同**。

---

## 8. 复现

```bash
# 服务（前台，单独终端）
cd /home/z/qwen4/ninfer-all && ./start.sh              # 8x64K, :8080
LANES=16 CTX=32768 SPEC=none ./start.sh                # 16 lane x 32K
LANES=1 CTX=131072 ./start.sh                          # 单 lane 128K

# 单档基准（自己起停服务）
./experiments/runs20.sh    # 三档 × 4 场景，清缓存协议
./experiments/runs21.sh    # 三档 × (c1/c2/c8 32K，小 pinned)
./experiments/runs22.sh    # 三档 × 8×64K 全冷
./experiments/runs23.sh    # champion 的 host-cache 512/1024/2048 对照
./experiments/diskwarm.sh  # 单档 c1_32K ×2 + 真实磁盘读字节数
./experiments/runs25.sh    # GSQ IQ3_S: buffered vs direct n-gram，附 IQ1_S 同日对照（§6.1）
./experiments/runs26.sh    # GSQ IQ3_S + DFlash2 4 草稿（§6.2）
./experiments/runs27.sh    # copy1 抄写/改写 workload：IQ1_S 与 GSQ，MTP / context lookup（§6.2）
```

`results/<label>.json` 保存 `model`、`flags`、`vram` 与逐请求 `timings`/`cache_n`。

---

## 9. 已否决与被推翻的方向（墓碑）

被推翻的旧结论不在此保留数字副本——数字只有一个出处（本报告的 §1/§5/§6），旧版本直接删除；
需要追溯请看 `results/*.json`。

- **“只有 IQ1_S 可用”** — 错。其他档能跑，只是代价不同（§6）。
- **跨档“快 2–3 倍”** — 那是页缓存状态差异，不是档位差异（§2、§6）。
- **“8 路 60K 只要几十秒”** — 暖缓存 + 场景切片重叠造成的假数据；冷启见 §1。
- **16 流的聚合吞吐** — 无可落盘证据，以 §6 的实测为准。
- **`--host-cache-mib` 取大值** — 会挤掉页缓存（§3.1）。
- **“瓶颈是专家权重从 SSD 读”** — 降级为“取决于显存专家缓存命中率与主机 pinned 预算”。
- **`--fast-prefill-kernel +37%`** — 混淆了 chunk/KV，未分离。
- **`--adaptive-mtp +22%`** — 未分辨。
- **场景“互不重叠”** — 切片重叠，见 §2。
- **"IQ1_S +2.2% PPL / GSQ IQ3_S +1.1%"** — 无可指认来源；发布方数据见 `../QUALITY.md`
  （IQ1_S 是 11 集准确率 −5.8 pt、KLD 0.3008）。
- **"17 GiB 档在 NInfer 上不可用"** — 错。GSQ IQ3_S 与 IQ3_XXS 都能跑，代价见 §6。
