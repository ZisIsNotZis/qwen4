# 引擎模型：怎么在不做实验的情况下推出配置

> **本文回答**：每个引擎的资源怎么算、配置怎么从机器的数字推导出来、哪些量是引擎自适应而不该手调。
> **本文不回答**：实测数字（在各赛道 `REPORT.md` / `FINDINGS.md`）、质量（`QUALITY.md`）、选哪个（`SELECT.md`）。
> **本文的性质**：方程 + 系数。每个系数都标了来源（引擎自己的日志、或某条 `label` 的实测），
> 换机器/换 pack 时按方程重算即可，不必重跑实验。

读法：先看 §0 的五步流程，再按引擎看 §1–§3 的具体方程。

---

## 0. 通用流程：从机器数字到配置（五步）

先把 **典型活跃形状、单请求长度上限、同时可保留历史、prefill 执行预算** 分开。预算要同时通过启动/首请求峰值与稳态驻留两关；弹性 KV 不保证提高位置上限没有其他资源成本。Basalt 先固定 prefill 与检查点预算，再分别验证槽数和单槽长度；NInfer 先给当前工件选驻留路径，再分别选 `max-context`、并发、总 KV 容量及热驻留量；llama.cpp 先核对当前 build 的总 context 到槽容量的映射，再联调 KV 与专家放置。新工件只重估受影响的资源项，不沿用另一工件的容量结论。

校准优先选一个独立启动的典型轨迹和一个越界轨迹；相同总历史位置不意味着不同槽形状等价。分别记录冷批墙钟、热轮总生成 token/墙钟与缓存命中；同一次服务内换场景应标明先后，即使下一场景首轮零命中也不能假定资源状态重置。超出典型时优先验证一条长序列或更多短序列是否能使用同一套配置，不以扩张槽数×长度乘积作为优化目标。

1. **算 KV**：`KV = N × ctx × kv_bytes_per_pos(kv_dtype)`。先认清该引擎的 KV 是**预留**还是**弹性**——
   预留型（NInfer、llama.cpp）必须让 `N × ctx` 同时装下；弹性型（Basalt）只在上限处限制"最坏同时占用"。
2. **判容量**：把 KV、权重、预留、workspace 相加对显存；把工件、辅助表、pinned 相加对内存。
   先判"能不能跑"，再谈快慢。
3. **由剩余显存得专家缓存**，再用 §4 的吞吐判据估速度区间。
4. **定 prefill 分块**：分块决定一次读的临时缓冲；缓冲放不下会触发代价更高的降级路径（见 §1.3）。
5. **剩下的交给引擎自适应**：只在该引擎**没有**自适应的地方保留一个旋钮。旋钮越少越好，
   一个旋钮 + 引擎自带策略 = 一套配置。

判据的形式是**不等式**而不是"实测最优值"。例：`工件 + 表 + pinned ≤ 内存` 能直接判掉一个档位，
不必先下载、先跑。

---

## 1. Basalt（`qwen4exp`：Qwen4-35B-A3B、Flash-Next）

### 1.1 显存

```
VRAM_usable   = 15.9 GiB                      # 16 GB 卡减去驱动
VRAM_weights  = 常数                          # pack 里 dense + 常驻显存的专家，与 N、ctx 无关
                                              # 本机：13.2 GiB VRAM + 6.4 GiB RAM（引擎 `loaded` 行，见 basalt/logs/）
KV(N, ctx)    ≈ N × ctx × 12.6 KiB            # int8，每位置；含 GDN 循环状态与索引，不只是 KV
                                              # 来源：`[server] kv 0.1/6.3GiB cuda0 elastic slots=8 ceiling=524288`
                                              # → 6.3 GiB / 524288 = 12.6 KiB/位置（另一次 1 槽 128K：1.5/131072 = 12.0）
VRAM_experts  = VRAM_usable − VRAM_weights − KV − reserve(0.4) − graphs(0.15) − ckpt_pool
ckpt_pool     = checkpoints_per_slot × lanes × ~64 MiB        # 本机一个 32K 会话的检查点
```

- **`--vram-reserve-mib` 是给专家缓存的余量，不是安全垫**：引擎默认 700 MiB 在 8×64K 上要从缓存里
  扣掉约 12 %，32K 单流 decode 掉 18 %（196 对 242）、copy1 掉 27 %（366 对 497）。实测 200–500 等价，
  取 400（§5.6 的证据在 `basalt/FINDINGS.md`）。
- **检查点池占显存，不是只占主机 RAM**：`--checkpoint-pool-mib 4096` 在 8×64K 上直接
  `out of memory after the checkpoint pool`；2048 与 1024 都能起。它同时也是多轮前缀复用的载体：
  关掉检查点要 `--prompt-cache 0`，那会把 `cache_n` 打成 0（实测 8×64K 45.90 s 起得来、
  agent 第二轮却重读 128K）。所以取值不是"越小越好"，是"够 2 个/槽、又别撞 VRAM"：
  `pool ≈ 128 MiB × lanes`。
- 引擎在 RAM 压力下会**静默**把池关掉（`one that the RAM cap leaves below two is turned off with a
  warning, and the start goes on`）。于是同一套 flags 有时带检查点、有时不带——这是把池显式写死的理由。

- **KV 是弹性池，而方程说明它必须是**：`13.7（权重）+ 6.3（8×64K 的池）+ 1.0（检查点）+ 0.4` 已经
  超过 15.9 GiB，静态相加根本不成立。引擎先给每槽 4096 格做底仓，其余**借专家缓存的位置**，
  真需要时才置换。所以 `--max-context` 是**上限**，不是预留；容量判断要用"最坏同时占用"。
  这也是为什么 `--checkpoint-pool-mib 4096` 会在 8×64K 上直接 OOM（§1.1 的 ckpt_pool 项）。

**池天花板与长上下文的选型**：

```
pool_ceiling ≈ (VRAM_usable − VRAM_weights − reserve − ckpt_pool) / 12.6 KiB
             ≈ 524288 格                      # 本机启动行：kv 0.1/6.3GiB cuda0 elastic slots=8 ceiling=524288
lanes_promise = floor(pool_ceiling / ctx)      # 能“每槽同时都到 ctx”的槽数
```

- 引擎把这个 ceiling 钳在 `lanes × ctx`（8×64K 与 1×128K 两次启动分别报 `524288` / `131072`，均等于乘积），
  所以启动行里的 `ceiling=` 同时告诉你池的物理上限和"这次配置想用多少位置"；两者相等就说明池刚好填满。
- **`ctx` 是逐槽逻辑上限**：弹性池只随实际会话增长。单条全 `ctx` 的可行性也要校验最终的
  `elastic_kv_ceiling`，Win11 实测有低于 `ctx` 仍到达 `READY` 的配置（见 `basalt/FINDINGS.md` 的 Win11 一节）。
  要让 `lanes` 个槽随时都能到 `ctx`，需要
  `lanes ≤ floor(ceiling/ctx)`。本机 `ceiling≈524288`，所以"8 路"与"每路 100K+"不能同时要；要 128K+ 就把
  `--max-running` 降到 1–4。（启动便宜不等于必能启动：8×131072 在建池前的加载阶段报设备 OOM，底仓只有
  0.1 GiB，失败环节尚未定位，`basalt/FINDINGS.md` §5.8。）
- 一条会话的 int8 K/V = `ctx × 12.6 KiB`：64K 0.79 GiB、128K 1.58、256K 3.15、512K 6.3、1M 12.6。
  这只算 K/V（含 GDN 状态与索引），不含权重与检查点。

### 1.1b Win11 桌面，三种模型的负载判据

热会话数 H、客户端在途数 W、执行槽上限 S 是三个独立变量。实际同时执行的请求数至多为 min(W,S)。
显存需求看已映射的 KV、检查点和工作区，RAM 需求看专家放置和实际保留的会话镜像。
不能把 KV ceiling 除以平均长度当作常驻保证，也不能用 KV 字节数代替含循环状态与检查点的镜像大小。
磁盘写入另有队列和空闲内存条件，详见桌面引擎 docs/running.md。

单 token 决策以成功请求数 / 整批墙钟、客户端延迟分布、失败数和新增 prefill 量评价。
长生成另看总输出 / 墙钟。固定 H、S 变化 W 可观察排队和批处理的合并效果，固定 H、W 变化 S
才可估计槽上限的影响。混合负载还要分别统计短、长请求，不能用统一线性饱和公式预测。
桌面 125 GB 机器的多模型账另见 Basalt §B.4–B.6：Qwen4 系 nvfp4 每位置约 0.5 KiB、DeepSeek fp8 0.9 KiB；16 GB 卡上 Qwen3.8-27B 的 dense 权重占主卡约 14 GiB，KV 只能靠 int8 流式驻留 RAM，不能按 Qwen4 的弹性池估算。WDDM 对 pinned host RAM 有约 50% 物理内存上限，超出部分为 pageable RAM tier。
证据与桌面选型见 [Basalt §B](basalt/FINDINGS.md#b0-机器工件放置)。

### 1.2 主机内存（本机真正的天花板）

```
RAM_experts_pinned ≤ P_max          # 由 CUDA host registration 决定
prompt_buffers(chunk) ≈ 1.57 GiB @ chunk=8192     # 引擎日志原文见 basalt/FINDINGS.md §5
若 prompt_buffers(chunk) 放不下 → 引擎把专家推进主机 RAM → 撞上 P_max → 启动失败
```

- 本机 `ulimit -l = 65536 KiB (64 MiB)`，但**它不是限制**：`cudaMallocHost` / `cudaHostRegister` /
  `cudaHostRegisterMapped` 到 8 GiB 都成功（CUDA 走驱动程序自己的固定路径，不经 mlock）。
  真正的天花板是主机内存总量；引擎在注册失败时会打印 `mlock failed (raise ulimit -l)`，
  那只是它的降级路径报错，不是根因。
  （引擎日志：`registered 15374 MiB in 15 ranges; CUDA registration refused (out of memory); mlock failed`）。
  这不是 KV 不够，是**主机 pin 的天花板**。
- 因此 chunk 需要人定：`chunk ≤ chunk*`，`chunk*` 是让 `prompt_buffers(chunk)` 放得下的最大值。
  本机 8192 成立（8×64 K、128 K 都成立），`auto`（按 `--max-context` 取）失败。
- **但 8192 已经越过收益拐点**：16384 的 prefill 反而低 4 %（10 773 对 11 032 tok/s）。引擎会按
  可用缓存槽把 chunk 钳到"读一次需要的槽数"，更大的请求块无处可去。所以 `--prefill` 只有一个正确
  量级，不是越大越好。

### 1.3 权威来源与旋钮

| 量 | 谁决定 | 手调? |
|---|---|---|
| 专家放显存还是 RAM、放哪些 | 引擎自适应 tier（`--expert-cache auto` + 自适应 swap） | 否 |
| KV 池大小 | 弹性，随会话增长 | 否（只给上限 `--max-context`） |
| 草稿窗口 | 引擎 draft policy + `--suffix-draft`（默认开） | 否 |
| **prompt chunk** | **人**（`--prefill`） | **是，唯一一个** |
| KV 格式 | 人（`--kv`），默认 fp16；本机实测 int8 最好：k8v4/nvfp4 省 23–50 % 显存，但 prefill 掉 32–41 %（attention 的解量化代价） | 一次定死 |

---

## 2. NInfer-all（`ninfer-serve`）

### 2.1 显存

```
VRAM = dense + expert_cache + KV_vram + workspace
KV_vram      = kv_capacity × 6.9 KiB        # rk8v4；524288 → runtime 3.45 GiB（ninfer-all/REPORT.md §1）
expert_cache = VRAM_usable − dense − KV_vram − workspace ≈ 10.0 GiB（实测 10050 MiB，两个档一致）
```

- `expert_cache` **与工件大小基本无关**（实测 IQ1_S 与 GSQ IQ3_S 都是 10050 MiB）：工件越大，
  同样的缓存装下的专家比例越低 → 这就是 §4 里 NInfer 掉速的机制。
- `kv_capacity` 会被引擎钳到 `max_concurrency × max_context`；想省显存必须**同时**降 `--max-context`。

### 2.2 主机内存（容量判据的闭式）

```
buffered 表:  artifact + ngram_table + pinned_host_KV(4.4) + 0.5 ≤ RAM
direct  表:  artifact              + pinned_host_KV(4.4) + 0.5 ≤ RAM
```

代入本机 26 GiB 与 10.7 GiB 的 IQ4_NL 表，五个档位的实测行为**全部**被这条预测，无例外：

| 工件 | 体积 | 判据 | 实测 |
|---|---:|---|---|
| UD-IQ1_S | 10.1 | 10.1+10.7+4.9=25.7 ≤ 26 | buffered 正常 |
| UD-IQ3_XXS | 17.0 | 17+10.7+4.9=32.6 > 26 | 必须 `direct` |
| GSQ IQ3_S | 17.0 | 同上 | 必须 `direct`（+37%） |
| UD-IQ4_XS | 20.2 | 20.2+4.9=25.1 ≤ 26（贴边） | 仅 `direct` 可用 |
| UD-Q4_K_M | 23.1 | 23.1+4.9=28 > 26 | 未下载；判据说别下 |

`pinned_host_KV` 由 KV 池决定（pool 524288 → 4488 MiB），与 `--host-cache-mib` 无关；
`--host-cache-mib` 是**会话镜像**预算，取大值会挤掉页缓存（实测 512 > 1024 > 2048）。

### 2.3 旋钮与自适应

| 量 | 谁决定 | 手调? |
|---|---|---|
| 专家缓存 | 引擎（剩余显存） | 否 |
| 草稿数 | `--draft-tokens 2`（实测最优；`--adaptive-mtp` 在 2 下无法自适应，已关） | 一次定死 |
| n-gram 表 I/O | 由 §2.2 判据决定 | 一次定死（`start.sh` 按体积自动） |
| 提示分块 | 文档按专家位置给值：文件/主机 4096，设备 1024 | 一次定死（本项目全用 4096） |
| KV 池 | `LANES × CTX` | 工程约定，一次定死 |

---

## 3. llama.cpp（`llama-server`）

```
VRAM = dense(3.4) + KV(np × ctx × 9.9 KiB, q4_0) + buffers(1.4 @ ub2048×16) + moe_cache
decode ∝ moe_cache / (experts × miss_rate)；prefill ∝ ubatch 大小（512→2048 提升 70–100%，见 llama.cpp/FINDINGS.md §4）
```

**投机后端**：`draft-dflash2`（pack 自带的 RadixArk drafter 转 GGUF）在 `--spec-draft-n-max 3` 下
接受率 43 %、平均 2.29 token/窗口，但没有增益；它的配方要求的 `-fa on` 本身让 prefill 慢 6.5–8 %
（`c1_32k` 795 → 743 tok/s）。后端可用，收益为零。

**与另两家结构不同的地方**：`src/llama-moe-cache.cpp` 的 `max_batch = 32`——任何超过 32 token 的
ubatch **完全绕过专家缓存**、逐专家从主机 RAM 流式读且不驱逐。所以 `--moe-cache-mib` 是**只影响 decode**
的旋钮，prefill 速度几乎与它无关。它没有跨槽前缀共享，KV 池按 `-np` 静态均分。

---

## 4. 吞吐判据（三家共用一条）

```
decode ≈ f(expert_bytes_per_token × miss_rate / 有效带宽)
miss_rate ≈ g(expert_set_GiB / expert_cache_GiB)
```

- **NInfer**：expert_cache 恒定 ~10 GiB，工件越大 → miss 越高 → 越慢。
  实测（IQ1_S 10.1 GiB 对 IQ3_XXS 18.3 GiB，1.8× 体积）：单流短 203 对 44（4.6×）、
  8 路短 283 对 41（6.9×）、8×32K 469 对 212（2.2×）、8×64K 670 对 204（3.3×）。
  离散很大（同配置跨次可达 2×），只能当量级。
- **llama.cpp**：`moe_cache` 是唯一变量，且只作用于 decode。
- **Basalt**：权重先尽量放进显存（1 slot 时几乎全常驻，命中 95–99%、`pcie=0.0%`），
  装不下的进主机 RAM，靠自适应 swap 保持高命中；实测 PCIe 53.3 GB/s、RAM 90 GB/s，
  所以"搬"的代价远小于另两家基于磁盘的路径。

**推论**：在"每 token 专家字节"这一项上，工件体积是硬约束；上下文变长会把这个成本用
attention/KV 稀释，但**稀释多少随引擎而变**（NInfer 从 6.9× 降到 3.3×；Basalt 在 32K 与 64K
上都是同一套权重放置，比值不随上下文走）。所以"排序不变"只在同一引擎内部成立，不能跨引擎外推。

---

## 5. 一页速查

| | Basalt | NInfer | llama.cpp |
|---|---|---|---|
| KV 位置 | VRAM，弹性 | VRAM(pool) + pinned 主机 | VRAM，`-np` 均分 |
| KV/位置 | 9.6 KiB | 6.9 KiB (rk8v4) | 9.9 KiB (q4_0) |
| 装不下的权重 | 主机 RAM（pin 有天花板） | 磁盘经页缓存 | mmap + LRU 专家缓存 |
| 多流 prefill | **并行** | 串行 FIFO | 串行 |
| 跨槽前缀 | 每槽 checkpoint，无跨槽共享 | 共享池，有跨槽命中 | 无 |
| 需要人调的旋钮 | `--prefill`、`--checkpoint-pool-mib`、`--ram-reserve-mib`、`--vram-reserve-mib`（4 个，都由不等式直接定） | `ngram-io` 由体积决定（0 个） | `-ub`、`moe-cache`（已定死） |
| 容量判据 | `VRAM_weights + KV + ckpt_pool ≤ 15.9` 且 `prompt_buffers(chunk) + RAM_experts ≤ P_max` | `artifact + 表 + 4.9 ≤ 26` | `3.4 + KV + 1.4 + cache ≤ 15.9` |
