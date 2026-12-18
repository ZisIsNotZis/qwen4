# 审计记录：Basalt Performance Research（Phase IV）

日期：2026-12-18
范围：`admin@<basalt-host>` 的 `D:\basalt`；`/home/z/qwen4`。Phase IV 延续 Phase III，保留全部已有 test suite、holdout、结果与配置证据。

## 1. 环境与最终状态

- Win11，125.3 GB RAM，RTX 5080 16 GB / 360 W；引擎 `D:\basalt\bin\basalt.exe` v0.8.0。
- 计划任务 `Basalt Qwen4 at startup`；入口 `D:\basalt\start-at-boot.cmd`；端口 8080；API key `qkaiteam`。
- 最终配置：`D:\basalt\basalt_config.json`；本地 `basalt/experiments/win11-multi-config.json`。
- Phase IV 唯一配置变化：DeepSeek 增加 `ram-reserve-mib: 512`（见 §4）；其余保留 Phase III 最终值。
- 最终服务：计划任务 Running；默认 Swift loaded；8 模型无 failed（最终验证见 §6）。

## 2. 配置摘要

公共 engine：`resident-budget-gib 96`、`checkpoint-pool-mib 1024`、`prefill 8192`、`vram-reserve-mib 512`、`conversation-cache-mib 0`、`conversation-cache-slots 2147483647`、`conversation-cache-disk-mib 32768`、`conversation-cache-disk-queue-mib 4096`、`conversation-cache-min-free-mib 8192`、`vision dynamic`。
公共 server：`host 0.0.0.0`、`port 8080`、`cors-origin "*"`、`max-loaded-models 1`。

| 模型 | kv | max-context | max-running | Draft/特殊 | RAM cache MiB |
|---|---|---:|---:|---|---:|
| Swift-Qwen4-35B-A3B-NVFP4 | nvfp4 | 1048576 | 8 | 默认 DFlash2/spec8 | 98304 |
| Qwen4-35B-A3B-NVFP4 | nvfp4 | 1048576 | 8 | 默认 | 98304 |
| Qwen4-35B-A3B-STQ-2.500bpw-8GB | nvfp4 | 1048576 | 8 | 默认 | 98304 |
| Qwen3.8-FN-UD-IQ1_S | nvfp4 | 262144 | 8 | 默认 | 81920 |
| Qwen3.8-FN-UD-IQ3_XXS | nvfp4 | 262144 | 8 | 默认 | 65536 |
| Qwen3.8-FN-UD-Q4_K_XL | nvfp4 | 262144 | 8 | 默认 | 40960 |
| Qwen3.8-27B-QUASAR-NVFP4 | int8 | 131072 | 1 | spec0、kv-resident1、vram-reserve256 | 98304 |
| DeepSeek-V4.1-Flash-1214-UD-IQ1_M | fp8 | 1048576 | 8 | spec0；resident-budget104；ram-reserve512 | 0 |

## 3. 远端与代码改动

- 多模型 `basalt_config.json` 默认 Swift；`start-at-boot.cmd`（备份 `.bak-before-multimodel`）。
- v0.8.0 held-prompt 修复：`serve/engine/process.py`、`process_batch.py` 64 槽 semaphore（备份 `*.before-multimodel-guard`）。
- 测量工具：`basalt/workloads/run_workload.py`（采样/effort/thinking/reasoning token、warm session 修复、每波落盘）、`basalt/experiments/phase4_run.py`（多轮 followup/并发队列/指标快照）、`basalt/workloads/gen_phase4.py`（Phase IV workloads）。
- 无 C++ 引擎改动。

## 4. Phase IV 关键结论（原始结果全部在 `basalt/results/p4_*`）

### 4.1 真实 Reasoning 参数与吞吐

- 生产采样：Swift `temperature=1.0, top_p=0.95, top_k=20`；DeepSeek `/props` 默认 `temperature=1.0, top_p=1.0`。Thinking/effort 参数实测生效：Swift `enable_thinking=false` 的 reasoning_tokens=0；自然终止探针 low/high/xhigh reasoning tokens = 563/3583/4769（`p4_sw_eff_*`）；DeepSeek off/none=0，default/high/max>0（`p4_ds_probe`）。
- Swift L2 reasoning（code/tool/research/math，prod sampling，c1/4/8）：全部 0 errors、真实 tool_calls。c8 聚合 off/high/xhigh = 840/944/914 tok/s；thinking on 时 reasoning 占生成 token 约 2/3（high c8 25115/37530）；Draft 接受率约 0.65–0.73。
- Swift 真实 Agent 轨迹（`l3prod_*`，≤32K token，holdout 未参与调参）：c8 聚合 high/xhigh 260–275 tok/s，c1 decode 239–328；热续聊（追加真实上一轮答案）c8 cached 129937、TTFT 91 ms、聚合467（冷162）→ KV 增长且缓存命中 ~98.8%。4轮连续续聊 cached 52036/轮、TTFT 94–150 ms、0 errors。长生成自然 stop（off/high/xhigh max4096：gen2446/9495/11010，reasoning 0/5188/7467，agg 339/335/325）。
- 共享 27.5K system prompt 在 reasoning c8 命中 cached192416=7×27488；分支替换最后 user 不命中（无可用 assistant checkpoint），跨会话缓存边界仍是 system 根/assistant 轮。
- 机制复核（temp0）：Swift Draft 默认在 reasoning 下仍明显胜 `--spec 0`（c1 decode 324 vs200；c8 冷 token/dec_ms 53.4 vs41.7；`p4_sw_t0_*`）；nvfp4 与 int8 无显著差异，保留 nvfp4；MR1/2/4/8 cold c8 聚合 145/172/165/183，warm 222/315/297/482，wall 10.5/5.7/6.2/3.3 s → **MR8 冷热均最佳/近最佳，保留静态 MR8**。
- DeepSeek（最终 spec0 + reserve512）：off/high/max c1 聚合 27.2/27.0/28.2、c8 30.1/30.3/31.2 tok/s（CPU/RAM bound，thinking 增 token 近线性增时）；reasoning 占 high/max 约57%；0 errors。真实 L3 两轮续聊 cached18369（98.5–99.6%）、round1 TTFT1.1s、agg28.8–29.4，出现真实 tool_calls；长生成 max2048 reasoning1538、decode33.7 tok/s。
- **Draft 复核**：DeepSeek 相同 high 配置，spec6 c8 wall169.5s/agg21.9 vs spec0 119.5s/agg30.3（c1 接近65.1 vs66.8）；reasoning 下仍保留 spec0（`p4_ds_reason_high_rb104_r512` vs `p4_ds_reason_high_spec0_r512`）。

### 4.2 DeepSeek 稳定性与缓存生命周期

- **稳定性根因**：原 `ram-reserve-mib 2048` 下，DeepSeek rb104 长 reasoning c8 全部 HTTP 500（`RAM critical/low`，`other programs took 6.2–10.9 GiB`；`p4_ds_reason_high`、`p4_ds_reason_max`）；rb100+2048 同样7/8失败（`p4_ds_reason_high_rb100`）。Windows `GlobalMemoryStatusEx` 把 19–23GiB SSD 专家文件缓存计为不可用，运行后可用内存跌破 guard；降低 resident budget 不修复（SSD 读与文件缓存更多）。
- **修复**：保留 `resident-budget-gib 104`、`spec 0`，DeepSeek **`ram-reserve-mib 512`**。off/high/max c1/c8 及 L3/长生成全部 0 errors（free RAM ~500–600MiB 波动但文件缓存可回收）。最终配置采用该值。
- **conversation-cache-mib=0 + disk 32GiB 生命周期**（最终配置，`p4_ds_cache*`）：
  - 16×~8.5K：round0 186.0 s/16/16；round1 24.5 s、cached99.47%、disk_restored15、evicted0/refused0、TTFT 11.7s→0.82s。
  - 32×~8.5K：round0 397.7 s/32/32；round1 49.0 s、cached99.45%、disk_restored32、evicted0/refused0、TTFT 12.6s→0.82s。
  - 16×~6K：round0 332.8 s/16/16；round1 23.5 s、cached99.21%、disk_restored16、TTFT 22.2s→0.79s。
  - 结论：RAM cache=0 时8槽保留最近会话，多余会话按内容落盘并在同 session 续聊恢复；0 失败/0 淘汰/0 refused。文档称多数模型 disk floor 8192，但 DeepSeek 实测6K会话已落盘并恢复（floor<~6037）；可用 `--conversation-cache-disk-min-tokens` 显式设阈值（例：抬至8192可避免短会话落盘；降低可缓存更短会话）。
  - 100 条长会话结果：100/100成功、0 errors（`p4_ds_cache100`，最终配置）：round0墙钟1294.1 s（866,179 prompt token，TTFT中位12.99 s，client wall中位661 s/p95 1236 s），disk_written91/1.00GB；round1墙钟149.3 s、cached866,079（99.45%）、TTFT中位805 ms、agg21.4、disk_restored100、disk_evicted0、refused0/dropped0。
- **模型切换/104 稳定性**：最终服务启动 Swift loaded 后，`POST /v1/load` 切到 DeepSeek（加载约>30 s，轮询健康成功；随后 thinking high 请求 gen19/reason17/decode21.7 tok/s 成功、0错误），再切回 Swift 并完成请求；最终 `/v1/models` 8模型均无 failed、Swift loaded；`D:\basalt\basalt_config.json` 已将 DeepSeek `ram-reserve-mib` 设为512，rb104/spec0。

### 4.3 Swift Prefill 与自适应调度边界

- 服务 prefill（`p4_sw_prefill`，cold）：3.75K/9.2K/18.5K/27.6K prompt = 14.9K/20.4K/22.4K/22.9K tok/s；bench pp16384=17.4K tok/s。≥9K token 服务路径达到/超过微基准；小 prompt 低是 chunk 几何；无显著低成本可消除开销。
- 自适应调度：同口径 temp0 MR 表明 MR8 冷读聚合最高且热轮大幅最高（warm 482 vs 次优315/297/222，wall 3.3 vs 5.7+）；此前把固定小 batch 热轮损失算到动态策略上的估计已更正；没有证据支持动态 active-batch 改造，保留静态 MR8。

### 4.4 极压 1000 独立长请求

Swift `p4_sw_long1000`（1000条独立~8.3K prompt，concurrency500一次性洪峰）：1000/1000成功、0 errors、墙钟620.6 s、prompt 8,333,745 token（服务端 ~13.4K tok/s）、生成32,000 token（32/请求，agg51.6 tok/s、decode中位19.9）、client wall中位166.5 s/p95 535.3 s、队列等待中位165.3 s；Draft接受0.574。缓存峰值 parked543/103.96GB、evictions277、refused0；disk写448次/56.14GB、文件274/34.34GB（顶满32GiB）、disk_evicted174、dropped0、disk_refused*=0。无失败、缓存溢出按LRU有序淘汰。

## 5. 审计与旧结论修正

- Phase III 修正：旧 warmup 具名 session 占槽 bug；旧“无 session 热 8 路关 Draft 更快”是伪影；共享 system/tools 前缀原生可用；用户消息任意共享前缀不共享；DeepSeek 旧“96 优于 104”是低 free RAM 污染，Phase IV 进一步改为 rb104+reserve512。
- `run_workload.py` 修复 warm session id 与追加真实上一轮答案；保存 reasoning_tokens、tool_calls、raw timings、每波增量结果。
- 保留的可控微基准（temperature0、Thinking Off）：Phase II/III 结果不废弃；Phase IV 新增 temp0+Thinking On 机制对照，与生产采样结论一致。
- 已取消/未纳入：`p4_ds_cache16_6k_min1024`、`p4_ds_cache16_nodisk`（为控制总时长取消，未用于结论）；`p4_ds_cache100` 已完成并作为最终结果。

## 6. 最终配置与服务状态

- 最终配置：`basalt/experiments/win11-multi-config.json`（DeepSeek `ram-reserve-mib:512`、rb104、spec0）。
- 最终服务验证：计划任务 Running，`/health` 默认 Swift loaded；8个模型状态无 failed；DeepSeek 加载/推理/切回 Swift 均成功（`final_verify.ps1` 记录）。
- 文档：`basalt/FINDINGS.md` §B.7–§B.10、`basalt/RUNS.md`、`basalt/workloads/README.md`、`basalt/AUDIT.md`（本文）。

## 7. 主要限制与停止理由

- 剩余收益已落入个位数百分比：Draft/KV/MR8/effort 策略均已验证；Swift prefill 无服务/bench 明显差距；动态调度在热轮/real reasoning 下不优于静态 MR8。
- 物理限制：Swift window 固定成本+行数；DeepSeek CPU/RAM+SSD专家读取（~30 tok/s 平台）；27B 16GB 显存；STQ prefill dequant。
- 仍存不确定性：DeepSeek 1000 条全长上下文受时间/CPU 成本限制（100条长会话+Swift 1000长请求已测）；DeepSeek 磁盘 floor 只确认低于~6037 token、未逐token二分；L3 来自少量真实 Pi 会话；未改 C++ 引擎；1000条 DeepSeek短请求历史结果未在 Phase IV 重跑。
