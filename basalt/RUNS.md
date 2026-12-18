# Win11 桌面跑过的 run（目录：哪条跑回答了哪个问题）

本文件只做映射：label → 它回答了什么 → 数字在哪一节。数字只在 `FINDINGS.md`（或
`results/<label>.json`）出现一次，这里不抄。笔记本（WSL2）的 run 在 `FINDINGS.md` §1–§8 内联标注。

## 12 月 18 日 Phase IV（生产 Reasoning、DeepSeek 缓存/预算、边界与 1000 极压）

- Swift reasoning：`p4_sw_l2_{off,high,xhigh}`（L2 c1/4/8）、`p4_sw_l3p_{off,high,xhigh}`（真实 L3 c1/c8 + warm followup）、`p4_sw_l3ho_{high,xhigh}`（holdout）、`p4_sw_eff_{low,high,xhigh}`（effort 验证）、`p4_sw_longgen_{off,high,xhigh}`（自然长生成 max 4096）、`p4_sw_multiturn_high`（4 轮增长）、`p4_sw_sharedsys_high`（共享 system 前缀）。
- Swift 机制复核（temp0 受控）：`p4_sw_t0_{def,spec0,spec4,int8,mr1,mr2,mr4}`；`p4_sw_l3p_high_{spec0,spec4,int8,mr1,mr2,mr4}`（生产采样对照）；`p4_sw_partial_high`。
- Swift prefill：`p4_sw_prefill`（3.7K–27.6K prompt 服务端 prefill）。
- DeepSeek reasoning：`p4_ds_probe`（/props 与 effort 探针）、`p4_ds_reason_{off,high,max}_spec0_r512`（最终配置）、`p4_ds_reason_{off,high,max}` 与 `_rb100`/`_rb104_r512`（预算/guard 稳定性对照）、`p4_ds_l3_{high,max}`、`p4_ds_longgen_max`。
- DeepSeek cache/overload：`p4_ds_cache16`、`p4_ds_cache32`、`p4_ds_cache16_6k_{def,min1024}`、`p4_ds_cache16_nodisk`、`p4_ds_cache100`。
- Swift 极压：`p4_sw_long1000`（1000 条独立 ~8.6K prompt 一次性洪峰）。

## 12 月 18 日 Phase III（审计修正、Session/前缀、并发、物理、Draft、极压）

- `fixsess8_{same,nosess,new}`、`sess1_*`、`mt_*` → §B.9：预热槽位 bug、无 session 自动复用、多轮追加重用。
- `shared_sys_swift*`、`shared_tools_swift_c8fresh`、`shared_swift_{nosess,keepcache,pce8192}_*` → §B.9：跨会话 system/tools 前缀共享与用户前缀限制。
- `curve_fixed_swift_def_32k`、`mrf_swift_mr{1,2,4,8}_c8`、`mrw_swift_mr*`、`l2mr_*` → §B.7/B.9：并发扩展、MR 重复与热轮。
- `l2f_swift_{def,spec0}`、`ho1f_swift_*`、`ho2f_swift_def`、`l3v2_swift_*` → §B.7/B.9：修正后的 L2/L1 holdout/L3 真实轨迹。
- `bench_swift_*`、`bench_stq_default`、`bench_swift_seed1_{dflash2,mtp}`、`l2a_{dflash2,mtp}`、`fn_adapt_*`、`ds_spec{2,4}_clean` → §B.8/B.9：物理瓶颈与 Draft 补充。
- `ds_rb{96,104,108,112}_clean`、`ds32_rb{96,104}` → §B.9：DeepSeek resident-budget 根因与 104 选择。
- `long100f_swift`、`ds_long8_press`、`long50_ds` → §B.9：极压长会话与磁盘缓存/恢复。

## 12 月 18 日 L1 受控工作负载（Swift Draft）

- `l1_swift_def_6k_v2` `l1_swift_spec0_6k_v2` → §B.7：约 1.5–3K 上下文，high/medium/low，c1/c8，draft 开/关。
- `l1_swift_def_32k_v1` `l1_swift_spec0_32k_v1` → §B.7：约 30K 上下文，c1/c8。
- `l1_swift_def_32k_warm128` `l1_swift_spec0_32k_warm128` → §B.7：32K 热前缀（稳定 session）8 路，128 输出。
- `l1_swift_def_32k_curve` → §B.7：32K 并发 1/2/4/8 扩展曲线。
- `l1_swift_32k_mr{1,2,4}_c8`（mr8 复用 `l1_swift_def_32k_v1`）→ §B.7：8 条积压下 max-running 对照。

## 12 月 18 日系统化研究（L1 v2 / L2 / L3 / 极压 / 调优）

- `kv_swift_{nvfp4,int8}_32k`、`swq_kv_{nvfp4,k8v4,k8v5}` → §B.8：KV 格式。
- `draft_swift_{spec4,spec16,mtp}`、`warm128_nosess_swift_{def,spec0}` → §B.8：Draft 窗口/算法与无 session 现象。
- `l1_{qwen4,stq,fn_iq1}_def_32k`、`l2_{swift,fn_iq1,ds,qwen4}_*`、`l3_swift_*`、`ho_l1_swift_*` → §B.8：模型/数据分布/Holdout。
- `l2_ds_rb{96,104}_json`、`tuning_swift_{ple_ram,p16k}`、`fn_pf*_quick`、`test27b_*`、`long100_swift_cold_warm`、`cache_switch_swift_qwen4` → §B.8：内存/参数/27B/极压/切换。
- `l1_swift_def_32k_v2_shared` `_shared_c1` → §B.8：共享前缀/混批。

## 12 月 18 日多模型与 v0.8.0 修复

- `mm_*_default` → §B.6：7 个 D: 模型的 1/8 路 32K 冷读/热轮/短提示基线。
- `mm_swift_dflash2` `mm_swift_spec0_cold` `mm_fn_iq1_spec0` `mm_ds_draft6` → §B.6：draft 对单流与 8 路的影响。
- `mm_queue_swift_1000_before_patch` / `_after_patch`、`mm_queue_deepseek_100_after_patch` → §B.6：极压排队与 prompt guard。

## 12 月 14 日复核

- win11_audit_dec14、hot_q4_100、hot_q4_guard、hot_q4_mix → §B.1，旧崩溃、旧压力测试的实际长度及单 token 突发。
- hot_fn16 → §B.2，追加历史、短决策的执行并发。
- hot_ds8 → §B.3，改写后缀的复用情况，第三行主动中止。

## Qwen3.8-Flash-Next（脚本 `experiments/win11-run.py`）

| label | 回答了什么 | 数据 |
|---|---|---|
| `d_fn_smoke` | 单流基线、启动成本 | §B.2 |
| `d_fn_int8_s8` | 8 槽能否覆盖典型负载（含两轮复用） | §B.2 |
| `d_fn_int8_s16` | 16 槽是否更快 | §B.2 |
| `d_fn_int8_s32_dec` | 32 槽是否更快；冷 32×32K | §B.2 |
| `d_fn_int8_s32_hot` | 32 槽的复用与 `hot8` | §B.2 |
| `d_fn_int8_s16_cc` | RAM 缓存 8 GiB + 16 槽（预算不足） | §B.2 |
| `d_fn_q40_s8` `d_fn_q40_s16` `d_fn_q40_s32` | q4_0 的 prefill 代价与 decode 收益 | §B.2 |
| `p_fp16_s8` `p_int8_s8_r400` `p_int8_s8_ctx64k` | KV 上限从哪来（格式 / 预留 / 逻辑上限） | §B.2 |
| `d_fn_seq16_ctx32k_ramonly` | RAM 缓存 8 GiB 不够用 | §B.2 |
| `d_fn_seq16_ram40g` | RAM 缓存给足（40 GiB）就 100 % | §B.2 |
| `d_fn_seq16_ctx32k` `d_fn_seq16_diskonly` | 磁盘层恢复成本、跨重启 | §B.2 |
| `d_fn_seq32` `d_fn_seq32_disk` | 32 条超显存时有无磁盘层 | §B.2 |
| `d_fn_wide32_int8` `_idle` `_sess` | 同时到达 vs 串行；空闲 30 s；session 的影响 | §B.2 |
| `d_fn_wide32_q40` | 无磁盘层时靠 q4_0 拼容量 | §B.2 |
| `d_fn_roll32w2` `_w8` `_w16` | 32 条驻留、不同在手数（停泊 0） | §B.2 |
| `d_fn_roll32w16_cbm8g` | 同上，停泊 8 GiB | §B.2 |
| `d_fn_roll32w16_park32g` | 同上，停泊 32 GiB（命中 100 %） | §B.2 |
| `d_fn_roll100w16` | 100 条驻留、16 在手、停泊 0 | §B.2 |
| `d_fn_roll100w16_park60g` | 100 条驻留、停泊 60 GiB（判定目标形态） | §B.2 |

## DeepSeek-V4.1-Flash

| label | 回答了什么 | 数据 |
|---|---|---|
| `d_ds_fp8_s32` | 32 槽 + 1M + 默认预留为何起不来请求 | §B.3 |
| `d_ds_fp8_s8_r8g` | 8 槽 + `--ram-reserve-mib 8192`：速度、命中、续聊 | §B.3 |
| `ds_ctx256k_s8` | KV 池尺寸与 `ceiling` 的含义 | §B.3 |

## Qwen4-35B-A3B（更早，`win11-agent.py` / `win11-capacity.ps1` / `win11-cache-pressure.py`）

| label | 回答了什么 | 数据 |
|---|---|---|
| `win11_s8_ctx65536_int8` `win11_s32_ctx1048576_int8` `win11_s32_ctx1048576_q4_0` | 三种启动形态的 ceiling | §B.1 |
| `win11_agent_s32_ctx1048576_q4_0` | 1/8/32 路 32K 冷读与续聊 | §B.1 |
| `win11_agent_s32_ctx1048576_q4_0_long` | 单条近 1M | §B.1 |
| `win11_agent_s8_ctx1048576_q4_0` `win11_agent_s8_ctx65536_int8` | 8 槽两形态 | §B.1 |
| `win11_cache_pressure_64g` `_70g` `_96g` | 512/448/512 条短 会话的 RAM 缓存压力与 recall | §B.1 |
| `win11_cache_pressure_64g_branches` | 含分支的会话（只跑到 canary） | §B.1 |
| `win11_park0_q4` `win11_park16g_q4` `win11_ple_ram_q4` | 停泊关 / 16 GiB / `--ple-io ram` | 各 JSON |
| `refresh072_*` `edge_*` `vision*` | 0.7.2 回归、扩展复核、视觉 | WSL2 回归补充 |

## 作废（文件已删，或标了不再引用）

| what | 原因 |
|---|---|
| `d_fn_int8_s32` | 跑挂、`rows` 为空；控制台里的 p8=30.75 被前序小 N 预热污染 |
| `d_fn_seq16_ramonly_probe` | 端口 8082 被后台任务占用，探针连到别的实例 |
| `d_fn_wide32_int8_gap` | gap 没排在第二波之后，无有效数据 |
| `p_int8_s1` `p_int8_s8_r2000` `ds_ctx256k_s32` | 引擎未到 READY |
| `fn_seq100_disk`（第一次） | 被上面的探针污染后 kill |
