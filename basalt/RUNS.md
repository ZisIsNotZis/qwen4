# Win11 桌面跑过的 run（目录：哪条跑回答了哪个问题）

本文件只做映射：label → 它回答了什么 → 数字在哪一节。数字只在 `FINDINGS.md`（或
`results/<label>.json`）出现一次，这里不抄。笔记本（WSL2）的 run 在 `FINDINGS.md` §1–§8 内联标注。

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
