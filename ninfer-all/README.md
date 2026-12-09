# ninfer-all — 怎么跑

> **本文回答**：起服务、跑基准、批量脚本、文件在哪。
> **本文不回答**：跑多快、每个 flag 为什么这样（→ [`REPORT.md`](REPORT.md) 与 [`../MODEL.md`](../MODEL.md) §2）。

引擎：`ninfer-serve` 2026-12-06.7，二进制 `/home/z/ninfer-all/build/apps/ninfer-serve`；
工件在 `/home/z/ninfer-all/models/`（软链到全局 HF 缓存）。

## 起服务

```bash
./start.sh                                   # 8 lanes × 64K，IQ1_S（最快档）
MODEL=/home/z/ninfer-all/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer ./start.sh   # GSQ IQ3_S 档
LANES=16 CTX=32768 SPEC=none ./start.sh      # 16 lane × 32K，无投机
LANES=1 CTX=131072 ./start.sh                # 单 lane 长上下文
HOST_CACHE=1024 ./start.sh                   # pinned 会话镜像预算（默认 512）
NGIO=buffered ./start.sh                     # n-gram I/O；默认按工件体积自动（≥15 GiB 用 direct）
PREFILL_CHUNK=2048 ./start.sh                # 提示分块；默认 4096（文档给磁盘专家的值，2048 慢 14–24%）
```

`start.sh` 的 `LANES × CTX` 同时决定 `--kv-capacity`（引擎会把它钳到 `max_concurrency × max_context`）。

## 基准

```bash
./bench.py --label demo --flags "<与 start.sh 相同的 flags>" \
  --scen c1_short,c8_short,c1_32k,c8_32k
./bench.py --label demo2 --no-server --scen c1_64k,resume    # 复用已起的服务
./experiments/evict.py <工件...>            # 清页缓存（bench 自己会预热目标工件）
```

批量脚本（每条对应 `REPORT.md` 的一节）：

| 脚本 | 做什么 | 对应 |
|---|---|---|
| `experiments/runs20-23.sh` | 三档 × 场景、8×64K 全冷、host-cache 对照 | §1、§3.1、§6 |
| `experiments/runs25.sh` | GSQ IQ3_S：buffered vs direct + IQ1_S 同日对照 | §6.1 |
| `experiments/runs26.sh` | GSQ IQ3_S + DFlash2 4 草稿 | §6.2 |
| `experiments/runs27.sh` | copy1：IQ1_S / GSQ × MTP / context lookup | §6.2 |
| `experiments/runs28.sh` | GSQ IQ3_S 8×64K 全冷 | §6.1 |
| `experiments/diskwarm.sh` | 单档 c1_32K ×2 + 真实磁盘读字节数 | §3.1 |

## 文件

| 文件 | 用途 |
|---|---|
| `start.sh` | 服务启动（`LANES`/`CTX`/`KV`/`SPEC`/`DRAFT`/`HOST_CACHE`/`NGIO`/`MODEL`） |
| `bench.py` | 起停服务 + 场景 + 逐请求 timing → `results/<label>.json`、`logs/<label>.log` |
| `prompts.json` | 32×32K、3×60K、20×512、29983 token 公共前缀 —— 三条赛道共用这一份 |
| `sweep.py` / `lanes.py` / `ctx_test.py` / `table.py` | 快速筛选 / 对已起服务压并发 / 长度扫描 / 结果表 |
| `experiments/` | 批量脚本与 `evict.py` |
| `results/` · `logs/` | 原始证据 |
| `REPORT.md` | 本赛道唯一的事实来源 |
