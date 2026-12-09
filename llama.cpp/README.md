# llama.cpp — 怎么跑

> **本文回答**：起服务、换模式、文件在哪。**不回答**：跑多快（→ [`FINDINGS.md`](FINDINGS.md)）。
> 量化档只保留 UD-IQ2_XXS 与 UD-IQ3_XXS 两个候选，其余不再测。

llama.cpp 1.1.0-dev `59b7165`，Unsloth **UD-IQ3_XXS**，16 GB RTX 5080 Laptop / WSL2。

> **状态：已结案。** 数字与结论只在 [`FINDINGS.md`](FINDINGS.md)。本目录保留为可复现对照。

```bash
./start.sh                 # 8 槽 × 64K（默认）
MODE=agent ./start.sh      # 16 槽 × 32K（多短会话）
PORT=8081 ./start.sh       # 换端口
RETENTION=1 ./start.sh     # 额外把被淘汰会话的 KV 留在主机内存
WATCH=0 ./start.sh         # 关掉自动重启包装
```

OpenAI 兼容客户端即可，`/v1/chat/completions`。模型默认先思考：一次编码提问可能先花
600+ token 在 `reasoning_content`，`"max_tokens"` 给足，或
`"chat_template_kwargs":{"enable_thinking":false}` 关掉。

端点：`/v1/chat/completions`、`/completion`、`/v1/completions`、`/slots`、`/metrics`、`/health`、`/props`。
多轮复用：**命中的是整个前缀才会免 prefill**。同一会话同一槽位重现（resume）很便宜；但把新观察
追加到 32K 对话后面会重读整段（`FINDINGS.md` §5 实测：追加 22 token 重读 32 018）。

## 文件

| 文件 | 用途 |
|---|---|
| `start.sh` | 服务（`MODE`/`PORT`/`RETENTION`/`WATCH`/`EXPERT_CACHE_MIB`/`THREADS`） |
| `bench.py` | 可复现基准：起服务 → 预热 → 跑场景 → 采 GPU/CPU/RAM/磁盘遥测 → `results/*.json` |
| `make_prompts.py` | 用服务 `/tokenize` 二分生成 token 精确的 `prompts.json` |
| `probe_vram.py` | 给定参数组合测稳态显存 |
| `prompts.json` | 32×32K、3×60K、20×512、29 983 token 公共前缀 |
| `FINDINGS.md` | 实测数字、决策与理由、失败项（本赛道的 SSOT） |
| `results/` | 每次运行的原始 JSON |

## 基准

```bash
PORT=8081 python3 bench.py --config svc64 --scenarios c1_32k,c8_32k,resume,extend   # 8 x 64K, matches start.sh
python3 bench.py --config svc --scenarios c1_32k,c4_32k,c8_32k,c16_32k              # 16 x 32K (the curve in FINDINGS §5)
python3 bench.py --config svc64 --scenarios all
```

32K 场景按并发数切片，彼此不重叠；短场景（`c1..c16_short`）有意共用同一批前缀，`shared4`/`resume`
也刻意复用——这三类不是冷启动，读表时看 `prompt_n`。逐请求记录 TTFT、prompt token、
prefill tok/s、decode tok/s 与完整 token 间隔序列（用于发现停顿）；每次运行记录聚合 tok/s
和 GPU 显存/利用率/功耗、CPU%、swap、磁盘读、major fault 的 min/mean/max。
