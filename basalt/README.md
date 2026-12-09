# basalt — 怎么跑

> **本文回答**：装什么、下什么、怎么起服务、怎么跑基准、文件在哪。
> **本文不回答**：跑多快、为什么这样配（→ [`FINDINGS.md`](FINDINGS.md) 与 [`../MODEL.md`](../MODEL.md)）。

引擎源码 `~/basalt`（git `c8a5f32`），二进制在 `~/basalt/bin/{basalt,basalt-bench,basalt-probe}`。

## 一次性准备

```bash
# 1. 构建（只编 qwen4exp；24 线程约 2 分钟）
cd ~/basalt && cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp
cmake --build build -j20

# 2. Python server 依赖（本机 ~/.venv 原本缺 regex，缺了 server 起不来）
uv pip install --python ~/.venv/bin/python regex

# 3. 32 GiB pack → 全局 HF 缓存（断点续传；为何不用裸 `hf download` 见文件头注释）
cd ~/qwen4/basalt && ./download.sh
```

## 起服务

```bash
./start.sh                                   # 默认 8 slots × 64K + PREFILL=8192 + CPOOL=1024 + RAM/VRAM 预留（推荐）
LANES=8 CTX=32768 ./start.sh                 # 8 路 32K
LANES=8 CTX=8192  ./start.sh                 # 8 路短上下文
LANES=1 CTX=131072 ./start.sh                # 单路 128K（超过 CTX 的请求会被引擎拒绝，不截断）
KV=k8v4 ./start.sh                           # 更小的 KV cell：prefill 掉 30%+，FINDINGS §5.3
CONV=8192 ./start.sh                         # 停泊会话；本机 RAM 只够 ~5 条 32K，净零（FINDINGS §4.2）
SPEC=16 ./start.sh                           # 更宽的草稿窗口：conv/prose +6%，struct −2%，32K −4%（FINDINGS §3.1）
VRAM_RESERVE=700 ./start.sh                  # 引擎默认值：32K decode 掉 18%（FINDINGS §5.6）
WARM=1 ./bench.py ...                        # 需要冷页缓存对照时打开 bench 的整包预热
```

引擎参数（`--kv`、`--prefill` …）与 server 参数（`--max-running`、`--port`）写在同一行，server 自己分开。
`bin/basalt --help` 是引擎的，`basalt serve --help` 是 server 的。

## 基准

```bash
./bench.py --label basalt_x --flags "--kv int8 --prefill 8192 --max-context 65536 --max-running 8" \
  --scen c1_short,c1_32k,c8_short,c8_32k,c8_64k_x
./bench.py --label basalt_y --no-server --scen copy1,resume      # 复用已起的服务
./experiments/ladder{1..10}.sh                                   # FINDINGS 里每一行的原样复现
```

`bench.py` 与另两条赛道共用同一份 `../ninfer-all/prompts.json` 与同一套口径（见 `../AGENTS.md`）。
多轮有两个形态：`conv4t`（messages 带 assistant 角色，真实 agent 发法）与 `conv4a_s/conv4b_s`
（把回复拼进 user 文本）——两者差 6 倍，见 `FINDINGS.md` §4。

## 文件

| 文件 | 用途 |
|---|---|
| `start.sh` | 起服务（`LANES` / `CTX` / `KV` / `PREFILL` / `PLE` / `SPEC` / `DRAFTER` / `EXTRA` …） |
| `bench.py` | 起停服务 + 场景 + 逐请求 timing → `results/<label>.json`、`logs/<label>.log` |
| `download.sh` | 32 GiB pack 的并行 range 下载 + sha256 + 入 HF 缓存 |
| `experiments/{chunk,limits,kvfmt,conv,turns,wide,final}.sh` | 2026-12-08 那一轮的单变量实验，每个对应 FINDINGS 的一节 |
| `results/` · `logs/` | 原始证据 |
| `FINDINGS.md` | 本赛道唯一的事实来源 |
