# basalt — 怎么跑

> **本文回答**：装什么、下什么、怎么起服务、怎么跑基准、文件在哪。
> **本文不回答**：跑多快、为什么这样配（→ [`FINDINGS.md`](FINDINGS.md) 与 [`../MODEL.md`](../MODEL.md)）。

WSL2 本机引擎：`~/basalt`（0.7.1，git `03718b9`），二进制 `~/basalt/bin/{basalt,basalt-bench,basalt-probe}`。
Win11 桌面：`D:\basalt`（0.8.0，原生 Windows 构建），二进制 `D:\basalt\bin\basalt.exe`。

## Win11 桌面

目标机 `admin@<basalt-host>`，目录 `D:\basalt`，引擎 **0.8.0**。服务仍由计划任务 `Basalt Qwen4 at startup` 以 SYSTEM 运行；当前入口与日志是 `D:\basalt\start-at-boot.cmd` 和同目录 `startup.log`，端口 8080，沿用既有 API key。服务停机时用 PowerShell 启动：

```powershell
Start-ScheduledTask -TaskName 'Basalt Qwen4 at startup'
Get-Content D:\basalt\startup.log -Tail 12
```

0.8.0 支持在 `--config FILE`（形如 `{"version": 2, "engine": {...}, "models": [...], "server": {...}}`）里配置多个模型：同一 server 进程按请求的 `model` 别名自动换 engine，网页控制台（`http://<host>:8080/`）的模型菜单可逐个加载/卸载/休眠。单卡机器必须 `max-loaded-models: 1`；切换是卸载当前模型再加载另一个，不是同时驻留，也不重启 server。模型切换会丢 RAM 中未落盘的会话，保留会话需要 `conversation-cache-disk-mib`；两个模型不能共用同一个 `conversation-cache-dir`。Windows 不支持 `model-cache-mib` 内存停泊。详见引擎 `docs/configuration/models.md`、`docs/console.md`、`docs/running.md`。

客户端保留完整 messages 和原始 assistant 回复，给每个工作流稳定的 session_id。单 token 决策尽量把固定长材料与变化指令分开，核查 cache_n。
当前多模型配置是 `D:\basalt\basalt_config.json`（本地存档 [`experiments/win11-multi-config.json`](experiments/win11-multi-config.json)），8 个 D: 模型按别名配置，默认加载第一个 Swift；仪表盘/网页模型菜单可加载或卸载。桌面结论见 [FINDINGS §B](FINDINGS.md#b0-机器工件放置)。早期 Desktop 目录、笔记本启动脚本和 0.7.2 的 `p2/prompt-guard.py` 都不再用于 0.8.0；0.8.0 的 held-prompt 并发修复改为 [`experiments/win11-prompt-guard.py`](experiments/win11-prompt-guard.py)（目标 `serve/engine/process.py` 与 `process_batch.py`，见 FINDINGS §B.6）。

复现时将 [win11-run.py](experiments/win11-run.py) 放在 `D:\basalt\p2\hot-probe.py`；多模型基准客户端是 [`experiments/win11-multi-probe.py`](experiments/win11-multi-probe.py)（远端 `p2\mm-probe.py`），排队极压工具是 [`experiments/win11-queue-test.py`](experiments/win11-queue-test.py)（远端 `p2\queue-test.py`）。其余说明：，工作目录 `D:\basalt`，沿用 prompts.json；也可以用桌面已有的 `p2/hot-probe.py`（支持 `--existing`、`--flags`、`--pack`、`--scen`、`--label`）。临时实例只在 GPU 空闲时用，运行参数从相应 JSON 的 pack、label、scen、flags 读取，换新 label，去掉自动追加的 `--host` 和 `--port`。`--existing` 仅向已就绪的服务提交请求，不启停进程。结果落盘到 `p2/results/标签/result.json`，server.log 留在测试目录。旧日志汇总在桌面目录执行 [win11-audit.ps1](experiments/win11-audit.ps1)。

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
LANES=1 CTX=131072 ./start.sh                # 单路 128K（实测起得来；超过 CTX 的请求会被引擎拒绝，不截断）
LANES=1 CTX=262144 ./start.sh                # 引擎允许到 1M；本机只验证到 128K（FINDINGS §5.8）
LANES=16 CTX=8192 ./start.sh                 # 更多短流（16×32K 实测比 8×64K 慢，FINDINGS §3）
KV=k8v4 ./start.sh                           # 更小的 KV cell：prefill 掉 30%+，FINDINGS §5.3
CONV=8192 ./start.sh                         # 停泊会话；本机 RAM 只够 ~5 条 32K，净零（FINDINGS §4.2）
SPEC=16 ./start.sh                           # 更宽的草稿窗口：conv/prose +6%，struct −2%，32K −4%（FINDINGS §3.1）
VRAM_RESERVE=700 ./start.sh                  # 引擎默认值：32K decode 掉 18%（FINDINGS §5.6）
WARM=1 ./bench.py ...                        # 需要冷页缓存对照时打开 bench 的整包预热
# 给别人用：
HOST=0.0.0.0 API_KEY=... ./start.sh          # 对外听；server 要求一把 key
PAYLOAD=512 FIT=1 ./start.sh                 # 请求体上限 512 MiB；超上下文时截 max_tokens 而不是 400
```

`LANES` / `CTX` 是**唯二**的形状旋钮，其余参数不动。它们不是引擎限制：`--max-context` 8192..1048576、
`--max-running` 1..64（上限清单与源码位置：`FINDINGS.md` §5.8）。真正约束是乘积——int8 每位置 12.6 KiB，
本机弹性池约 52 万格，`LANES × CTX` 超过它时 `start.sh` 会警告（池装不下就不保证每槽同时到 CTX；
预算方程在 `../MODEL.md` §1.1）。`LANES=0` 表示不给 `--max-running`，用引擎默认的 1 槽。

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
| `start.sh` | 起服务（`LANES` / `CTX` / `KV` / `PREFILL` / `PLE` / `SPEC` / `DRAFTER` / `PAYLOAD` / `FIT` / `HOST` / `API_KEY` / `EXTRA` …） |
| `bench.py` | 起停服务 + 场景 + 逐请求 timing → `results/<label>.json`、`logs/<label>.log` |
| `download.sh` | 32 GiB pack 的并行 range 下载 + sha256 + 入 HF 缓存 |
| `experiments/{chunk,limits,kvfmt,conv,turns,wide,final}.sh` | 2026-12-08 那一轮的单变量实验，每个对应 FINDINGS 的一节 |
| `results/` · `logs/` | 原始证据 |
| `FINDINGS.md` | 本赛道唯一的事实来源 |
