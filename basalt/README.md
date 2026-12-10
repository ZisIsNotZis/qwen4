# basalt — 怎么跑

> **本文回答**：装什么、下什么、怎么起服务、怎么跑基准、文件在哪。
> **本文不回答**：跑多快、为什么这样配（→ [`FINDINGS.md`](FINDINGS.md) 与 [`../MODEL.md`](../MODEL.md)）。

引擎源码 `~/basalt`（git `c8a5f32`），二进制在 `~/basalt/bin/{basalt,basalt-bench,basalt-probe}`。

## Win11 桌面

在目标机 PowerShell 启动日用基线。引擎、cuBLAS DLL 和 Python 依赖位于桌面的 `basalt` 目录。

```powershell
Set-Location "$env:USERPROFILE\Desktop\basalt"
.\bin\basalt.exe serve ..\qwen4_35b_a3b --python .\runtime\python.exe --host 127.0.0.1 --port 8080 --alias qwen4 --max-running 8 --max-context 65536 --kv int8 --prefill 8192 --checkpoint-pool-mib 1024 --spec 8 --drafter dflash2
```

容量探针 [win11-capacity.ps1](experiments/win11-capacity.ps1) 直接读取引擎的最终 KV ceiling。HTTP 复现用 [win11-agent.py](experiments/win11-agent.py) 和仓库的 `ninfer-all/prompts.json`，两者复制到桌面 Basalt 目录。场景和已验证容量见 [FINDINGS.md](FINDINGS.md)。

日常也需要接收超长请求时，同一命令改为 `--max-context 1048576 --kv q4_0`，保留 8 个活跃槽。Windows 的 PowerShell 若禁用脚本，可直接使用上面的启动命令和 Python 实验脚本。

桌面 Win11 已注册计划任务 `Basalt Qwen4 at startup`，以 `SYSTEM` 在开机时运行 `Desktop\basalt\start-at-boot.cmd`。该脚本使用当前桌面文件名 `qwen4_35b_a3b.basalt`，日志追加到 `Desktop\basalt\startup.log`。任务监听 TCP 8080，API 需要配置的密钥。

开机脚本带 `--cors-origin null`，供直接打开的本地 HTML 访问 `/v1/` API。Windows 部署的 `serve/security.py` 在 `origins_of` 中允许 `x == "null" and key == "--cors-origin"`，现有 CORS 响应逻辑负责回显该来源。升级覆盖服务端 Python 文件后，需确认新版接受这个参数。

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
