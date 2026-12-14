# Qwen4-35B-A3B 笔记本推理研究

在 RTX 5080 Laptop 16 GB、WSL2 上比较 Basalt、Ninfer 和 llama.cpp。研究问题不是哪个量化跑分最高，而是：**固定一套常驻配置，能否兼顾带图的长会话、冷读、热续聊与偶发并发？**

- **结论**：[选型与证据边界](SELECT.md)。本机以八路 32K 为典型，先保留已验证的常驻配置；短历史频繁换图和长历史续聊不是同一种负载。
- **方法**：[从资源预算推参数](MODEL.md)。分别核算固定权重、临时工作区、专家与可复用会话状态；用独立启动的典型点及越界点校准。不要把速率之和当整批吞吐，也不把不同发布方的质量指标拼成统一排名。
- **先复核，再重跑**：在仓库根目录运行 `python3 tools/mktable.py --check` 和 `python3 tools/mktable.py --verify`，从提交的 JSON 重算已有表，无需 GPU 或权重。重新测量需要本机引擎、匹配工件和负载样本；本仓库不分发模型权重、原始提示语料或完整运行日志。

## 文档树（每份文件只有一个职责）

```
AGENTS.md          任务书 + 本机操作规矩 + 环境事实     ← 根，唯一基准
│
├─ MODEL.md        引擎模型：资源方程、容量判据、吞吐判据、怎么从机器数字推出配置
├─ SELECT.md       决策树：给定质量容忍/并发/上下文，选哪个引擎+工件+配置
├─ QUALITY.md      质量轴：三家发布方的公开数据、指标定义、不可横比规则
│
├─ basalt/         Basalt 赛道
│   ├─ README.md      怎么跑（脚本、命令、目录）
│   ├─ FINDINGS.md    唯一的性能事实来源：配置、实测、被推翻的假设、限制
│   └─ RUNS.md        Win11 台的 run 索引：每行只记"问什么/结果"，flags 在 JSON
├─ ninfer-all/     NInfer 赛道
│   ├─ README.md      怎么跑
│   └─ REPORT.md      唯一的性能事实来源
└─ llama.cpp/      llama.cpp 赛道（对照，已结案）
    ├─ README.md      怎么跑
    └─ FINDINGS.md    唯一的性能事实来源
```

**归属规则**：一个数字只写一处。**原始测量**在对应对赛道的 `REPORT.md` / `FINDINGS.md`；
**由测量推出的系数与方程**在 `MODEL.md`（并标注它来自哪条 `label`）；**派生比较**（比值、排序）
在 `SELECT.md`；**质量**在 `QUALITY.md`。其余文件只做指针。

## 按问题找入口

| 我要知道 | 去哪里 |
|---|---|
| 这个课题的目标、约束、机器事实、操作规矩 | [`AGENTS.md`](AGENTS.md) |
| 为什么某个参数是这个值、换张卡/换个 pack 怎么重算 | [`MODEL.md`](MODEL.md) |
| 我该用哪个引擎、哪个量化档、哪套参数 | [`SELECT.md`](SELECT.md) |
| 各档质量差多少、这些数字可不可比 | [`QUALITY.md`](QUALITY.md) |
| Basalt 在本机到底多快、哪些配置起不来、为什么 | [`basalt/FINDINGS.md`](basalt/FINDINGS.md) |
| NInfer 在 IQ1_S / IQ3_XXS / IQ4_XS / GSQ IQ3_S 上的包络 | [`ninfer-all/REPORT.md`](ninfer-all/REPORT.md) |
| llama.cpp 的结论与它为什么不适合本课题 | [`llama.cpp/FINDINGS.md`](llama.cpp/FINDINGS.md) |
| 某一行数字的原始 JSON | 该赛道的 `results/<label>.json`（每张表的 row 都标了 label） |

## 名词表（只在此处定义）

| 词 | 含义 |
|---|---|
| 工件 / artifact / pack | 某引擎的原生权重文件：NInfer 的 `<name>-ninfer-v3.ninfer`、Basalt 的 `.basalt`、llama.cpp 的 `.gguf` |
| 量化档 | 同一权重的不同精度版本（`UD-IQ1_S`、`GSQ IQ3_S`、`UD-IQ3_XXS`、`UD-IQ4_XS`、`UD-Q4_K_M`、`NVFP4`），不可通约 |
| `GSQ` / `RCO` | ISTA-DASLab 的量化算法与按预算分配精度的搜索；与 Unsloth 的 `UD-*` 是不同工具链 |
| lane / slot | 一条并发请求 / 服务端的一个会话槽；`--max-concurrency`（NInfer）、`--max-running`（Basalt）、`-np`（llama.cpp）是槽数 |
| KV 池 | 服务端预分（NInfer、llama.cpp）或弹性增长（Basalt）的 KV 存储，单位 token/位置 |
| pinned / 锁定内存 | 页锁定主机内存。本机 CUDA 页锁定预算受主机内存及驱动约束；不能用 shell 的 `ulimit -l` 推出 CUDA 上限，见 `MODEL.md` |
| 专家缓存 | 显存里放路由专家（MoE 的 8/256）的空间；命中率决定 decode 速度 |
| MTP | 模型自带的 1 层多 token 预测头；NInfer `--spec mtp`、Basalt `--drafter mtp`、llama.cpp `--spec-type draft-mtp` |
| DFlash2 | RadixArk 的外挂块式 drafter（一次起草 7 个 token）；NInfer 需附到工件、Basalt 包内自带、llama.cpp 需转 GGUF 后 `--spec-type draft-dflash2` |
| suffix / context lookup | 从当前序列自身的重复片段起草（不需模型）；Basalt `--suffix-draft` 默认开，NInfer `--lookup-ngram` |
| 聚合 tok/s | `Σ 生成 token / 墙钟`，含 prefill 与排队；短场景会被 TTFT 拉低 |
| 每流 decode | 服务端 `timings.predicted_per_second`，不含排队；**与聚合不是同一个量** |
| TTFT | 首 token 时间。报告用服务端 `prompt_ms`（不含排队）；并发场景的客户端等待更大 |
| `cache_n` | 本次请求命中已有前缀的 token 数；>0 说明这一行不是冷启动 |

## 三条命令

```bash
cat AGENTS.md                       # 根：目标、约束、机器事实、操作规矩
cat SELECT.md                       # 选型与配置

cd basalt    && ./download.sh && ./start.sh     # 8 slots × 64K，:8080
cd ninfer-all && ./start.sh                     # 8 lanes × 64K，:8080
cd llama.cpp && PORT=8081 ./start.sh            # 对照，:8081
```

三条赛道的 `bench.py` 共用同一份 `ninfer-all/prompts.json` 与同一套口径（见 `AGENTS.md` 的
"一次测量的规矩"），所以跨赛道的数字可以并排看——但要连着质量档一起看。
