# 质量轴：只用发布方公开数据

> **本文回答**：每个候选量化档公开的质量数字、它的指标是什么、能和什么比、不能和什么比。
> **本文不回答**：性能（各赛道 `REPORT.md` / `FINDINGS.md`）、选型（`SELECT.md`，其中"哪些档被排除"的决策也在那里）。

本机不做质量评测（无预算，且 `ninfer-perplexity` 在本 build 对该模型崩溃）。

规则：

- 一个数字只写一处：本文件是质量数字的唯一出处，赛道文档引用它、不复制它。
- **不同发布方、不同指标不可直接比较**（KLD、top-1、11 集准确率、5 基准任务平均，各有自己的参考与数据集）。
  表里给出"同一发布方、同一指标"的分组，跨组只能看"相对基线掉了多少"这一粗略量级。
- 没有公开数字的档就写"发布方未公布"，不猜。

## 1. Unsloth UD-*（GGUF，IQ4_NL n-gram 表）

来源：<https://unsloth.ai/docs/models/qwen4>，Qwen4 GGUF 量化表（11 个评测集，对 BF16 参考）。
指标：`Mean KLD`（对 BF16 的平均 KL）、`Top-1`（与 BF16 首 token 一致率）、`Accuracy vs BF16`（11 集准确率，括号为相对 BF16 的百分点差）。
表里的 pp4096 / tg128 是 Unsloth 自己的机器（非本机），**不要引用为本机性能**。

| 档 | GGUF 大小 | Mean KLD | Top-1 | Accuracy vs BF16 |
|---|---:|---:|---:|---:|
| UD-IQ1_S | 7.6 GB | **0.3008** | **80.10%** | **89.6%（−5.8 pt）** |
| UD-IQ2_XXS | 9.5 GB | 0.1935 | 84.00% | 93.6%（−1.8） |
| UD-IQ2_S | 11.6 GB | 0.1312 | 86.80% | 94.7%（−0.7） |
| UD-IQ3_XXS | 14.4 GB | 0.0760 | 89.96% | 94.8%（−0.5） |
| UD-IQ3_S | 15.7 GB | 0.0664 | 90.66% | 94.7%（−0.7） |
| UD-IQ4_XS | 17.7 GB | 0.0532 | 91.83% | 95.2%（−0.1） |
| UD-Q4_K_M | 20.4 GB | 0.0387 | 93.20% | 94.4%（−0.9） |

**读法（重要）**：IQ1_S 的代价不是"2.2% 困惑度"，而是 **11 集准确率 −5.8 个百分点、top-1 掉 10 个点、
KLD 是 IQ3_XXS 的 4 倍**。IQ3_XXS 与 IQ3_S 在噪声内同级（−0.5 / −0.7），IQ4_XS 几乎无损（−0.1）。
这改变了"用 1 个 PPL 点换 2–3 倍吞吐"的旧说法——那组数字（IQ1_S +2.2%、GSQ IQ3_S +1.1%）在仓库里
**没有可指认的来源**，已从 `ninfer-all/REPORT.md` 删除。

局限：Unsloth 未公布该表的评测集构成细节；KLD/top-1 是 teacher-forced 单 token 指标，不等于 agent 任务成功率；
`Accuracy vs BF16` 是 11 集平均，单项波动更大。

## 2. ISTA-DASLab GSQ-RCO（GGUF，3.00–3.50 bpw）

来源：<https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF>，README 的 Quality 一节。
指标：5 个 agent 基准（AIME25、GPQA-Diamond、Terminal-Bench 2.1、DeepSWE 等）任务平均分，基线是 BF16 模型的 75.91。

| 档 | bpw | 文件 | 任务平均 | 相对基线 |
|---|---:|---:|---:|---:|
| GSQ-RCO IQ3_XXS | 3.25 | 14.03 GB | 76.08 | **100.2%** |
| GSQ-RCO IQ3_S | 3.50 | 15.11 GB | 74.67 | **98.4%** |
| GSQ-RCO Q2_K_XL | 3.00 | 12.9 GB | ~72.9 | 96.0% |
| GSQ-RCO IQ2_S | 2.75 | 11.9 GB | ~72.3 | 95.3% |

发布方自己指出 IQ3_XXS 与 IQ3_S 的差在噪声内（AIME25 一题 0.33 分，标准误约 2 分；Terminal-Bench 与
DeepSWE 单种子）。**这是本仓库里唯一一个用 agent 任务（含 SWE/终端）衡量的量化质量数据**，与本课题的
用途最贴近。

局限：5 个基准、部分单种子，标准误 2 分级别；只覆盖该发布方的 RCO 分配，不能外推到 Unsloth 的同名档位。

## 2b. KV 格式与 n-gram 表的代价（发布方实测）

- **Basalt `--kv nvfp4` 对 `int8`**（同一 pack，410 段对话 201 448 行）：KLD +0.0063 ± 0.0005、
  top-1 −0.23 ± 0.04 点。文档结论："nvfp4 is opt-in for that reason"。我们实测 nvfp4/k8v4 还更慢
  （prefill 6566 / 7504 对 11 032），所以 int8 是唯一合理选择。
  `--kv int8` 对 `fp16`：KLD +0.0016 ± 0.0012（chat）、+0.0006 ± 0.0015（multilingual），即在噪声内。
- **NInfer 的 n-gram 表格式**：发布方的 perplexity 表分不出 BF16 / Q8_0 / IQ4_NL
  （5.044166 / 5.044284 / 5.044783，速度 169.0 / 169.3 / 169.3 tok/s），推荐仍是 **BF16**；
  GSQ-RCO 档**必须**配 BF16 表（ISTA-DASLab 明确不推荐 4-bit 表）。
  本机复测确认速度无差：GSQ IQ3_S 用 BF16 表 62.3–64.8 tok/s（1 流短）、8×32K 91.9–94.4 s，
  对 IQ4_NL 的 66.8 / 103.58 s——差异在 NInfer 的 20–40 % 离散内，**换表不付速度代价**。

## 3. Basalt 的 NVFP4 pack

> **可比性警告**：这一档只有自己的 KLD/top-1（对 BF16、按其质量套件的对话算），
> 没有 agent 任务基准。它**不能**与 Unsloth 的 11 集准确率、ISTA 的 5 个 agent 基准换算或排序；
> 三家的指标、语料、打分方式都不同。下面只用来说明"这一档相对其 BF16 的损失有多大"。（`Qwen4-35B-A3B-NVFP4.basalt`，32.0 GiB）

来源：<https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt>，Quality 一节；方法见
<https://github.com/jesdga95/basalt/blob/main/docs/precision/qwen4-35b-a3b.md>。
参考：BF16 模型在 vLLM 里 teacher-forced，417 段对话、205,459 个 assistant token。

| 类别 | KLD 均值 | Top-1 | PPL 比 |
|---|---:|---:|---:|
| code | **0.0144** | **97.62%** | 1.009 |
| reasoning | 0.0187 | 97.79% | 1.011 |
| tools | 0.0549 | 96.45% | 1.029 |
| long | 0.0558 | 94.32% | 1.042 |
| chat | 0.0962 | 91.36% | 1.066 |
| multilingual | 0.1236 | 91.20% | 1.080 |
| **全部** | **0.0711** | **93.67%** | **1.047** |

另：专家舍入方式消融——"Model Optimizer 规则"KLD 0.1191 / top-1 90.87%，该 pack 用的
"误差反馈（GPTQ 式）"0.0966 / 91.86%；激活降到 FP4（W4A4）会把 KLD 抬到 0.1074、top-1 降到 92.08%，
所以 decode 保持 A16（prompt 读 ≥1024 token 才用 FP4 乘）；`--kv int8` 对 chat/multi 的 KLD 影响
+0.0016 / +0.0006（噪声级）。
发布方另公布 AIME 2025 29/30、AIME 2026 28/30、HMMT Feb 2026 29/33（思考模式，其自身采样设置）。

**对本课题的意义**：这个 pack 在 **code 类上 KLD 0.0144、top-1 97.6%**，是全部候选里公开发布的
代码质量最好的一个；chat/multilingual 是它的弱项。

局限：KLD/top-1 的参考、数据集与 Unsloth/ISTA 完全不同，三家的数字不可横向比较；
它衡量的是"分布距离"，不是 SWE 任务成功率。
