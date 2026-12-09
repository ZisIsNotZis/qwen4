# llama.cpp: the only performance source for this track

### Update check: 756aea7

`bench.py --config p8_q4 --tag 756aea7 --scenarios c8_32k --gen 128` produced `results/p8_q4_756aea7__c8_32k.json`: 324.76 s vs 332.39 s in `p8_q4_base__c8_32k.json`, with identical saved argv and token counts. One run per version: no evidence sufficient to attribute this difference to a CUDA patch or change the recommendation.

### Vision: IQ3_XXS + BF16 mmproj

Use `PORT=18086 WATCH=0 MMPROJ=/path/to/mmproj-BF16.gguf ./start.sh` with the projector from the matching GGUF snapshot, then run `../tools/vision_probe.py`. `results/vision8_mmproj.json`: eight distinct 768×768 images on the first batch took 42.03 s; exact replay took 2.11 s. Both batches produced 512 output tokens. No attribution of the speedup to a particular cache layer; first-call costs are not controlled.

> **Answers**: how llama.cpp behaves on this box, what was decided and why it is not the default engine.
> **Does not answer**: resource equations (`../MODEL.md` §3), quality numbers (`../QUALITY.md` §1),
> cross-engine selection (`../SELECT.md` §2).
> **Scope:** only UD-IQ2_XXS and UD-IQ3_XXS are candidates; the other quants are not measured and not planned.
> Unmeasured here: single-stream 128K, 8x64K, `ngram-map-k`/`k4v`/`mod`/`cache`, `draft-eagle3`.

Everything below is from `bench.py` runs in `results/` (telemetry + per-request timings in the same
JSON) or from source inspection of llama.cpp `59b7165`. Hardware: RTX 5080 Laptop 16 GB (15.9 GB
usable), Core Ultra 9 290HX, 27 GB WSL RAM, 8 GB swap, CUDA 13.3, driver 621.x, WSL2.

---

## 1. The shipped service

```
./start.sh                    # 8 slots x 64K ctx, 6.5 GiB GPU expert cache, q4_0 KV  (default)
MODE=agent ./start.sh         # 16 slots x 32K ctx, 6.0 GiB expert cache
RETENTION=1 ./start.sh        # + host-RAM session retention (only pays off beyond 8/16 sessions)
```

The 8 x 64 K default is sized to the real workload (8 concurrent sessions, 64 K ceiling, ~32 K
average occupancy): the pool is allocated once for the worst case so a 64 K request never evicts a
session or hits a 400, and every remaining megabyte goes to the expert cache.

llama.cpp `llama-server` + Unsloth **Qwen4-35B-A3B UD-IQ3_XXS** (26.75 GiB on disk; the GGUF header's
56.38 B params and 3.06 bpw do not close arithmetically — 56.4 B x 3.06 bpw would be ~20 GiB, and
26.75 GiB at 3.06 bpw implies ~70 B — so use the measured file size, not the derived parameter count.
8 of 256 experts active, 41 blocks = 40 trunk + 1 MTP block, 30 linear-attention/SSM layers +
10 full-attention layers every 4th, GQA 16/2 heads, 1 M-token declared context).

VRAM budget of bench config `svc` (16 x 32K, `--moe-cache-mib 6000`; measured with `probe_vram.py`,
15.8 GB total). `start.sh`'s default is 8 x 64K with `-np 8 -c 524288` and 6500 MiB cache:

| component | size | notes |
|---|---:|---|
| dense/shared weights + embedding shard | ~3.4 GB | resident, unavoidable |
| KV + indexer, 16 x 32K tokens, q4_0 | 5.1 GB | 9.9 KB/token (q8_0 would be 15.8 KB/token) |
| compute buffers (ubatch 2048, 16 slots) | ~1.4 GB | ubatch 4096 x 16 slots OOMs (needs 54 GB) |
| GPU expert cache (`--moe-cache-mib 6000`) | 6.0 GB | 45 % of the 13.2 GB routed-expert weights |
| host RAM: remaining experts + shard 2 (PLE table) | ~20.7 GB | streamed over PCIe on demand |

---

## 2. Why this backend and this quantisation

* **NVFP4 (RadixArk) — rejected.** The download is 44 GB of safetensors (11 shards) and there is no
  llama.cpp conversion path; 44 GB does not fit in 27 GB of RAM, so it cannot even be loaded, let
  alone converted. It is a vLLM/SGLang-format checkpoint and SGLang is not installed. The 35 B-A3B
  expert weights are only 13.2 GB, so 4-bit NVFP4 buys nothing the 3.06 bpw GGUF does not already
  have — the binding constraint is host→GPU bandwidth, not arithmetic precision.
* **Q4_XS GGUF — not used.** 32 GB of weights vs 26.75 GB; with 27 GB of RAM the model would not stay
  page-cache-resident, reintroducing the disk-thrash regime that was already fixed once. The quality
  step up is small for 5.3 GB more I/O per pass.
* **IQ3_XXS + dynamic expert cache (`-cmoe --moe-cache-mib`) — chosen.** Already proven at 96 tok/s
  (single stream, 512-token prompt, 11.5 GiB expert cache, decode-only; not the 6.5 GiB default config)
  single-stream; keeps all 41 blocks on the GPU while the routed experts live in host RAM and a
  GPU-resident LRU cache serves the hot ones.
* **KV in q4_0 — chosen, with evidence.** `llama-perplexity` on 24.7 K tokens of C++ (`ppl_text.txt`,
  `-c 8192 --chunks 2 -fa`): q8_0 = 1.7768, **q4_0 = 1.7730**, q4_1 = 1.7776 — indistinguishable.
  q4_0 halves KV to 9.9 KB/token, which is what makes 16 x 32K sessions fit at all.

---

## 3. What actually limits performance

Decode and prefill are both **host→GPU expert-weight streaming**, not FLOPs.

* Every token touches 8 of 256 experts in each of 30 expert layers. Total routed weights are 13.2 GB,
  so one token needs 13.2 GB x 8/256 ≈ **412 MB** of expert weights if nothing is cached. At 96 tok/s
  and a 60 % hit rate that is ~15 GB/s of host traffic (est. — the hit rate itself is not observable:
  `llama-moe-cache` prints stats only from its destructor and `/metrics` reports 0 for the hybrid path,
  so "96 tok/s = 15 GB/s" is *consistent with* the bus theory, not a measurement of it). GPU
  utilisation averages **60 %** at **114 W** of a 175 W budget over all runs (peaks 73 %/132 W).
* Consequence: **batching does not make decode cheaper per token**, it only shares the *dense* work.
  Aggregate decode therefore scales with expert-cache hit rate, not with the number of streams:
  6.0 GiB cache → measured 86-113 tok/s aggregate (8-16 short streams), 11.5 GiB → 182-200 tok/s.
  The 8x32K case is the outlier at 26 tok/s because the working set (6.6 GB) exceeds the cache.
* Prefill is the same story with bigger ubatches: aggregate prefill scales to ~15-17 K tok/s at 16
  streams, and **prefill tok/s improves ~70-100 % going from `-ub 512` to `-ub 2048`** because each
  ubatch amortises the expert fetch over more tokens.
* `src/llama-moe-cache.cpp` hard-codes `max_batch = 32`: any ubatch larger than 32 tokens **bypasses
  the expert cache entirely** and streams every selected expert from host RAM (and does not evict).
  That is why prefill speed is nearly independent of `--moe-cache-mib` (1600-1650 t/s at both 6 and
  10 GiB) while decode depends on it strongly. It also means `--moe-cache-mib` is a *decode* knob.

---

---

## 3b. Speculative decoding, tried properly (2026-12-08)

The first pass only tested `draft-mtp` and `ngram-simple` and concluded "no speculative decoding".
That was too strong: this build supports thirteen spec types and the pack's own drafter was never
converted. Now it is.

**DFlash2.** RadixArk's block drafter (`models--RadixArk--Qwen4-35B-A3B-Dflash2`, 754 MB BF16) is in
the HF cache; `convert_hf_to_gguf.py <draft> --target-model-dir <RadixArk NVFP4 dir> --outtype bf16`
produced `models/DFlash2-qwen4.gguf` (791 MB, 81 tensors) after one converter fix — the Qwen4 vocab
handler used an implicit `super()`, which a DFlash draft model cannot satisfy
(`TypeError: obj (instance of DFlashModel) is not an instance or subtype of Qwen4ExpTextModel`);
`conversion/qwen4exp.py` now calls its base class explicitly. Uploaded as a local patch only.

The recipe in `docs/speculative.md` needs `-fa on`, and **`-fa on` is the problem, not the drafter**:

| config (8 x 32K, q4_0 KV) | c1_short | c1_32k TTFT | c8_32k wall | c8_32k prefill |
|---|---:|---:|---:|---:|
| `p8_q4` (no spec, no `-fa`) | 82.95 | 51.65 s | **338.39 s** | 5274 tok/s |
| `p8_q4_fa` (`-fa on`, no drafter) | 78.47 | 43.17 s | 353.98 s | 4998 tok/s |
| `p8_q4_dfl2` (`-fa on` + DFlash2, n_max 3) | 84.89 | 45.25 s | 358.07 s | 4941 tok/s |

Drafting itself worked — the server logs `draft acceptance = 0.43, mean len 2.29` — and bought
nothing. Read the four configs as a ladder, not as three（数字全部来自 `results/*.json`）：

| config | c1_32k TTFT | c1_32k prefill | c8_32K wall | c8_32K prefill |
|---|---:|---:|---:|---:|
| `p8_q4` / `p8_q4_base`（无投机、无 -fa） | 41.85 / **40.36 s** | 767 / **795** | 172.8 / **332.4 s** | 5063 / **5450** |
| `p8_q4_fa`（`-fa on`，无 drafter） | 43.17 s | 743 | 354.0 s | 4998 |
| `p8_q4_dfl2`（`-fa on` + DFlash2） | 45.25 s | 709 | 358.1 s | 4941 |

所以：**`-fa on` 让 prefill 慢 6.5–8 %，drafter 在它之上再慢 5 %、对 8×32K 没有影响**。
（早前把这条写成"`-fa on` 把 prefill 打到 1/3"是错的：那是拿 llama.cpp 的 795 tok/s 去比
Basalt 的 12 000，跨引擎比较；那句"~2400 tok/s"也是另一个配置（2 槽 + `-ub 2048`）的数。）

Flash attention 在这里帮不上是合理的：本模型的 prefill 只有约 1 s 花在专家搬运上（8192-token
chunk 过一遍 13.2 GB @ 55 GB/s），其余是 dense 与 QSA 稀疏注意力的算力，而 llama.cpp 为这个
混合结构（GDN + QSA）走的是它自己的合并注意力路径，FA 的收益被这层开销吃掉。机制未逐层隔离，
但量级只有 6–8 %，不影响任何决策。

**A reproducibility gap that must be stated.** The stored `p8_q4__c8_32k.json` says 172.8 s wall,
TTFT 79 s; the same config, same build, same machine measured **332-358 s and TTFT 187-205 s** on
2026-12-08, four runs, including one after `cat`-warming both GGUF shards (page cache confirmed hot,
`disk_r_mbs_avg` 0.2-0.5). `prefill_tps_agg` is unchanged (5063 vs 5274), so the doubling is
queueing/admission, not arithmetic: the same 8 prompts took two waves instead of one. Cause not
identified (VRAM headroom for the KV pool is the leading candidate — `gpu_mem_max` is 13976 MiB in
the stored run and 13342 MiB today). Either way it does not change the ranking: Basalt finished the
same workload in 24.32 s on the same night.

**8x64K and single-stream 64K (config `p8_q4_64k`: `-c 524288`, q4_0 KV, 5200 MiB expert cache).**
The 512K-token KV does not fit beside the 7680 MiB cache (VRAM peaked at 15970 MiB and the
request was refused), so the cache drops to 5200 MiB; prefill is unaffected because `max_batch = 32`
bypasses the cache anyway.

| scenario | wall | TTFT | prefill (per-stream) | decode |
|---|---:|---:|---:|---:|
| `c1_64k` | 75.82 s | 74.69 s | 804 tok/s | **57.7 tok/s** |
| `c8_64k_x` (8 distinct ~64K) | **769.58 s** | 768 s (last) | 4 912 tok/s aggregate | 0.32–? (44 tok/s summed) |

Same 512K tokens: Basalt 41.16 s, NInfer 117.65 s, llama.cpp **769.58 s** — 18.7x and 6.5x.

## 4. Decisions that mattered (with the experiment behind each)

| decision | evidence |
|---|---|
| `-ub 2048 -b 4096` | 2-stream 32K: ub 512 → 94 s wall, ub 2048 → 44.5 s, ub 128 → 216 s (prefill 535-2591 t/s) |
| never `-kvu` (unified KV) | np16 unified: prefill 362 t/s, decode 10.8 t/s, 8-stream 32K wall 1267 s; np8 unified 893 t/s vs 1785 non-unified |
| expert cache as large as VRAM allows | short ctx 8 streams: 6 GiB → 105 tok/s, 10 GiB → 182, 11.5 GiB → 200 aggregate |
| q4_0 KV, not q8_0 | equal perplexity (§2), 6 GB more expert cache or 8 more 32K slots |
| `-t 4`, not 24 | decode is PCIe-bound; 24 threads only add scheduling noise (CPU sits at 4 %) |
| `--moe-cache-cpu-share 0.0` | 0.1-0.5 measured 67-69 tok/s vs 96 in the earlier sweep; CPU expert execution is far slower than GPU |
| no `-ncmoe` in the default | 6 expert layers pinned to CPU (`-ncmoe 6`, cache raised to 8.6 GiB to test the thrash cliff): 32 K prefill 1 603 tok/s vs 1 650 (only −3 %), but short-context decode fell from 116 to 88 tok/s aggregate and the 8-request burst dragged on. CPU-side expert execution buys prefill nothing and costs decode |
| `--cache-ram` / `--cache-idle-slots` off by default | 16 slots already retain 16 sessions; enabling the RAM cache added 3-9 s of TTFT to 8-request bursts (75 vs 116 tok/s aggregate) |
| `--ctx-checkpoints 4` kept | costs no VRAM (15824 MiB with and without) and lets a diverged session rewind instead of re-prefilling |
| no speculative decoding **in the shipped config** | `draft-mtp` depth 1/2/3: 31 tok/s single-stream and 36 at 8 streams, vs 65 / 86 without — 2x *worse* even on code-review prompts. `ngram-simple`: 64.7 / 78.4 — inside noise. **`draft-dflash2` now tested (§3b): 43 % draft acceptance, no gain, because its recipe needs `-fa on` and flash attention costs this model its prefill.** Still untested: `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`, `ngram-cache` (the family `docs/speculative.md` points at for rewriting source code), `draft-eagle3` (needs an Eagle3 head for this target; existence unconfirmed) |

---

## 4b. What "adaptive" means in this service

No profile switching, no restarts, one process:

* **1 stream** gets the whole GPU: continuous batching degenerates to a single sequence, 57 tok/s at
  32 K, 70-77 tok/s at short context.
* **N streams** are batched automatically by llama-server's continuous-batching scheduler; aggregate
  decode saturates at the expert-bandwidth ceiling (§3) while every stream keeps progressing (measured
  per-stream minimum 0.4 tok/s at 16 x 32 K, 7.3 tok/s at 16 x short).
* **16 sessions stay resident** in their slots with full hybrid state, so returning to any of them
  costs a 4-token prefill instead of 32 K (0.19 s vs 20-30 s). *Extending* a session is cheap only when
  the matched prefix is a whole block: appending 22 tokens to a 32 K conversation re-prefilled 32 018
  tokens (TTFT 21 s), i.e. no partial-suffix reuse in this configuration.
* **Beyond 16 sessions** slots are reused by prompt similarity; `RETENTION=1` swaps the evicted state
  to host RAM instead of dropping it.
* **KV memory is allocated once** as a shared pool of 524 288 tokens, divided by `-np`: 16 x 32 K in
  `MODE=agent`, 8 x 64 K in `MODE=long` (the default). It is a fixed division, not on-demand: a 64 K
  request needs a 64 K slot, and there is no cross-slot sharing of the pool.

---

## 5. Measured envelope (config `svc`: 16 x 32 K, q4_0 KV, 6000 MiB expert cache)

| streams | wall | TTFT min/mean/max | prefill aggregate | decode per stream | aggregate decode |
|---:|---:|---|---:|---|---:|
| 1 | 21.7 s | 19.5 / 19.5 / 19.5 s | 1 650 tok/s | 56.7 tok/s | 57 tok/s |
| 2 | 43.6 s | 25 / 33 / 40 s | 2 658 tok/s | 6.9 - 39 tok/s | 46 tok/s |
| 4 | 86.7 s | 29 / 56 / 82 s | 4 794 tok/s | 2.1 - 27 tok/s | 39 tok/s |
| 8 | 197 s | 43 / 115 / 187 s | 8 222 tok/s | 0.8 - 12.3 tok/s | 26 tok/s |
| 16 | 421 s | 69 / 239 / 408 s | 14 764 tok/s | 0.4 - 10 tok/s | 26 tok/s |

Per-token decode step at 32 K context, median / p90: 0.017 / 0.02 s (1 stream), 0.026 / 0.03 (2),
0.039 / 0.07 (4), 0.100 / 2.70 (8), 0.21 / 3.21 (16). Up to 4 streams a step costs what a single
stream costs plus one interleaved prefill ubatch. From 8 streams on the distribution goes bimodal —
most steps are cheap, ~10 % take 2.7-3.2 s because the expert working set (8 x 412 MB = 3.3 GB, 16 x
412 MB = 6.6 GB) collides with the 6.0 GB cache and that step misses every expert. That is a
cache-thrashing cliff, not a scheduler bug.

Short context (512-token prompts, 256 generated tokens) — this is the best case:

| streams | aggregate | per stream | TTFT |
|---:|---:|---:|---:|
| 1 | 65 tok/s | 64.7 | 0.4 s |
| 8 | 86 tok/s | 15.0 | 6.7 s |
| 16 | 95 tok/s | 7.4 | 8.7 s |

So **~110-120 tok/s is the aggregate decode ceiling with 6 GiB of expert cache**, whatever the number
of streams, and the ceiling is set by VRAM: every GiB moved from KV to experts buys ~15 tok/s of
aggregate decode, every GiB moved from experts to KV buys 100 additional 32 K tokens of retention.

### Session reuse (the part that matters for agents)

| scenario | result |
|---|---|
| resume the same 32 K conversation after 3 s idle | prompt tokens re-prefilled: **4**, TTFT **0.19 s** (vs 29.8 s cold), decode 63 tok/s — in-slot state restore of attention KV + SSM state + indexer is correct and instant |
| extend a 32 K conversation with a new observation | turn 1: prompt 32 000 tok, TTFT 19.5 s; turn 2: **prompt_n 32 018 of 32 022** (only 4 tokens matched — the 22-token suffix did *not* become a cheap append), TTFT 21.4 s, decode 48 tok/s. So there is no partial-suffix reuse at 32 K in this configuration; only whole-prefix restore (see resume) is cheap |
| 4 agents fan out from one 30 K shared document (distinct slots) | 119 983 prompt tokens prefilled ⇒ **no cross-slot prefix sharing**; each slot prefills its own copy (~4 x 20 s) |
| 17th session while 16 are resident | slots are evicted (llama-server picks the least similar slot by LCP similarity); with `RETENTION=1` the state goes to host RAM instead and restores on return |

Resuming/continuing a conversation is ~100x cheaper than re-prefilling it, and it needs nothing more
than `cache_prompt` (default on) — the whole hybrid state (KV + recurrent + indexer) is restored by
`llama_memory_hybrid_idx::state_read`.

---

## 6. Limitations and known bugs (llama.cpp 59b7165)

1. **A request longer than the slot context kills the server.** `n_predict + prompt > n_ctx_seq` →
   HTTP 400 *"request (32768 tokens) exceeds the available context size (32768 tokens)"* and then the
   process exits (`send_error` → "cleaning up before exit"). `start.sh` therefore runs a restart
   wrapper; clients must keep `prompt + max_tokens <= 32768`.
2. **No cross-slot prefix sharing.** `shared4_cold` shows 4 full prefills of the same 30 K prefix. Fixing
   it needs the unified KV pool, which is ~2x slower for this hybrid model.
3. **Batched decode degrades with context length**: 0.018 s/token at 1 stream, 2.5 s/token at 16 x 32 K.
   Part SSM/indexer work per sequence, mostly expert-cache thrash (above).
4. **Prefill starves running decoders.** A 32 K prefill in flight costs a decoding stream ~1 token per
   1-2.5 s until it finishes (`-nocb` removes the stalls but serialises everything and is 2x slower
   overall). Steady-state agent traffic (small incremental prefills) is unaffected. Measured at 32 K:
   a decoder behind a prefill sees median 2.4 s gaps, with p90 3.2 s.
6. The shipped model thinks by default: a coding prompt spends 600+ tokens inside
   `reasoning_content` before emitting `content`. Budget `max_tokens >= 1024` or send
   `"chat_template_kwargs": {"enable_thinking": false}` (verified working; `"reasoning_effort":
   "none"` also works, `"thinking": false` does not).
5. **Expert-cache hit rate is not observable**: stats are only printed from the cache destructor, and
   llama-server does not run destructors on SIGTERM. `/metrics` reports `kv_cache_usage_ratio` as 0 for
   hybrid memory, so pool occupancy has to be inferred from `/slots`.
7. **The KV pool at 16 x 32 K is exactly 100 % full at peak**; the first request that needs a different
   slot afterwards pays a multi-second pool maintenance stall (observed as a 16.6 s TTFT on a 4-token
   cached prompt). If you rotate sessions heavily, add slack: `-c 557056` gives 34 K per slot.
8. The 64 K mode was validated end-to-end but not swept: `MODE=long` (8 slots x 64 K, 6.5 GiB cache)
   prefills 60 K tokens at 1 450 tok/s (41.5 s TTFT), decodes 52.8 tok/s, peaks at 15.9 GB VRAM.
9. Model quality: **not** a compromise at this size — the publisher's 11-set table puts this quant
   inside the noise band of the BF16 reference (`../QUALITY.md` §1). The earlier "IQ3_XXS is a
   compromise, Q4_XS would be better" line had no source and is dropped; nothing local was
   re-measured beyond the quant/KV perplexity checks in §2.

---

## 7. Practical capacity statement

* **1 stream**: 56 tok/s decode, 19 s TTFT for a cold 32 K prompt, 0.2 s for a resumed one. Fully
  interactive.
* **4-8 streams at 32 K**: 26-46 tok/s of aggregate decode, every stream progresses; cold TTFT
  30-190 s. Workable for parallel agents that mostly extend existing context.
* **16 streams at 32 K**: technically admitted and fair (all 16 progress), but 12 tok/s aggregate and
  sub-1-tok/s per stream once the expert working set exceeds the GPU cache. 16 is the *retention*
  capacity, ~8 is the *decode* capacity.
* **16 streams at short context**: 95 tok/s aggregate, 7.4 tok/s each, TTFT 8.7 s — fine.

If 16 long-context streams must decode usefully, the model has to get smaller (or the cache larger than
16 GB of VRAM allows). The bound is expert-weight bandwidth: 13.2 GB of experts, 412 MB per token per
stream, ~20 GB/s of usable PCIe.

---

## 8. Reproducing

```bash
python3 make_prompts.py --port 8080 --force     # token-exact corpus (needs any running server)
python3 bench.py --config svc --scenarios all   # ~25 min, writes results/svc__*.json
python3 probe_vram.py '[{"name":"x","args":["-c","524288","-np","16","--moe-cache-mib","6000"]}]'
```

`results/<config>__<scenario>.json` holds the exact argv, per-request TTFT / prompt_n / pred_n /
inter-token gaps, and a 1 Hz telemetry series (GPU mem/util/power, CPU%, swap, disk read, major faults).
