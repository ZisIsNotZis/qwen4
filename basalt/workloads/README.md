# Basalt Workload Suite

## Files

- `gen_workloads.py`: deterministic generator (`--level L1|L2`, `--split tune|holdout`, `--context-chars`, `--per-variant`, `--seed`).
- `run_workload.py`: one-server measurement client. Warm-up requests send no session_id (a named session would pin slots; old runs retracted). Saves raw timings, `predicted_ms`, conversation metrics, and writes result JSON after each wave. Options: `--repeats`, `--warm-repeat`, `--warm-max-tokens`, `--warm-followup`, `--warm-new-session`, `--no-session`, `--keep-cache`, `--max-tokens`. Starts a temporary Basalt engine, waits ready, warms, clears conversation cache, runs one wave per selected family/concurrency, saves raw JSON. `prompt_tokens` in result rows is `timings.prompt_n` (newly read tokens); `cached_tokens` is separate.
- Generated files live on the Windows host under `D:\basalt\workloads\` (not committed; regenerate from seed/version).

## Version 1/2 generated

Seed `20261218`; generator version `1`.

| file | split | context_chars | per-variant | count | sha256 |
|---|---|---:|---:|---:|---|
| `l1_6k_tune.json` | tune | 6000 | 6 | 66 | `f42caf013789fe68cfc598ff41a4a45693661adc170abac026f05b0327041238` |
| `l1_6k_holdout.json` | holdout | 6000 | 6 | 66 | `2060ab5a1533569c77b5645cdd3ba9c3478da3bd91a3d59cdf57020d9662560b` |
| `l1_32k_tune.json` | tune | 120000 | 6 | 66 | `04d3f1345ffbb88b72b94b4ac9bfd4c640ed6e2cbf9e0644e38f4f25c6b7ac69` |
| `l1_32k_curve_tune.json` | tune | 120000 | 12 | 132 | `4fed451e3f7f0e70966ac4e71dc319d020e259824eddab53fbbe0b650ce5a8d5` |

Context sizes: `context_chars=6000` yields about 1.5K tokens (medium/low) or 3K tokens (high, code-heavy); `120000` yields about 30K tokens. High/medium/low are prompt families with different output predictability; actual Draft acceptance is recorded per run, not assumed.

## Reproduction

```powershell
# on the Windows host, from D:\basalt:
.\runtime\python.exe -B p2\gen_workloads.py --level L1 --split tune --context-chars 6000 --per-variant 6 --out D:\basalt\workloads\l1_6k_tune.json

# one experiment (example: Swift, default draft, L1 tune 32K, high+low, c8 cold + warm128):
$flags='--kv nvfp4 --max-context 1048576 --max-running 8 --checkpoint-pool-mib 1024 --vram-reserve-mib 512 --resident-budget-gib 96 --conversation-cache-mib 98304 --conversation-cache-min-free-mib 8192 --conversation-cache-disk-mib 32768 --prefill 8192 --vision dynamic'
.\runtime\python.exe -B p2\run_workload.py --pack ..\Swift-Qwen4-35B-A3B-NVFP4.basalt --flags $flags --workload D:\basalt\workloads\l1_32k_tune.json --family high,low --count 8 --concurrency 8 --label l1_swift_def_32k_warm128 --warm-repeat --warm-max-tokens 128
```


### Version 2 / L2 / L3 (generated on host)

- `gen_workloads_v2.py`: adds L1 `shared` (same 30K prefix, different questions), `partial` (2/3 shared), `mixed` families; L2 now has realistic task templates for `code_gen, code_edit, json_struct, sql_config, tool_call, doc_analysis, math, open_prose` (no filler context yet).
- `extract_l3.py`: extracts sanitized multi-turn replay tasks from local Pi session JSONL files (system/user/assistant/toolResult; toolResult mapped to user prefix; IP/key redacted); tune/holdout from different sessions.

| file | split | count | sha256 |
|---|---|---:|---|
| `l1_32k_v2_tune.json` | tune | 112 | `c39df3c2a70875a85e023e1537555f0c0694ea9fd5298344280d78f4eeefb27c` |
| `l1_32k_v2_holdout.json` | holdout | 112 | `d51b532fd582f6892a3d7cc89139b6400ecfd583a34fe70964720c2b71dc309f` |
| `l1_6k_v2_tune.json` | tune | 112 | `e2dc9c41607f536cf98fc2f9fbe3eab98be11135bdea7a3b72987c33b419e138` |
| `l1_6k_v2_holdout.json` | holdout | 112 | `83b346ada25ae501e0e69413d69c3d9155668583cf693aa89f9c2798c59bdb11` |
| `l2_v2_tune16.json` | tune | 128 | `4e24c78ddebad278d36c3173626dbfbcb9b41dfee3cc82ac9fcdb2fd2a0db04f` |
| `l2_v2_holdout16.json` | holdout | 128 | `16f0a994973a22dec9a3282bfc12beaf249e81e66b5cec907bae59283bf17471` |
| `l3_tune.json` | tune | 12 | (generated from 2026-12-17 session, turns=16) |
| `l3_holdout.json` | holdout | 8 | (generated from 2026-12-18 session, turns=16) |
| `long100_32k.json` | extreme subset | 100 | merged L1 v2 tasks, family `long100` |

`run_workload.py` options added: multi-family/multi-concurrency disjoint slices, `--warm-repeat` + `--warm-max-tokens`, `--max-tokens`, `--no-session`, `--keep-cache`.

### Phase III additions

| file | purpose | count |
|---|---|---:|
| `l3v2_tune.json` / `l3v2_holdout.json` | expanded real Pi session trajectories (2 sessions per split) | 16 / 16 |
| `shared_sys_32k.json` | common 120k-char system prompt + distinct user turns | 16 |
| `shared_tools.json` | common system prompt + 16 tool definitions | 8 |
| `branch.json` | common user/assistant history + distinct branch turns | 8 |
| `ds_long8.json` | 8 independent ~10K-token prompts for DeepSeek pressure | 8 |
| `long50_6k.json` | 50 independent ~1.5–3K-token prompts | 50 |

Harness fix: previous `run_workload.py` warm-ups used `warm0..2` session IDs and pinned 3 slots; all pre-Phase-III 8-way/sessionless results are retracted (see FINDINGS §B.9).

### Phase IV additions

Generator: `gen_phase4.py` (uses L2 v2 files, real Pi session JSONL, and `gen_workloads_v2` filler). Files on the Windows host under `D:\basalt\workloads\`:

| file | purpose | count |
|---|---|---:|
| `reason_l2_tune.json` / `reason_l2_holdout.json` | L2 code/tool(with real tool schemas)/research/math with reasoning system prompt, max 1536 (tool 768) | 64 / 64 |
| `l3prod_tune.json` / `l3prod_holdout.json` | real Pi agent trajectories capped at 50k chars (<32K tokens) from independent sessions | 16 / 14 |
| `reason_partial.json` | base/branch variants sharing history and session_key (branch replaced last user) | 8 |
| `reason_effort_check.json` | 8 natural-termination prompts, max 4096, for low/high/xhigh reasoning-token validation | 8 |
| `reason_long.json` | 6 reasoning tasks (code/research/math), max 4096, natural long generation | 6 |
| `reason_ds_compact.json` | 10 mixed reasoning tasks: first 2 max 1024 for c1, 8 max 512 for c8 (DeepSeek) | 10 |
| `ds_long9k_16/32/100.json` | independent ~8.5K-token conversations (above 8192 disk threshold) | 16/32/100 |
| `ds_short6k_16.json` | independent ~6K-token conversations (below 8192 threshold) | 16 |
| `long1000.json` | 1000 independent ~8.6K-token prompts (Swift extreme flood) | 1000 |
| `prefill_probe.json` | 4 cold prompts 3.7K/9.2K/18.5K/27.6K tokens, max 8 | 4 |

Runner additions: `run_workload.py` gained `--temperature/top-p/top-k/seed`, `--thinking off|on|default`, `--reasoning-effort`, `--reasoning-budget`, `--conc-counts`, row/wave reasoning tokens (`usage.completion_tokens_details.reasoning_tokens`), tool-call counts, and fixed warm sessions (same session id, actual previous assistant answer appended). `experiments/phase4_run.py` runs multi-round/followup conversations on one server, per-wave JSON, `/metrics` conversation snapshots, and queue/error samples.

Note: `l3v2_*` contexts are ~45–54K tokens, outside the 32K typical budget; Phase IV uses `l3prod_*` (<32K).

## Pending

- L2 currently has task stubs; replace/expand with representative real prompt corpus and verify token counts per model tokenizer.
- L3 real Agent trajectory extraction/replay is not built yet.
- Holdout L1 files generated; not yet evaluated.
- Cache-state cases (shared prefix, partial hit, SSD restore, model switch) not yet in runner.
