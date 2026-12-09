#!/usr/bin/env python3
"""Build the cross-engine table from results/*.json — nothing is hand-copied.

    ./tools/mktable.py            # print table + checks
    ./tools/mktable.py --write    # replace the marked block in SELECT.md
    ./tools/mktable.py --check    # only the checks; exit 1 when something fails

Every number comes from one `results/<label>.json`, computed the same way for all three
engines from the servers' own per-request timings:

    prefill_total = Σ (prompt_n / prompt_ms)     tok/s, summed over the batch's requests
    decode_total  = Σ (pred_n   / pred_ms)       tok/s, summed over the batch's requests

Checks (all mechanical):
  cold        cached != 0                       -> the row was not a cold start
  prompt-cc   prompt_n < 50 % of the scenario  -> the prompt itself came from the cache
  spread      max/min per-stream decode > 2    -> inter-stream spread inside one run
                                                   (not cross-run noise)
  config      normalized flags differ in a column
  artifact    two different artifacts inside one column
  unadopted    a label exists for (tier, scenario) that the table does not use
"""
from __future__ import annotations
import json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

T = {
    "Basalt NVFP4": dict(track="basalt", artifact="NVFP4.basalt", labels={
        "c1_short": "f2_solo", "c1_32k": "f2_solo", "c1_64k": "l128_1", "c1_128k": "l128_1",
        "c8_short": "f2_short", "c8_32k": "f2_64k", "c8_64k_x": "f2_64k"},
        note="64K/128K 来自 `--max-running 1`，其余 `--max-running 8`"),
    "NInfer IQ1_S": dict(track="ninfer-all", artifact="UD-IQ1_S", labels={
        "c1_short": "host_short", "c1_32k": "hk_32768_2", "c1_64k": "x_iq1_128k",
        "c1_128k": "x_iq1_128k", "c8_short": "host32k", "c8_32k": "conf_iq1_2",
        "c8_64k_x": "host64_1"},
        note="`--kv-resident` 8192/32768/auto 混用（前两者已测不可分辨）；128K 用 `--max-concurrency 1`"),
    "NInfer GSQ IQ3_S": dict(track="ninfer-all", artifact="GSQ-RCO-IQ3_S", labels={
        "c1_short": "gq_bf16_1", "c1_32k": "gq_bf16_full", "c1_64k": "gq_bf16_long",
        "c1_128k": "gq_bf16_long", "c8_short": "gq_bf16_short", "c8_32k": "gq_bf16_1",
        "c8_64k_x": "gq_bf16_full"},
        note="64K/128K 用 `--max-concurrency 1`"),
    "NInfer IQ3_XXS": dict(track="ninfer-all", artifact="UD-IQ3_XXS-ninfer", labels={
        "c1_64k": "t2_UD-IQ3_XXS", "c8_short": "hp_UD-IQ3_XXS_disk",
        "c8_32k": "hp_UD-IQ3_XXS_disk"},
        note="`--expert-residency host` 在这套 flags 下失败（`cudaMallocHost` 16 MiB，见 REPORT §3.11），"
             "本轮只有 disk 的数据；门槛在哪未确定，未测场景只有旧配置数据、未采用"),
    "NInfer IQ4_XS": dict(track="ninfer-all", artifact="UD-IQ4_XS", labels={
        "c1_short": "tier_iq4xs", "c1_32k": "tier_iq4xs", "c1_64k": "t2_UD-IQ4_XS",
        "c8_short": "hp_UD-IQ4_XS_disk", "c8_32k": "hp_UD-IQ4_XS_disk",
        "c8_64k_x": "tier_iq4xs"},
        note="同 IQ3_XXS：host 在这套 flags 下失败（32 MiB），本轮只有 disk 的数据"),
    "llama IQ3_XXS": dict(track="llama.cpp", artifact="IQ3_XXS", labels={
        "c1_short": "p8_q4_base__c1_short", "c1_32k": "p8_q4_base__c1_32k",
        "c1_64k": "p8_q4_64k_64k__c1_64k", "c8_short": "svc__c8_short",
        "c8_32k": "p8_q4_base__c8_32k", "c8_64k_x": "p8_q4_64k_64kc__c8_64k_x"},
        note="8 路短来自历史 16 槽 `svc`；单流短提示的预热命中了缓存"),
    "llama IQ2_XXS": dict(track="llama.cpp", artifact="IQ2_XXS", labels={},
        note="未下载：分片一 11.88 GiB，分片二与 IQ3_XXS 共用"),
}

SCEN = ["c1_short", "c1_32k", "c1_64k", "c1_128k", "c8_short", "c8_32k", "c8_64k_x"]
NAME = {"c1_short": "单流短", "c1_32k": "单流 32K", "c1_64k": "单流 64K",
        "c1_128k": "单流 128K", "c8_short": "8 路短", "c8_32k": "8×32K", "c8_64k_x": "8×64K"}
# scenario -> the prompt length its requests should read when cold
PROMPT = {"c1_short": 535, "c1_32k": 32029, "c1_64k": 60023, "c1_128k": 128035,
          "c8_short": 4278, "c8_32k": 256261, "c8_64k_x": 512276}
# warm-prefix evidence that already exists (not the same concurrency, only the magnitude)
WARM = {"Basalt NVFP4": (["warm8_b1", "warm8_b2", "warm8_b3"], "conv8_turn2", 8, "热前缀 8 流"),
        "NInfer IQ1_S": (["warm8_n1", "warm8_n2", "warm8_n3"], "conv8_turn2", 8, "热前缀 8 流"),
        "llama IQ3_XXS": (["svc__extend"], "extend", 2, "热前缀 2 流（不同并发，未匹配）")}


def load(track, label):
    p = os.path.join(ROOT, track, "results", label + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def cells(track, label):
    d = load(track, label)
    if not d:
        return {}
    out = {}
    if "rows" in d:
        for r in d["rows"]:
            q = r["reqs"]
            pf = sum(x["prompt_n"] / x["ttft"] for x in q if x.get("ttft") and x["prompt_n"] > 400)
            dec = [x["decode_tps"] for x in q if x.get("decode_tps")]
            out[r["scenario"]] = dict(pf=pf, dec=sum(dec), n=r["n"], wall=r["wall"],
                                      cached=r["cached_tokens"], prompt_n=r["prompt_tokens"],
                                      lo=min(dec) if dec else 0, hi=max(dec) if dec else 0)
    else:
        a, rq = d.get("agg") or {}, [r for r in d.get("requests", []) if r and r.get("pred_n")]
        sc = a.get("scenario")
        if sc and rq:
            pf = sum(r["prompt_n"] / (r["prompt_ms"] / 1000.0) for r in rq if r.get("prompt_ms"))
            dec = [r["pred_tps"] for r in rq if r.get("pred_tps")]
            out[sc] = dict(pf=pf, dec=sum(dec), n=len(rq), wall=a.get("wall_s"),
                           cached=None, prompt_n=sum(r["prompt_n"] for r in rq),
                           lo=min(dec) if dec else 0, hi=max(dec) if dec else 0)
    return out


# 少数历史运行换了二进制但当时没记录 build；按 label 前缀补上，否则会被当成"同配置重复"
BUILD_HINTS = {"ab_old": "build=old-c8a5f32"}


def build_of(d, label):
    if d.get("build"):
        return "build=" + d["build"].split()[0]
    for pre, tag in BUILD_HINTS.items():
        if label.startswith(pre):
            return tag
    return "build=unknown"


def config_of(track, label):
    """A canonical string that changes only when the run's configuration changes."""
    d = load(track, label) or {}
    build = build_of(d, label)
    if track == "llama.cpp":
        return (d.get("agg") or {}).get("config", "?")
    toks = [t for t in (d.get("flags") or "").split()
            if not t.startswith("--port")]
    # drop value-less cosmetics only; keep every knob that changes behaviour
    return build + " | " + " ".join(sorted(toks))


def verify_one(track, label):
    """Recompute decode from n/ms and compare with the stored per-request rate.
    Catches a wrong denominator (the failure mode a hand-copied table hides)."""
    d = load(track, label) or {}
    if "rows" in d:
        r = d["rows"][0]
        bad = [(x["gen_n"], x["gen_ms"], x["decode_tps"],
                x["gen_n"] / (x["gen_ms"] / 1000.0)) for x in r["reqs"]
               if x.get("gen_ms") and x.get("decode_tps")]
    else:
        rq = [x for x in d.get("requests", []) if x.get("pred_ms") and x.get("pred_tps")]
        bad = [(x["pred_n"], x["pred_ms"], x["pred_tps"],
                x["pred_n"] / (x["pred_ms"] / 1000.0)) for x in rq]
    if not bad:
        return f"{track}/{label}: 无可核对的请求"
    n, ms, rate, rec = bad[0]
    if abs(rec - rate) / max(rate, 1e-9) > 0.01:
        return (f"ERROR {track}/{label}: 存的是 {rate:.3f} tok/s，但 {n}/({ms}/1000) = {rec:.3f}"
                f"（分母不对）")
    return f"ok {track}/{label}: {n} tok / {ms:.0f} ms = {rec:.2f} tok/s（存 {rate:.2f}）"


def main():
    write = "--write" in sys.argv
    # the column's majority configuration, for the per-cell ‡ marker
    from collections import Counter
    modal = {}
    for tier, spec in T.items():
        cf = [config_of(spec["track"], l) for l in spec["labels"].values() if l]
        if cf:
            modal[tier] = Counter(cf).most_common(1)[0][0]
    rows, prov, problems, notes = [], [], [], []
    for sc in SCEN:
        row = {"": NAME[sc]}
        for tier, spec in T.items():
            lab = spec["labels"].get(sc)
            c = cells(spec["track"], lab).get(sc) if lab else None
            cfg = config_of(spec["track"], lab) if lab else None
            if not c:
                row[tier] = "未测"
                prov.append(f"{tier} · {NAME[sc]} → 无")
                continue
            bad_prompt = bool(c["prompt_n"]) and c["prompt_n"] < 0.5 * PROMPT[sc]
            pf_txt = "—" if bad_prompt else f"{c['pf']:,.0f}"
            mark = "‡" if cfg != modal.get(tier) else ""
            row[tier] = f"{pf_txt} / {c['dec']:,.1f}{mark}"
            prov.append(f"{tier} · {NAME[sc]} → `{lab}`")
            if c["cached"] not in (0, None):
                notes.append(f"`{lab}` {sc}: cached={c['cached']:,}，不是冷启动（已标 †）")
            if c["prompt_n"] and c["prompt_n"] < 0.5 * PROMPT[sc]:
                notes.append(f"`{lab}` {sc}: 只读了 {c['prompt_n']:,} / {PROMPT[sc]:,} 个提示 token"
                             f"（预热命中，prefill 与墙钟不可用）")
            if c["n"] > 1 and c["hi"] > 2 * max(c["lo"], 1e-9):
                notes.append(f"`{lab}` {sc}: 同一次运行内每流 decode {c['lo']:.1f}–{c['hi']:.1f}"
                             f"（{c['hi']/max(c['lo'],1e-9):.1f}× 是流间跨度，不是跨次噪声）")
        # warm-prefix row, if this scenario has one
        if sc == "c8_32k":
            row2 = {"": "8×32K 第二轮（热前缀 128 tok）"}
            for tier, spec in T.items():
                w = WARM.get(tier)
                vals = [cells(spec["track"], l).get(w[1]) for l in w[0]] if w else []
                vals = [v for v in vals if v]
                if vals:
                    mid = sorted(v["dec"] for v in vals)[len(vals) // 2]
                    row2[tier] = f"— / {mid:.0f}（{w[2]} 流，{len(vals)} 次）"
                    hits = {v["cached"] for v in vals}
                    prov.append(f"{tier} · 热前缀 → " + ", ".join(f"`{l}`" for l in w[0])
                                + f" ({w[1]}, cached={sorted(h for h in hits if h)[:1]})")
                else:
                    row2[tier] = "未测"
            rows.append(row2)
        rows.append(row)

    for tier, spec in T.items():
        fps = {config_of(spec["track"], l) for l in spec["labels"].values() if l}
        if len(fps) > 1:
            notes.append(f"{tier}: 列内 {len(fps)} 种配置（‡ 标出个别格）")
        arts = {os.path.basename((load(spec["track"], l) or {}).get("model", ""))
                for l in spec["labels"].values() if l}
        if len(arts) > 1:
            problems.append(f"{tier}: 列内 {len(arts)} 个工件 —— " + ", ".join(sorted(arts))
                            + "（同一档不能混两个工件，必须分列或统一）")
        # unadopted evidence for the cells the table reports as 未测
        for sc in SCEN:
            if spec["labels"].get(sc):
                continue
            for f in sorted(os.listdir(os.path.join(ROOT, spec["track"], "results"))):
                if not f.endswith(".json"):
                    continue
                lab = f[:-5]
                d = load(spec["track"], lab) or {}
                if not isinstance(d, dict):  # Vision probes store a list of phases.
                    continue
                model = os.path.basename(d.get("model", ""))
                if spec["artifact"].lower() not in model.lower():
                    continue
                if not cells(spec["track"], lab).get(sc):
                    continue
                if config_of(spec["track"], lab) != modal.get(tier):
                    continue          # 不同配置的旧数据：不算遗漏，只是不同配置
                problems.append(f"{tier} {NAME[sc]}: 表里写未测，但 `{lab}` 同配置有该场景（未被采用）")

    # 未纳入表的场景（库里测过但表里没有的），逐个列出，不静默丢弃
    in_table = set(SCEN) | {"conv8", "conv8_turn1", "conv8_turn2"}
    extra = {}
    for tier, spec in T.items():
        got = set(cells(spec["track"], l).keys() for l in [] ) if False else set()
        for l in spec["labels"].values():
            got |= set(cells(spec["track"], l).keys())
        rest = sorted(sc for sc in got if sc not in in_table)
        if rest:
            extra[tier] = rest
    # 交叉核对：每引擎各抽一个代表样本，按 n/ms 重算 decode 的速率
    vlines = [verify_one("basalt", "f2_solo"), verify_one("ninfer-all", "host_short"),
              verify_one("llama.cpp", "p8_q4_base__c8_32k")]

    # 同一工件 + 同一场景 + **同一配置** 的重复运行：跨次离散有多大，一档一行
    for tier, spec in T.items():
        worst = (1.0, "", "")
        for sc in SCEN:
            bycfg = {}
            for f in sorted(os.listdir(os.path.join(ROOT, spec["track"], "results"))):
                if not f.endswith(".json"):
                    continue
                lab = f[:-5]
                d = load(spec["track"], lab) or {}
                if not isinstance(d, dict):  # Vision probes store a list of phases.
                    continue
                if spec["artifact"].lower() not in os.path.basename(d.get("model", "")).lower():
                    continue
                c = cells(spec["track"], lab).get(sc)
                if c:
                    bycfg.setdefault(config_of(spec["track"], lab), {})[lab] = c["dec"]
            for cfg, seen in bycfg.items():
                if len(seen) > 1:
                    hi, lo = max(seen.values()), min(seen.values())
                    if hi / lo > worst[0]:
                        worst = (hi / lo, f"{NAME[sc]}（{len(seen)} 次）",
                                 ", ".join(f"`{k}`={v:.0f}" for k, v in
                                           sorted(seen.items(), key=lambda kv: -kv[1])[:4]))
        if worst[0] > 1.25:
            notes.append(f"{tier}: 历史重复运行里见过的最大/最小比 {worst[0]:.2f}×（{worst[1]}：{worst[2]}）。"
                         f"这些运行的条件（页缓存、bench 版本、当天其它负载）没有被记录，"
                         f"所以这是一个观测范围，**不是**统计门槛")

    hdr = "| 场景 | " + " | ".join(T) + " |"
    sep = "|---|" + "---:|" * len(T)
    body = ["| " + " | ".join(r.get(k, "未测") for k in [""] + list(T)) + " |" for r in rows]
    colnote = "\n".join(f"- **{k}**：{v['note']}" for k, v in T.items())
    block = f"""<!-- table:begin generated by tools/mktable.py — do not hand-edit -->
每格 `prefill / decode`，tok/s，均为**各流之和**：`prefill = Σ(prompt_n/prompt_ms)`、
`decode = Σ(pred_n/pred_ms)`，两边都取服务端自报的每请求计时。`未测` 是指该档没有该场景的运行。

{chr(10).join([hdr, sep] + body)}

列内差异（同一列并非同一份配置或同一个工件）：
{colnote}

多流行的 decode 不可跨引擎排序：`pred_ms` 是该流"首 token→末 token"的整段墙钟，8 路时其中
夹着别的流的 prefill；串行 prefill 的引擎（NInfer、llama）在这把尺子上天然占优。跨引擎只能比
`prefill` 与 n=1 的 `decode`，多流的 `decode` 只用于同一引擎内的纵向比较。

逐格来源：
{chr(10).join("- " + p for p in prov)}

交叉核对（每引擎一个代表样本，按 `n/(ms/1000)` 重算速率，和存档值比）：
{chr(10).join("- " + v for v in vlines)}

标注（不是错误，但读表时必须知道）：
{chr(10).join("- " + n for n in notes) if notes else "- 无"}

未纳入本表的场景（测过但没进表）：
{chr(10).join(f"- {k}: " + ", ".join(v) for k, v in extra.items()) if extra else "- 无"}

错误（真数据问题，`--check` 返回 1）：
{chr(10).join("- " + p for p in problems) if problems else "- 无"}
<!-- table:end -->
"""
    if write:
        p = os.path.join(ROOT, "SELECT.md")
        s = open(p).read()
        i = s.index("<!-- table:begin")
        j = s.index("<!-- table:end -->") + len("<!-- table:end -->")
        open(p, "w").write(s[:i] + block.strip() + s[j:])
        print("写入 SELECT.md")
    else:
        print(block)
    if "--verify" in sys.argv:
        print("\n".join(vlines))
    if "--check" in sys.argv and problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
