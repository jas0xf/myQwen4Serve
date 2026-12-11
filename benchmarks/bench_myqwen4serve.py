#!/usr/bin/env python3
"""Standardized Benchmark Suite for myQwen4Serve (Qwen4-35B-A3B + DFlash2 Optimal Tree + Seal2 HiSparse).

Follows Seppia / llm-serving-bench v3.3 / Strata / Basalt measurement conventions:
  - OpenAI-compatible HTTP SSE streaming (`stream=True`, `stream_options={"include_usage": True}`)
  - Separates TTFT, ITL/TPOT, Decode tok/s = (completion_tokens - 1) / (t_end - t_first_token),
    End-to-End tok/s = completion_tokens / (t_end - t_start), and Max SSE Inter-Chunk Gap (ms)
  - Captures exact DFlash2 speculative acceptance deltas (`pos0`..`pos6`, `tok/round`),
    prefix cache hit rate, HiSparse host H2D transfer bytes, GPU telemetry, and host RAM
  - Suites:
      1. single  : c=1 across `short`, `code`, `math`, and multi-turn `agent` (t=0.0 & t=0.6)
      2. scaling : Concurrency scaling c=1, 3, 6, 12, 18, 24 across all 3 DP3 GPUs (code & mixed)
      3. longctx : 32K & 128K cold prefill + warm prefix-cache decode + needle-in-a-haystack + 12x cached swarm resume
      4. isolate : Live proxy (:18042) workload isolation (4x ephemeral_buf + 2x interactive streaming agents)
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any


MODEL = os.environ.get("BENCH_MODEL", "qwen4-35b-a3b")
PROXY_URL = os.environ.get("BENCH_PROXY_URL", "http://127.0.0.1:18042")
BACKEND_PORTS = [int(p) for p in os.environ.get("BENCH_PORTS", "18150,18151,18152").split(",")]


SHORT_PROMPTS = [
    "Explain why B+ trees are preferred over binary search trees for database storage engines. Be concise and structured.",
    "Compare TCP Cubic and TCP BBR congestion control mechanisms in 5 clear bullet points.",
    "What is false sharing in multi-core CPUs, how does it affect cache coherence protocols (MESI), and how do you eliminate it?",
    "Summarize the difference between Raft and Paxos leader election and log commitment guarantees.",
]

CODE_PROMPTS = [
    "Write a complete, production-grade Python asyncio token-bucket rate limiter with per-key limits, burst capacity, wait-with-timeout, and pytest unit tests.",
    "Implement a lock-free single-producer single-consumer (SPSC) ring buffer in modern C++20 using std::atomic with acquire/release memory ordering, cache-line padding, and a benchmark harness.",
    "Write a Rust implementation of an LRU-K cache supporting O(1) get/put with generic keys and values, intrusive doubly-linked list or slab indices, and thorough unit tests.",
    "Write a CUDA C++ warp-level parallel prefix scan (exclusive Blelloch/Hillis-Steele using __shfl_up_sync) and block-wide segmented scan kernel with host launch wrapper.",
]

MATH_PROMPTS = [
    "Derive the closed-form formula for the expected number of accepted tokens in speculative decoding with draft length K and constant per-token acceptance probability p, then compute it for K=7 and p=0.75.",
    "Prove that for any n x n symmetric positive-definite matrix A, the Cholesky factorization A = L L^T exists and is unique (with positive diagonal entries in L). Show each induction step clearly.",
    "Solve the recurrence T(n) = 2 T(n/2) + n log n using the recursion tree method, and verify the exact asymptotic tight bound Theta(n log^2 n).",
]

MIXED_PROMPTS = SHORT_PROMPTS + CODE_PROMPTS + MATH_PROMPTS


def snap_metrics(ports: list[int]) -> dict[str, float]:
    agg: dict[str, float] = {}
    for port in ports:
        try:
            txt = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5).read().decode()
        except Exception:
            continue
        for line in txt.splitlines():
            if not line or line.startswith("#"):
                continue
            if line.startswith("vllm:spec_decode_num_accepted_tokens_per_pos_total"):
                p = line.split('position="')[1].split('"')[0]
                k = f"pos_{p}"
                agg[k] = agg.get(k, 0.0) + float(line.split()[-1])
            elif line.startswith("vllm:"):
                k = line.split("{")[0].split()[0]
                try:
                    agg[k] = agg.get(k, 0.0) + float(line.split()[-1])
                except ValueError:
                    pass
    return agg


def delta_spec_stats(before: dict[str, float], after: dict[str, float]) -> dict[str, Any]:
    drafts = max(after.get("vllm:spec_decode_num_drafts_total", 0.0) - before.get("vllm:spec_decode_num_drafts_total", 0.0), 0.0)
    acc = max(after.get("vllm:spec_decode_num_accepted_tokens_total", 0.0) - before.get("vllm:spec_decode_num_accepted_tokens_total", 0.0), 0.0)
    hits = max(after.get("vllm:prefix_cache_hits_total", 0.0) - before.get("vllm:prefix_cache_hits_total", 0.0), 0.0)
    queries = max(after.get("vllm:prefix_cache_queries_total", 0.0) - before.get("vllm:prefix_cache_queries_total", 0.0), 0.0)
    hs_hits = max(after.get("vllm:hisparse_cache_hits_total", 0.0) - before.get("vllm:hisparse_cache_hits_total", 0.0), 0.0)
    hs_miss = max(after.get("vllm:hisparse_cache_misses_total", 0.0) - before.get("vllm:hisparse_cache_misses_total", 0.0), 0.0)
    h2d_b = max(after.get("vllm:hisparse_host_to_device_bytes_total", 0.0) - before.get("vllm:hisparse_host_to_device_bytes_total", 0.0), 0.0)
    pos = {}
    for k in range(8):
        dk = max(after.get(f"pos_{k}", 0.0) - before.get(f"pos_{k}", 0.0), 0.0)
        if drafts > 0 and dk > 0:
            pos[f"pos{k}"] = round(dk / drafts, 4)
    return {
        "draft_rounds": int(drafts),
        "accepted_tokens": int(acc),
        "tok_per_round": round(1.0 + acc / drafts, 3) if drafts > 0 else 0.0,
        "pos_rates": pos,
        "prefix_cache_hit_pct": round(100.0 * hits / queries, 2) if queries > 0 else 0.0,
        "hisparse_hits": int(hs_hits),
        "hisparse_misses": int(hs_miss),
        "hisparse_h2d_mb": round(h2d_b / 1e6, 2),
    }


def gpu_and_ram_snapshot() -> dict[str, Any]:
    gpus = []
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.free,memory.total,utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        for line in out.strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 8:
                gpus.append({
                    "gpu": int(p[0]),
                    "name": p[1],
                    "vram_used_mib": int(p[2]),
                    "vram_free_mib": int(p[3]),
                    "vram_total_mib": int(p[4]),
                    "util_pct": int(p[5]),
                    "temp_c": int(p[6]),
                    "power_w": float(p[7]),
                })
    except Exception:
        pass
    mem = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                parts = line.split()
                if parts[0] in ("MemTotal:", "MemAvailable:", "SwapTotal:", "SwapFree:"):
                    mem[parts[0][:-1]] = round(int(parts[1]) / (1024 * 1024), 2)
    except Exception:
        pass
    return {"gpus": gpus, "host_ram_gib": mem}


def stream_chat(
    base_url: str,
    messages: list[dict[str, str]],
    max_tokens: int = 512,
    temperature: float = 0.0,
    extra_headers: dict[str, str] | None = None,
    timeout: int = 300,
    thinking: bool | None = None,
    raw_prompt: str | None = None,
    cache_salt: str | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    endpoint = "/v1/chat/completions"
    if raw_prompt is not None:
        endpoint = "/v1/completions"
        del payload["messages"]
        payload.update(prompt=raw_prompt, ignore_eos=True)
    elif thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": thinking}
    if cache_salt is not None:
        payload["cache_salt"] = cache_salt
    if seed is not None:
        payload["seed"] = seed
    headers = {"Content-Type": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}{endpoint}",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    t_start = time.perf_counter()
    t_first: float | None = None
    t_prev: float | None = None
    max_gap_ms = 0.0
    usage: dict[str, Any] = {}
    chunks_text: list[str] = []
    chunks_reason: list[str] = []
    stream_finished = False

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                stream_finished = True
                break
            now = time.perf_counter()
            obj = json.loads(data_str)
            if "error" in obj:
                raise RuntimeError("Backend reported an SSE error")
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or choices[0].get("text") or ""
                r = delta.get("reasoning") or delta.get("reasoning_content") or ""
                if c or r:
                    if t_first is None:
                        t_first = now
                    elif t_prev is not None:
                        gap = (now - t_prev) * 1000.0
                        if gap > max_gap_ms:
                            max_gap_ms = gap
                    t_prev = now
                    if c:
                        chunks_text.append(c)
                    if r:
                        chunks_reason.append(r)
    t_end = time.perf_counter()
    if not stream_finished or t_first is None or not usage.get("completion_tokens"):
        raise RuntimeError("Incomplete SSE stream or missing token usage")

    prompt_tok = int(usage.get("prompt_tokens", 0))
    comp_tok = int(usage["completion_tokens"])
    cached_tok = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
    ttft_s = max(t_first - t_start, 1e-6)
    dec_s = max(t_end - t_first, 1e-6)
    tot_s = max(t_end - t_start, 1e-6)
    dec_tps = max(comp_tok - 1, 1) / dec_s if comp_tok > 1 else comp_tok / tot_s
    e2e_tps = comp_tok / tot_s
    tpot_ms = 1000.0 * dec_s / max(comp_tok - 1, 1)
    full_txt = ("".join(chunks_reason) + "\n" + "".join(chunks_text)).strip()
    clean = len(full_txt) >= 20 and not any(
        ch * 20 in full_txt for ch in set(full_txt) if ch not in (" ", "-", "=", "_", "*", "`", "\n")
    )
    return {
        "prompt_tokens": prompt_tok,
        "cached_tokens": cached_tok,
        "completion_tokens": comp_tok,
        "ttft_ms": round(ttft_s * 1000.0, 1),
        "decode_s": round(dec_s, 3),
        "total_s": round(tot_s, 3),
        "decode_tok_s": round(dec_tps, 2),
        "e2e_tok_s": round(e2e_tps, 2),
        "tpot_ms": round(tpot_ms, 3),
        "max_gap_ms": round(max_gap_ms, 1),
        "clean": clean,
        "text_head": full_txt[:120],
        "full_text": full_txt,
    }


def bench_single_suites(port: int) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}"
    print(f"\n=== SUITE 1: Single-Client (c=1) Standard Suites on :{port} ===")
    # Warmup
    stream_chat(url, [{"role": "user", "content": "Say OK."}], max_tokens=16, temperature=0.0)
    out: dict[str, Any] = {}

    suite_defs = [
        ("short", SHORT_PROMPTS, 512),
        ("code", CODE_PROMPTS, 1024),
        ("math", MATH_PROMPTS, 1024),
    ]
    for temp in (0.0, 0.6):
        tkey = f"temp_{str(temp).replace('.', '_')}"
        out[tkey] = {}
        for sname, prompts, max_tok in suite_defs:
            m0 = snap_metrics([port])
            runs = []
            for p in prompts:
                r = stream_chat(url, [{"role": "user", "content": p}], max_tokens=max_tok, temperature=temp)
                r_save = {k: v for k, v in r.items() if k != "full_text"}
                runs.append(r_save)
            m1 = snap_metrics([port])
            spec = delta_spec_stats(m0, m1)
            dec_rates = [r["decode_tok_s"] for r in runs]
            e2e_rates = [r["e2e_tok_s"] for r in runs]
            ttfbs = [r["ttft_ms"] for r in runs]
            gaps = [r["max_gap_ms"] for r in runs]
            summary = {
                "n_prompts": len(runs),
                "max_tokens": max_tok,
                "decode_tok_s_mean": round(statistics.mean(dec_rates), 1),
                "decode_tok_s_median": round(statistics.median(dec_rates), 1),
                "decode_tok_s_peak": round(max(dec_rates), 1),
                "e2e_tok_s_mean": round(statistics.mean(e2e_rates), 1),
                "ttft_ms_median": round(statistics.median(ttfbs), 1),
                "tpot_ms_median": round(statistics.median(r["tpot_ms"] for r in runs), 2),
                "max_gap_ms_max": round(max(gaps), 1),
                "all_clean": all(r["clean"] for r in runs),
                "spec": spec,
                "runs": runs,
            }
            out[tkey][sname] = summary
            print(
                f"  [{sname:5s} t={temp}] decode_mean={summary['decode_tok_s_mean']:5.1f} "
                f"peak={summary['decode_tok_s_peak']:5.1f} tok/s | ttft={summary['ttft_ms_median']:5.1f}ms "
                f"| t/r={spec['tok_per_round']:.2f} p0={spec['pos_rates'].get('pos0', 0):.2f} clean={summary['all_clean']}"
            )

    # Multi-turn agentic workflow with prefix caching (3 turns)
    m0 = snap_metrics([port])
    sys_msg = (
        "You are an expert distributed systems engineer debugging a high-throughput inference cluster. "
        + " ".join(f"System invariant #{i}: maintain strict zero-copy memory safety and deterministic recovery." for i in range(60))
    )
    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": "Analyze why tail latency spikes when cold 3K prefills share a decode batch. Give 3 root causes."}]
    t1 = stream_chat(url, msgs, max_tokens=384, temperature=0.0)
    msgs.append({"role": "assistant", "content": t1["full_text"]})
    msgs.append({"role": "user", "content": "Now propose a proxy-level routing rule to isolate those cold prefills onto a dedicated replica and write the Python predicate."})
    t2 = stream_chat(url, msgs, max_tokens=384, temperature=0.0)
    msgs.append({"role": "assistant", "content": t2["full_text"]})
    msgs.append({"role": "user", "content": "Write 3 concise pytest unit tests verifying that the routing predicate handles failover and congestion."})
    t3 = stream_chat(url, msgs, max_tokens=384, temperature=0.0)
    m1 = snap_metrics([port])
    agent_turns = [{k: v for k, v in t.items() if k != "full_text"} for t in (t1, t2, t3)]
    out["agent_multiturn"] = {"turns": agent_turns, "spec": delta_spec_stats(m0, m1)}
    print(
        f"  [agent 3-turn] T1(cold)={t1['decode_tok_s']:.1f} tok/s ttft={t1['ttft_ms']}ms | "
        f"T2(warm cached={t2['cached_tokens']}/{t2['prompt_tokens']})={t2['decode_tok_s']:.1f} tok/s ttft={t2['ttft_ms']}ms | "
        f"T3(warm cached={t3['cached_tokens']}/{t3['prompt_tokens']})={t3['decode_tok_s']:.1f} tok/s ttft={t3['ttft_ms']}ms"
    )
    return out


def bench_concurrency_scaling() -> dict[str, Any]:
    print("\n=== SUITE 2: 3-GPU DP3 Concurrency Scaling (c=1..24) ===")
    out: dict[str, Any] = {}
    configs = [
        ("code_t0", CODE_PROMPTS, 512, 0.0, [1, 3, 6, 12, 18, 24]),
        ("code_t06", CODE_PROMPTS, 512, 0.6, [1, 3, 6, 12, 18, 24]),
        ("mixed_t06", MIXED_PROMPTS, 512, 0.6, [12, 24]),
    ]
    for label, prompts, max_tok, temp, c_list in configs:
        out[label] = {}
        for c in c_list:
            m0 = snap_metrics(BACKEND_PORTS)
            jobs = []
            for i in range(c):
                port = BACKEND_PORTS[i % len(BACKEND_PORTS)]
                prompt = prompts[i % len(prompts)]
                # Add unique request prefix salt so each concurrent agent is independent
                msg = [{"role": "user", "content": f"[Agent-{label}-c{c}-id{i}] {prompt}"}]
                jobs.append((f"http://127.0.0.1:{port}", msg, max_tok, temp))
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=c) as ex:
                results = list(ex.map(lambda j: stream_chat(*j), jobs))
            wall = time.perf_counter() - t0
            m1 = snap_metrics(BACKEND_PORTS)
            spec = delta_spec_stats(m0, m1)
            tot_comp = sum(r["completion_tokens"] for r in results)
            dec_rates = [r["decode_tok_s"] for r in results]
            ttfbs = sorted(r["ttft_ms"] for r in results)
            gaps = [r["max_gap_ms"] for r in results]
            # The historical JSON key stores a sum of rates over different intervals.
            sum_dec = sum(dec_rates)
            wall_agg = tot_comp / wall
            p95_ttft = ttfbs[min(len(ttfbs) - 1, int(0.95 * len(ttfbs)))]
            entry = {
                "concurrency": c,
                "max_tokens": max_tok,
                "temperature": temp,
                "wall_s": round(wall, 3),
                "total_completion_tokens": tot_comp,
                "wall_agg_tok_s": round(wall_agg, 1),
                "overlapped_decode_agg_tok_s": round(sum_dec, 1),
                "per_req_decode_median": round(statistics.median(dec_rates), 1),
                "per_req_decode_min": round(min(dec_rates), 1),
                "per_req_decode_max": round(max(dec_rates), 1),
                "ttft_ms_median": round(statistics.median(ttfbs), 1),
                "ttft_ms_p95": round(p95_ttft, 1),
                "max_gap_ms_max": round(max(gaps), 1),
                "all_clean": all(r["clean"] for r in results),
                "spec": spec,
            }
            out[label][f"c{c}"] = entry
            print(
                f"  [{label:9s} c={c:2d}] wall_agg={entry['wall_agg_tok_s']:7.1f} "
                f"overlapped_dec={entry['overlapped_decode_agg_tok_s']:7.1f} tok/s | "
                f"med/req={entry['per_req_decode_median']:5.1f} ttft_med={entry['ttft_ms_median']:5.1f}ms "
                f"gap_max={entry['max_gap_ms_max']:5.1f}ms | t/r={spec['tok_per_round']:.2f} "
                f"p0={spec['pos_rates'].get('pos0', 0):.2f} clean={entry['all_clean']}"
            )
    return out


def make_long_doc(approx_tokens: int, tag: str, needle: str) -> str:
    # ~18 tokens per line -> n_lines = approx_tokens // 18
    n_lines = max(10, approx_tokens // 18)
    mid = n_lines // 2
    lines = []
    for i in range(n_lines):
        if i == mid:
            lines.append(f"CONFIDENTIAL_PASSKEY_RECORD: The exact verification passkey for {tag} is {needle}.")
        lines.append(
            f"[{tag}:{i:05d}] Distributed inference nodes coordinate KV page residency, "
            f"speculative tree verification, and Seal2 compressed host pools across SM80 GPUs."
        )
    return "\n".join(lines)


def bench_long_context_and_swarm(port: int) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}"
    print(f"\n=== SUITE 3: Long-Context (32K, 128K Needle + Warm Cache) & 12x Cached Swarm ===")
    out: dict[str, Any] = {}

    for target_tok, tag, needle in [
        (32000, "LC32K", "AMPERE-SEAL2-32768"),
        (128000, "LC128K", "ORION-HISPARSE-131072"),
    ]:
        doc = make_long_doc(target_tok, tag, needle)
        m0 = snap_metrics([port])
        # Cold prime + needle retrieval
        q1 = [{"role": "user", "content": doc + f"\n\nWhat is the exact verification passkey for {tag}? State the passkey verbatim and explain what the document describes in 2 sentences."}]
        r1 = stream_chat(url, q1, max_tokens=256, temperature=0.0, timeout=300)
        m1 = snap_metrics([port])
        found1 = needle in r1["full_text"]
        cold_prefill_tps = r1["prompt_tokens"] / max(r1["ttft_ms"] / 1000.0, 1e-3)

        # Warm prefix-cache hit continuation (Turn 2)
        q2 = q1 + [
            {"role": "assistant", "content": r1["full_text"]},
            {"role": "user", "content": "Now write a concise Python dataclass to track KV cache blocks, host spill rate, and passkey verification status."},
        ]
        r2 = stream_chat(url, q2, max_tokens=512, temperature=0.0, timeout=300)
        m2 = snap_metrics([port])

        out[tag] = {
            "cold": {
                **{k: v for k, v in r1.items() if k != "full_text"},
                "cold_prefill_tok_s": round(cold_prefill_tps, 1),
                "needle_found": found1,
                "spec": delta_spec_stats(m0, m1),
            },
            "warm_followup": {
                **{k: v for k, v in r2.items() if k != "full_text"},
                "spec": delta_spec_stats(m1, m2),
            },
        }
        print(
            f"  [{tag:6s}] COLD prompt={r1['prompt_tokens']:,} ttft={r1['ttft_ms']/1000:.2f}s "
            f"prefill={cold_prefill_tps:,.0f} tok/s dec={r1['decode_tok_s']:.1f} tok/s NEEDLE={found1} | "
            f"WARM cached={r2['cached_tokens']:,}/{r2['prompt_tokens']:,} ttft={r2['ttft_ms']:.0f}ms "
            f"dec={r2['decode_tok_s']:.1f} tok/s hs_h2d={out[tag]['warm_followup']['spec']['hisparse_h2d_mb']}MB"
        )

    # 12x Cached Long-Context Agents (12 x ~32K = 384K active cached histories) resuming simultaneously across all 3 GPUs!
    print("  Priming 12 independent ~32K agent histories (4 per GPU)...")
    agent_docs = []
    for a in range(12):
        p_port = BACKEND_PORTS[a % 3]
        needle = f"SWARM-AGENT-{a:02d}-KEY-{1000 + a * 37}"
        doc = make_long_doc(32000, f"SWARM{a:02d}", needle)
        agent_docs.append((p_port, a, doc, needle))

    def prime_agent(item):
        p_port, a, doc, needle = item
        q = [{"role": "user", "content": doc + f"\n\nAcknowledge receipt of SWARM{a:02d} in 1 short sentence."}]
        r = stream_chat(f"http://127.0.0.1:{p_port}", q, max_tokens=48, temperature=0.0, timeout=300)
        return p_port, a, q + [{"role": "assistant", "content": r["full_text"]}], needle, r["prompt_tokens"]

    with ThreadPoolExecutor(max_workers=6) as ex:
        primed = list(ex.map(prime_agent, agent_docs))

    print("  Resuming all 12 cached ~32K agents simultaneously...")
    m0 = snap_metrics(BACKEND_PORTS)
    t0 = time.perf_counter()

    def resume_agent(item):
        p_port, a, hist, needle, p_tok = item
        q = hist + [{
            "role": "user",
            "content": f"Retrieve the exact verification passkey for SWARM{a:02d} verbatim, then write a 20-line Python health-check function for this agent.",
        }]
        r = stream_chat(f"http://127.0.0.1:{p_port}", q, max_tokens=384, temperature=0.6, timeout=300)
        r["needle_found"] = needle in r["full_text"]
        r["agent_id"] = a
        r["port"] = p_port
        return {k: v for k, v in r.items() if k != "full_text"}

    with ThreadPoolExecutor(max_workers=12) as ex:
        resumed = list(ex.map(resume_agent, primed))
    wall = time.perf_counter() - t0
    m1 = snap_metrics(BACKEND_PORTS)
    spec = delta_spec_stats(m0, m1)
    tot_comp = sum(r["completion_tokens"] for r in resumed)
    tot_cached = sum(r["cached_tokens"] for r in resumed)
    tot_prompt = sum(r["prompt_tokens"] for r in resumed)
    dec_rates = [r["decode_tok_s"] for r in resumed]
    ttfbs = [r["ttft_ms"] for r in resumed]
    gaps = [r["max_gap_ms"] for r in resumed]
    needles_ok = sum(1 for r in resumed if r["needle_found"])
    out["swarm_12x32k_resume"] = {
        "num_agents": 12,
        "total_prompt_tokens": tot_prompt,
        "total_cached_tokens": tot_cached,
        "cache_hit_pct": round(100.0 * tot_cached / max(tot_prompt, 1), 2),
        "needles_found": f"{needles_ok}/12",
        "wall_s": round(wall, 3),
        "total_completion_tokens": tot_comp,
        "wall_agg_tok_s": round(tot_comp / wall, 1),
        "overlapped_decode_agg_tok_s": round(sum(dec_rates), 1),
        "per_req_decode_median": round(statistics.median(dec_rates), 1),
        "ttft_ms_median": round(statistics.median(ttfbs), 1),
        "max_gap_ms_max": round(max(gaps), 1),
        "all_clean": all(r["clean"] for r in resumed),
        "spec": spec,
    }
    print(
        f"  [12x32K Swarm Resume] cached={tot_cached:,}/{tot_prompt:,} ({out['swarm_12x32k_resume']['cache_hit_pct']}%) "
        f"needles={needles_ok}/12 | wall_agg={tot_comp/wall:.1f} overlapped={sum(dec_rates):.1f} tok/s "
        f"med/req={statistics.median(dec_rates):.1f} ttft_med={statistics.median(ttfbs):.0f}ms gap_max={max(gaps):.0f}ms"
    )
    return out


def bench_proxy_isolation() -> dict[str, Any]:
    print(f"\n=== SUITE 4: Proxy Workload Isolation ({PROXY_URL}) ===")
    stop_ev = threading.Event()
    buf_results: list[dict[str, Any]] = []
    buf_lock = threading.Lock()

    # Background 4x continuous ~3K cold non-streaming ephemeral_buf clients
    buf_doc = "\n".join(f"[buf {i}] Stateless classification snippet about network packets and logs." for i in range(160))

    def buf_worker(wid: int):
        seq = 0
        while not stop_ev.is_set():
            seq += 1
            body = json.dumps({
                "model": MODEL,
                "messages": [{"role": "user", "content": f"[EPHEMERAL-{wid}-{seq}] {buf_doc}\nClassify this log in 2 sentences."}],
                "max_tokens": 96,
                "temperature": 0.0,
                "stream": False,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{PROXY_URL}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = json.loads(r.read().decode())
                dt = time.perf_counter() - t0
                with buf_lock:
                    buf_results.append({
                        "status": 200,
                        "prompt_tokens": data["usage"]["prompt_tokens"],
                        "completion_tokens": data["usage"]["completion_tokens"],
                        "total_s": round(dt, 3),
                    })
            except Exception as e:
                with buf_lock:
                    buf_results.append({"status": 500, "error": str(e)})

    threads = [threading.Thread(target=buf_worker, args=(w,), daemon=True) for w in range(4)]
    for t in threads:
        t.start()
    time.sleep(1.5)  # Let background ephemeral_buf traffic saturate GPU 2

    # Simultaneously run 2 interactive streaming sessions through the proxy!
    def run_stream_agent(aid: int):
        return stream_chat(
            PROXY_URL,
            [{"role": "user", "content": CODE_PROMPTS[aid % len(CODE_PROMPTS)]}],
            max_tokens=512,
            temperature=0.6,
            extra_headers={"x-session-id": f"bench-iso-stream-{aid}-{int(time.time())}"},
        )

    with ThreadPoolExecutor(max_workers=2) as ex:
        s_res = list(ex.map(run_stream_agent, [0, 1]))
    stop_ev.set()
    for t in threads:
        t.join(timeout=15)

    stream_clean = [{k: v for k, v in r.items() if k != "full_text"} for r in s_res]
    out = {
        "background_ephemeral_buf_completed": len(buf_results),
        "background_ephemeral_buf_ok": sum(1 for x in buf_results if x.get("status") == 200),
        "interactive_streaming_agents": stream_clean,
        "streaming_decode_tok_s_mean": round(statistics.mean(r["decode_tok_s"] for r in stream_clean), 1),
        "streaming_ttft_ms_max": round(max(r["ttft_ms"] for r in stream_clean), 1),
        "streaming_max_gap_ms_max": round(max(r["max_gap_ms"] for r in stream_clean), 1),
    }
    print(
        f"  [Isolation] bg_ephemeral_buf={out['background_ephemeral_buf_ok']}/{out['background_ephemeral_buf_completed']} OK | "
        f"2x streaming agents: decode_mean={out['streaming_decode_tok_s_mean']:.1f} tok/s "
        f"ttft_max={out['streaming_ttft_ms_max']:.1f}ms max_gap={out['streaming_max_gap_ms_max']:.1f}ms"
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", default="single,scaling,longctx,isolate")
    ap.add_argument("--out", default="myqwen4serve-metrics.json")
    args = ap.parse_args()
    selected = [s.strip() for s in args.suites.split(",") if s.strip()]

    report: dict[str, Any] = {
        "schema": "myQwen4Serve-bench-v1 (aligned with llm-serving-bench v3.3 / Seppia / Strata)",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": MODEL,
        "topology": "DP3 (3x TP1, zero PCIe AllReduce)",
        "backend_ports": BACKEND_PORTS,
        "proxy_url": PROXY_URL,
        "system_before": gpu_and_ram_snapshot(),
        "suites": {},
    }

    if "single" in selected:
        report["suites"]["single"] = bench_single_suites(BACKEND_PORTS[0])
    if "scaling" in selected:
        report["suites"]["scaling"] = bench_concurrency_scaling()
    if "longctx" in selected:
        report["suites"]["longctx"] = bench_long_context_and_swarm(BACKEND_PORTS[0])
    if "isolate" in selected:
        report["suites"]["isolate"] = bench_proxy_isolation()

    report["system_after"] = gpu_and_ram_snapshot()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved complete benchmark receipt to {args.out}")


if __name__ == "__main__":
    main()
