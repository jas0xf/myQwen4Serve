#!/usr/bin/env python3
"""Benchmark 12 already-cached 1M-token agent histories resuming together on 3-GPU Asymmetric DP2 Swarm.

Replica 1 (TP2 GPUs 0 & 2, :18152): Agents 0..7 (8 unique 1M histories)
Replica 2 (TP1 GPU 1,      :18151): Agents 8..11 (4 unique 1M histories)

Each agent has a unique 1,000,000-token history with a unique secret needle buried near token ~5,000
(deep in Seal2 2-bit host RAM!) so we verify 100% cache hit, verbatim long-range recall, DFlash2
acceptance, Seal2 miss/hit telemetry, per-agent latency/throughput, and aggregate swarm throughput.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import statistics
import subprocess
import threading
import time
from urllib.request import Request, urlopen

TP2_URL = "http://127.0.0.1:18152"
TP1_URL = "http://127.0.0.1:18151"
MODEL = "qwen4-swarm"
BLOCK_SIZE = 2304


def parse_metrics(url: str) -> dict[str, float]:
    txt = urlopen(url + "/metrics", timeout=10).read().decode()
    out: dict[str, float] = {}
    targets = (
        "vllm:spec_decode_num_drafts_total",
        "vllm:spec_decode_num_draft_tokens_total",
        "vllm:spec_decode_num_accepted_tokens_total",
        "vllm:hisparse_cache_hits_total",
        "vllm:hisparse_cache_misses_total",
        "vllm:hisparse_h2d_bytes_total",
        "vllm:hisparse_host_kv_cache_usage_perc",
        "vllm:prefix_cache_queries_total",
        "vllm:prefix_cache_hits_total",
    )
    for line in txt.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        for k in targets:
            if line.startswith(k + "{") or line.startswith(k + " "):
                out[k] = out.get(k, 0.0) + float(line.split()[-1])
        if line.startswith("vllm:spec_decode_num_accepted_tokens_per_pos_total{"):
            pos = line.split('position="')[1].split('"')[0]
            out[f"pos_{pos}"] = out.get(f"pos_{pos}", 0.0) + float(line.split()[-1])
    return out


def delta_metrics(m0: dict[str, float], m1: dict[str, float]) -> dict:
    drafts = m1.get("vllm:spec_decode_num_drafts_total", 0) - m0.get("vllm:spec_decode_num_drafts_total", 0)
    dtoks = m1.get("vllm:spec_decode_num_draft_tokens_total", 0) - m0.get("vllm:spec_decode_num_draft_tokens_total", 0)
    acc = m1.get("vllm:spec_decode_num_accepted_tokens_total", 0) - m0.get("vllm:spec_decode_num_accepted_tokens_total", 0)
    hits = m1.get("vllm:hisparse_cache_hits_total", 0) - m0.get("vllm:hisparse_cache_hits_total", 0)
    misses = m1.get("vllm:hisparse_cache_misses_total", 0) - m0.get("vllm:hisparse_cache_misses_total", 0)
    h2d = m1.get("vllm:hisparse_h2d_bytes_total", 0) - m0.get("vllm:hisparse_h2d_bytes_total", 0)
    per_pos = [int(m1.get(f"pos_{i}", 0) - m0.get(f"pos_{i}", 0)) for i in range(7)]
    return {
        "drafts": int(drafts),
        "draft_tokens": int(dtoks),
        "accepted": int(acc),
        "accept_pct": round(100.0 * acc / dtoks, 2) if dtoks > 0 else 0.0,
        "per_pos": per_pos,
        "hisparse_hits": int(hits),
        "hisparse_misses": int(misses),
        "hisparse_hit_pct": round(100.0 * hits / (hits + misses), 2) if (hits + misses) > 0 else 100.0,
        "hisparse_h2d_mb": round(h2d / 1e6, 2),
        "host_pool_usage_pct": round(m1.get("vllm:hisparse_host_kv_cache_usage_perc", 0.0) * 100.0, 2),
    }


def tokenize_via_server(url: str, text: str) -> list[int]:
    body = json.dumps({"model": MODEL, "prompt": text, "add_special_tokens": False}).encode()
    req = Request(url + "/tokenize", data=body, headers={"Content-Type": "application/json"})
    resp = json.loads(urlopen(req, timeout=60).read().decode())
    return resp["tokens"]


def build_agent_history(agent_id: int, base_filler_ids: list[int], url: str, target_cached_tokens: int) -> dict:
    """Build a unique 1M-token agent history aligned so the primed prefix ends right past target_cached_tokens."""
    code = f"SWARM-AGENT-{agent_id:02d}-KEY-{7300 + agent_id * 137:04d}-AMPERE"
    header = (
        f"<|im_start|>system\nYou are Swarm Agent #{agent_id:02d} in a 12-agent distributed systems engineering team. "
        f"Remember your private session archive record verbatim.<|im_end|>\n"
        f"<|im_start|>user\n[AGENT #{agent_id:02d} ARCHIVE RECORD #1]: "
        f"The secret verification code for Agent #{agent_id:02d} is {code}. "
        f"Below is your full 1M-token engineering telemetry log for Session #{agent_id:02d}.\n\n"
    )
    header_ids = tokenize_via_server(url, header)
    # Bury the needle inside Block 2 (~5,000 tokens in) so it is 100% evicted to Seal2 host RAM!
    lead_in_len = 4800
    lead_in = base_filler_ids[:lead_in_len]
    # Rotate base_filler_ids uniquely per agent so EVERY agent has 100% unique token blocks (zero cross-agent prefix sharing!)
    rot = (agent_id * 3571 + 919) % len(base_filler_ids)
    rotated = base_filler_ids[rot:] + base_filler_ids[:rot]
    # Perturb every 2304-token block's first token uniquely by agent_id so no hash collision across agents
    need = target_cached_tokens - len(lead_in) - len(header_ids)
    reps = (need + len(rotated) - 1) // len(rotated)
    body = (rotated * reps)[:need]
    prefix = lead_in + header_ids + body
    assert len(prefix) == target_cached_tokens
    # Stamp unique agent marker at block boundaries so every block hash is 100% unique per agent
    for b in range(0, len(prefix), BLOCK_SIZE):
        if b >= lead_in_len + len(header_ids):
            prefix[b] = (prefix[b] + agent_id * 37 + (b // BLOCK_SIZE) * 13 + 7) % 100_000
    prime_tail = tokenize_via_server(url, "\nEnd of engineering log. Acknowledge receipt briefly.<|im_end|>\n<|im_start|>assistant\n")
    turn1_tail = tokenize_via_server(
        url,
        f"\nSwarm coordinator sync (Wave 1, Agent #{agent_id:02d}): "
        f"First state your exact [AGENT #{agent_id:02d} ARCHIVE RECORD #1] verification code verbatim, "
        f"then write a detailed 200-word technical status report covering memory hierarchy, sparse KV indexing, "
        f"speculative decoding latency, and coordination checkpoints for your assigned subsystem.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
    )
    turn2_tail = tokenize_via_server(
        url,
        f"\nSwarm coordinator sync (Wave 2, Agent #{agent_id:02d}): "
        f"Confirm your [AGENT #{agent_id:02d} ARCHIVE RECORD #1] verification code again, "
        f"then produce a comprehensive 400-word execution plan detailing failure recovery, load balancing, "
        f"bandwidth budgeting, and verification metrics for the next swarm iteration.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
    )
    return {
        "agent_id": agent_id,
        "url": url,
        "replica": "tp2" if url == TP2_URL else "gpu1",
        "salt": f"swarm-agent-{agent_id:02d}-v1",
        "needle": code,
        "prefix": prefix,  # exact multiple of 2304 tokens!
        "prime_prompt": prefix + prime_tail,
        "wave1_prompt": prefix + turn1_tail,
        "wave2_prompt": prefix + turn2_tail,
    }


def stream_completion(url: str, prompt_ids: list[int], salt: str, max_tokens: int, ignore_eos: bool = True, timeout: float = 1200.0) -> dict:
    body = {
        "model": MODEL,
        "prompt": prompt_ids,
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 0,
        "ignore_eos": ignore_eos,
        "add_special_tokens": False,
        "cache_salt": salt,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = Request(url + "/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    ttft = None
    usage = None
    chunks = []
    with urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data: "):
                continue
            pl = line[6:]
            if pl == "[DONE]":
                break
            obj = json.loads(pl)
            if obj.get("choices"):
                txt = obj["choices"][0].get("text") or ""
                if ttft is None and txt:
                    ttft = time.monotonic() - t0
                chunks.append(txt)
            if obj.get("usage"):
                usage = obj["usage"]
    total = time.monotonic() - t0
    ttft = ttft or total
    dec_s = max(total - ttft, 1e-6)
    comp = (usage or {}).get("completion_tokens", 0)
    cached = (((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
    text = "".join(chunks)
    return {
        "prompt_tokens": len(prompt_ids),
        "cached_tokens": cached,
        "completion_tokens": comp,
        "ttft_s": round(ttft, 4),
        "decode_s": round(dec_s, 4),
        "total_s": round(total, 4),
        "decode_tok_s": round(max(comp - 1, 1) / dec_s, 2) if comp > 1 else 0.0,
        "e2e_tok_s": round(comp / total, 2),
        "text": text,
    }


def sample_telemetry(stop_evt: threading.Event, out_list: list[dict]) -> None:
    while not stop_evt.is_set():
        try:
            gpu_raw = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                text=True, timeout=5,
            ).strip().splitlines()
            gpus = []
            for row in gpu_raw:
                idx, util, used, tot = [int(x.strip()) for x in row.split(",")]
                gpus.append({"gpu": idx, "util": util, "used_mib": used, "total_mib": tot})
            mem_raw = subprocess.check_output(["free", "-m"], text=True, timeout=5).splitlines()[1].split()
            out_list.append({
                "ts": round(time.monotonic(), 2),
                "gpus": gpus,
                "ram_used_mb": int(mem_raw[2]),
                "ram_avail_mb": int(mem_raw[6]),
            })
        except Exception:
            pass
        stop_evt.wait(1.0)


def run_synchronized_wave(name: str, agents: list[dict], prompt_key: str, max_tokens: int) -> dict:
    m0_tp2 = parse_metrics(TP2_URL)
    m0_tp1 = parse_metrics(TP1_URL)
    telemetry: list[dict] = []
    stop_evt = threading.Event()
    sampler = threading.Thread(target=sample_telemetry, args=(stop_evt, telemetry), daemon=True)
    sampler.start()

    barrier = threading.Barrier(len(agents))
    t_wave_start = [0.0]

    def worker(ag):
        barrier.wait()
        if ag["agent_id"] == agents[0]["agent_id"]:
            t_wave_start[0] = time.monotonic()
        r = stream_completion(ag["url"], ag[prompt_key], ag["salt"], max_tokens=max_tokens, ignore_eos=True)
        r["agent_id"] = ag["agent_id"]
        r["replica"] = ag["replica"]
        r["needle"] = ag["needle"]
        r["needle_found"] = ag["needle"] in r["text"]
        r["text_head"] = r["text"][:160]
        del r["text"]
        return r

    t0 = time.monotonic()
    recs = []
    with ThreadPoolExecutor(max_workers=len(agents)) as pool:
        futs = [pool.submit(worker, ag) for ag in agents]
        for f in as_completed(futs):
            recs.append(f.result())
    wall_s = time.monotonic() - (t_wave_start[0] or t0)
    stop_evt.set()
    sampler.join(timeout=3)

    m1_tp2 = parse_metrics(TP2_URL)
    m1_tp1 = parse_metrics(TP1_URL)
    recs.sort(key=lambda x: x["agent_id"])

    total_comp = sum(r["completion_tokens"] for r in recs)
    min_ttft = min(r["ttft_s"] for r in recs)
    med_ttft = statistics.median(r["ttft_s"] for r in recs)
    max_ttft = max(r["ttft_s"] for r in recs)
    pure_decode_wall = max(wall_s - min_ttft, 1e-6)
    sum_per_agent_tok_s = sum(r["decode_tok_s"] for r in recs)

    gpu_utils = {0: [], 1: [], 2: []}
    for s in telemetry:
        for g in s["gpus"]:
            if g["gpu"] in gpu_utils:
                gpu_utils[g["gpu"]].append(g["util"])

    summary = {
        "wave": name,
        "num_agents": len(agents),
        "max_tokens": max_tokens,
        "wall_s": round(wall_s, 3),
        "total_output_tokens": total_comp,
        "aggregate_e2e_tok_s": round(total_comp / wall_s, 2),
        "aggregate_decode_tok_s": round((total_comp - len(agents)) / pure_decode_wall, 2),
        "sum_per_agent_decode_tok_s": round(sum_per_agent_tok_s, 2),
        "per_agent_decode_tok_s": {
            "min": round(min(r["decode_tok_s"] for r in recs), 2),
            "median": round(statistics.median(r["decode_tok_s"] for r in recs), 2),
            "max": round(max(r["decode_tok_s"] for r in recs), 2),
            "tp2_median": round(statistics.median([r["decode_tok_s"] for r in recs if r["replica"] == "tp2"]), 2) if any(r["replica"] == "tp2" for r in recs) else None,
            "gpu1_median": round(statistics.median([r["decode_tok_s"] for r in recs if r["replica"] == "gpu1"]), 2) if any(r["replica"] == "gpu1" for r in recs) else None,
        },
        "ttft_s": {
            "min": round(min_ttft, 3),
            "median": round(med_ttft, 3),
            "max": round(max_ttft, 3),
        },
        "cached_hits_full": sum(1 for r in recs if r["cached_tokens"] >= 990_000),
        "needles_found": sum(1 for r in recs if r["needle_found"]),
        "tp2_metrics": delta_metrics(m0_tp2, m1_tp2),
        "gpu1_metrics": delta_metrics(m0_tp1, m1_tp1),
        "mean_gpu_util_pct": {f"gpu{k}": round(statistics.mean(v), 1) if v else 0.0 for k, v in gpu_utils.items()},
        "min_ram_avail_mb": min((s["ram_avail_mb"] for s in telemetry), default=0),
        "requests": recs,
    }
    print(f"\n=== WAVE {name} SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "requests"}, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", type=Path, default=Path("."))
    ap.add_argument("--tp2-agents", type=int, default=8)
    ap.add_argument("--gpu1-agents", type=int, default=4)
    ap.add_argument("--target-cached-tokens", type=int, default=999936, help="Exact multiple of 2304 (434*2304=999936)")
    ap.add_argument("--phase1-only", action="store_true", help="Only prime & test 1 agent on TP2 + 1 agent on GPU1")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    fixture = json.loads((args.trial / "hisparse-128k-control-ids.json").read_text())
    base_filler = fixture["prime"]

    total_tp2 = 1 if args.phase1_only else args.tp2_agents
    total_gpu1 = 1 if args.phase1_only else args.gpu1_agents

    print(f"Building {total_tp2} TP2 + {total_gpu1} GPU1 unique {args.target_cached_tokens}-tok agent histories...", flush=True)
    tp2_agents = [build_agent_history(i, base_filler, TP2_URL, args.target_cached_tokens) for i in range(total_tp2)]
    gpu1_agents = [build_agent_history(args.tp2_agents + i, base_filler, TP1_URL, args.target_cached_tokens) for i in range(total_gpu1)]
    all_agents = tp2_agents + gpu1_agents

    results = {
        "config": {
            "tp2_agents": total_tp2,
            "gpu1_agents": total_gpu1,
            "target_cached_tokens": args.target_cached_tokens,
            "phase1_only": args.phase1_only,
        },
        "priming": [],
        "waves": [],
    }

    # Prime TP2 agents and GPU1 agents IN PARALLEL (sequential within each replica for clean peak prefill speed!)
    def prime_replica(replica_name: str, agent_list: list[dict]) -> list[dict]:
        out = []
        for idx, ag in enumerate(agent_list):
            t0 = time.monotonic()
            r = stream_completion(ag["url"], ag["prime_prompt"], ag["salt"], max_tokens=4, ignore_eos=True, timeout=1200.0)
            elapsed = time.monotonic() - t0
            rec = {
                "agent_id": ag["agent_id"],
                "replica": replica_name,
                "prompt_tokens": r["prompt_tokens"],
                "cached_tokens": r["cached_tokens"],
                "prime_s": round(elapsed, 2),
                "prefill_tok_s": round(r["prompt_tokens"] / elapsed, 1),
            }
            print(f"[PRIME {replica_name} {idx+1}/{len(agent_list)}] agent={ag['agent_id']} prompt={r['prompt_tokens']} cached={r['cached_tokens']} time={elapsed:.1f}s ({rec['prefill_tok_s']} tok/s)", flush=True)
            out.append(rec)
        return out

    t_prime_start = time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_tp2 = pool.submit(prime_replica, "tp2", tp2_agents)
        f_gpu1 = pool.submit(prime_replica, "gpu1", gpu1_agents)
        prime_recs = f_tp2.result() + f_gpu1.result()
    prime_wall_s = time.monotonic() - t_prime_start
    prime_recs.sort(key=lambda x: x["agent_id"])
    results["priming"] = prime_recs
    results["priming_wall_s"] = round(prime_wall_s, 2)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nALL {len(all_agents)} UNIQUE 1M HISTORIES PRIMED IN {prime_wall_s:.1f}s!", flush=True)

    # Wave 1: All cached 1M agents resume together simultaneously (256 output tokens each)
    w1 = run_synchronized_wave(f"{len(all_agents)}x1m_resume_256", all_agents, "wave1_prompt", max_tokens=256)
    results["waves"].append(w1)
    args.output.write_text(json.dumps(results, indent=2) + "\n")

    # Wave 2: All cached 1M agents resume together simultaneously (512 output tokens each)
    w2 = run_synchronized_wave(f"{len(all_agents)}x1m_resume_512", all_agents, "wave2_prompt", max_tokens=512)
    results["waves"].append(w2)
    args.output.write_text(json.dumps(results, indent=2) + "\n")

    # Wave 3: Single-agent 1M warm burst on TP2 and GPU1 individually (for single-client reference alongside 12 cached 1M histories)
    w3_tp2 = run_synchronized_wave("single_1m_burst_tp2", [tp2_agents[0]], "wave1_prompt", max_tokens=256)
    w3_gpu1 = run_synchronized_wave("single_1m_burst_gpu1", [gpu1_agents[0]], "wave1_prompt", max_tokens=256)
    results["waves"].extend([w3_tp2, w3_gpu1])
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print("\nBENCHMARK COMPLETE ->", args.output, flush=True)


if __name__ == "__main__":
    main()
