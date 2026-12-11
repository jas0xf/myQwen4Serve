#!/usr/bin/env python3
"""Live Stall & Stability Monitor + Forensic Analyzer for Qwen4 3-GPU Swarm.

Modes:
  --analyze-recent [N]  Parse last N lines of agentic-api.service diagnostics + live cluster snapshot.
  --watch               Continuous 5s sampler writing JSONL to --out and flagging [STALL] events.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from urllib.request import urlopen


def _snap_vllm(port: int) -> dict[str, float]:
    d: dict[str, float] = {}
    txt = urlopen(f"http://127.0.0.1:{port}/metrics", timeout=4).read().decode("utf-8", errors="replace")
    for line in txt.splitlines():
        if line.startswith("vllm:") and not line.startswith("#"):
            k = line.split("{")[0].split()[0]
            try:
                d[k] = d.get(k, 0.0) + float(line.split()[-1])
            except ValueError:
                pass
    return d


def _gpu_snap() -> list[dict[str, object]]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,memory.free,utilization.gpu,temperature.gpu,clocks.sm,clocks_event_reasons.active",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=4,
    )
    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 7:
            rows.append(
                {
                    "gpu": int(parts[0]),
                    "vram_used_mb": int(parts[1]),
                    "vram_free_mb": int(parts[2]),
                    "util_pct": int(parts[3]),
                    "temp_c": int(parts[4]),
                    "sm_mhz": int(parts[5]),
                    "throttle_hex": parts[6],
                }
            )
    return rows


def analyze_recent(lines: int) -> None:
    raw = subprocess.check_output(
        ["journalctl", "--user", "-u", "agentic-api.service", "-n", str(lines), "--no-pager"],
        text=True,
        timeout=15,
    )
    ends = []
    stalls = []
    errors = []
    for line in raw.splitlines():
        if 'phase="end"' in line:
            m = dict(re.findall(r'(\w+)=("[^"]*"|\S+)', line))
            el = int(m.get("elapsed_ms", 0))
            fb = int(m.get("first_body_ms", 0))
            inp = int(m.get("input_tokens", 0))
            out = int(m.get("output_tokens", 0))
            cac = int(m.get("cached_tokens", 0))
            st = m.get("status", "?")
            outc = m.get("outcome", "?").strip('"')
            fr = int(m.get("frames", 0))
            ts = line.split()[2] if len(line.split()) > 2 else ""
            rec = (ts, el, fb, inp, out, cac, st, outc, m.get("route", ""), fr)
            ends.append(rec)
            if fb >= 5000 or el >= 25000 or outc != "complete" or st != "200":
                stalls.append(rec)
        elif " ERROR " in line or " WARN " in line:
            errors.append(line.strip()[:180])

    print(f"=== Agentic-API Request Diagnostics (last {lines} journal lines) ===")
    print(f"Total completed requests: {len(ends)}")
    if ends:
        print(f"  Window: {ends[0][0]} .. {ends[-1][0]}")
        fbs = sorted(r[2] for r in ends)
        els = sorted(r[1] for r in ends)
        n = len(ends)
        print(
            f"  first_body_ms: med={statistics.median(fbs):.0f}ms  "
            f"p90={fbs[int(0.9*n)]:.0f}ms  p99={fbs[int(0.99*n)]:.0f}ms  max={fbs[-1]}ms"
        )
        print(
            f"  elapsed_ms:    med={statistics.median(els):.0f}ms  "
            f"p90={els[int(0.9*n)]:.0f}ms  p99={els[int(0.99*n)]:.0f}ms  max={els[-1]}ms"
        )
        small = [r for r in ends if r[3] < 7000]
        small_hit = [r for r in small if r[5] > 0]
        mid = [r for r in ends if 7000 <= r[3] < 20000]
        mid_hit = [r for r in mid if r[5] > 0]
        big = [r for r in ends if r[3] >= 20000]
        big_hit = [r for r in big if r[5] > 0]
        big_miss = [r for r in big if r[5] == 0]
        print(
            f"  Prompt buckets & cache hits:\n"
            f"    <7K:     {len(small):4d} reqs ({len(small_hit):4d} cached, {100*len(small_hit)/max(len(small),1):4.1f}%)\n"
            f"    7K-20K:  {len(mid):4d} reqs ({len(mid_hit):4d} cached, {100*len(mid_hit)/max(len(mid),1):4.1f}%)\n"
            f"    >=20K:   {len(big):4d} reqs ({len(big_hit):4d} cached, {len(big_miss):4d} ZERO-cache!)"
        )
        sse_reqs = [r for r in ends if r[9] > 2]
        nonsse_reqs = [r for r in ends if r[9] <= 2]
        print(f"  Streaming (frames>2): {len(sse_reqs)} | Non-streaming (frames<=2): {len(nonsse_reqs)}")
        sse_long = [r for r in sse_reqs if r[4] >= 100 and (r[1] - r[2]) > 50]
        if sse_long:
            tps = sorted(1000.0 * r[4] / (r[1] - r[2]) for r in sse_long)
            m = len(tps)
            print(
                f"  Streaming decode tok/s (out>=100, n={m}): "
                f"min={tps[0]:.1f} p10={tps[int(0.1*m)]:.1f} med={statistics.median(tps):.1f} "
                f"p90={tps[int(0.9*m)]:.1f} max={tps[-1]:.1f}"
            )
            slow_dec = [r for r in sse_long if (1000.0 * r[4] / (r[1] - r[2])) < 30.0]
            print(f"  Streaming reqs with decode < 30 tok/s: {len(slow_dec)}/{m}")
        non_ok = [r for r in ends if r[6] != "200" or r[7] != "complete"]
        print(f"  Non-200 or incomplete: {len(non_ok)}")

    print(f"\n=== Top 25 Worst Stalls / Slow TTFT / Incomplete (total={len(stalls)}) ===")
    for r in sorted(stalls, key=lambda x: (-x[2], -x[1]))[:25]:
        ts, el, fb, inp, out, cac, st, outc, rt, fr = r
        dec_ms = max(el - fb, 1)
        tps = 1000.0 * out / dec_ms if out > 0 and fr > 2 else 0.0
        mode = "SSE" if fr > 2 else "BUF"
        print(
            f"  {ts} {mode} st={st} {outc:10s} fb={fb:6d}ms el={el:6d}ms "
            f"inp={inp:7d} cac={cac:7d} out={out:5d} dec={tps:5.1f}t/s"
        )

    # Also show worst streaming decode speeds even when TTFT was fast!
    sse_long_all = [r for r in ends if r[9] > 2 and r[4] >= 100 and (r[1] - r[2]) > 50]
    if sse_long_all:
        print("\n=== Top 15 Slowest Mid-Stream Streaming Sessions (out>=100, sorted by tok/s) ===")
        for r in sorted(sse_long_all, key=lambda x: 1000.0 * x[4] / max(x[1] - x[2], 1))[:15]:
            ts, el, fb, inp, out, cac, st, outc, rt, fr = r
            tps = 1000.0 * out / max(el - fb, 1)
            print(
                f"  {ts} SSE st={st} {outc:10s} fb={fb:6d}ms el={el:6d}ms "
                f"inp={inp:7d} cac={cac:7d} out={out:5d} dec={tps:5.1f}t/s"
            )

    if errors:
        print(f"\n=== Recent WARN/ERROR ({len(errors)} total, last 10) ===")
        for e in errors[-10:]:
            print(" ", e)


def _discover_targets(proxy_obj: dict[str, object] | None) -> list[tuple[str, int]]:
    if isinstance(proxy_obj, dict) and isinstance(proxy_obj.get("backends"), list):
        bs = proxy_obj["backends"]
        ports: list[int] = []
        for b in bs:
            if isinstance(b, dict) and isinstance(b.get("url"), str):
                try:
                    ports.append(int(b["url"].rsplit(":", 1)[-1]))
                except Exception:
                    pass
        if len(ports) == 3:
            return [(f"GPU{i}", p) for i, p in enumerate(ports)]
        if len(ports) == 2:
            return [("TP2", ports[0]), ("TP1", ports[1])]
        if ports:
            return [(f"R{i}", p) for i, p in enumerate(ports)]
    return [("TP2", 18152), ("TP1", 18151)]


def watch(out_path: str, interval: float) -> None:
    print(f"[swarm-monitor] watching proxy(:18042) & active replicas every {interval}s -> {out_path}", flush=True)
    prev: dict[int, dict[str, float]] = {}
    prev_t = time.monotonic()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "a", buffering=1) as fp:
        while True:
            time.sleep(interval)
            now = time.monotonic()
            dt = max(now - prev_t, 0.1)
            prev_t = now
            ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            rec: dict[str, object] = {"ts": ts, "dt_s": round(dt, 2), "replicas": {}, "alerts": []}
            alerts: list[str] = []
            try:
                rec["gpus"] = _gpu_snap()
                for g in rec["gpus"]:  # type: ignore[union-attr]
                    if str(g["throttle_hex"]).endswith("20") or int(g["sm_mhz"]) < 1150:  # type: ignore[index]
                        alerts.append(f"GPU{g['gpu']}_THERMAL_{g['temp_c']}C_{g['sm_mhz']}MHz")
            except Exception as e:
                alerts.append(f"GPU_ERR:{e}")
            proxy_obj = None
            try:
                proxy_obj = json.loads(urlopen("http://127.0.0.1:18042/swarm/status", timeout=3).read().decode())
                rec["proxy"] = proxy_obj
            except Exception as e:
                alerts.append(f"PROXY_ERR:{e}")

            for name, port in _discover_targets(proxy_obj):
                try:
                    cur = _snap_vllm(port)
                    a = prev.get(port, cur)
                    prev[port] = cur
                    iters = cur.get("vllm:iteration_tokens_total_count", 0.0) - a.get("vllm:iteration_tokens_total_count", 0.0)
                    gen = cur.get("vllm:generation_tokens_total", 0.0) - a.get("vllm:generation_tokens_total", 0.0)
                    prm = cur.get("vllm:prompt_tokens_total", 0.0) - a.get("vllm:prompt_tokens_total", 0.0)
                    hits = cur.get("vllm:hisparse_cache_hits_total", 0.0) - a.get("vllm:hisparse_cache_hits_total", 0.0)
                    miss = cur.get("vllm:hisparse_cache_misses_total", 0.0) - a.get("vllm:hisparse_cache_misses_total", 0.0)
                    h2d_mbs = (cur.get("vllm:hisparse_host_to_device_bytes_total", 0.0) - a.get("vllm:hisparse_host_to_device_bytes_total", 0.0)) / (dt * 1e6)
                    pre_d = cur.get("vllm:num_preemptions_total", 0.0) - a.get("vllm:num_preemptions_total", 0.0)
                    run = int(cur.get("vllm:num_requests_running", 0.0))
                    wait = int(cur.get("vllm:num_requests_waiting", 0.0))
                    kv = round(100.0 * cur.get("vllm:kv_cache_usage_perc", 0.0), 1)
                    hkv = round(100.0 * cur.get("vllm:hisparse_host_cache_usage_perc", 0.0), 1)
                    pend = int(cur.get("vllm:hisparse_pending_page_transfers", 0.0))
                    ms_it = round(1000.0 * dt / max(iters, 1e-6), 1) if iters > 0 else 0.0
                    gen_s = round(gen / dt, 1)
                    per_req = round(gen_s / max(run, 1), 1) if run > 0 else 0.0
                    rinfo = {
                        "run": run, "wait": wait, "kv_pct": kv, "hkv_pct": hkv, "pend": pend,
                        "preempt_d": int(pre_d), "iters": int(iters), "ms_per_iter": ms_it,
                        "gen_tok_s": gen_s, "per_req_tok_s": per_req, "prm_tok_s": round(prm / dt, 1),
                        "hisparse_hit_pct": round(100.0 * hits / max(hits + miss, 1.0), 2) if (hits + miss) > 0 else 100.0,
                        "h2d_mb_s": round(h2d_mbs, 1),
                    }
                    rec["replicas"][name] = rinfo  # type: ignore[index]
                    if run > 0 and ms_it > 120.0:
                        alerts.append(f"{name}_SLOW_ITER_{ms_it}ms_run{run}_pend{pend}")
                    if run > 0 and gen_s > 0 and per_req < 20.0:
                        alerts.append(f"{name}_LOW_PER_REQ_{per_req}tok/s_run{run}")
                    if wait > 0:
                        alerts.append(f"{name}_WAITING_{wait}")
                    if kv > 82.0:
                        alerts.append(f"{name}_HIGH_KV_{kv}%")
                    if pre_d > 0:
                        alerts.append(f"{name}_PREEMPT_{int(pre_d)}")
                except Exception as e:
                    alerts.append(f"{name}_ERR:{e}")

            rec["alerts"] = alerts
            fp.write(json.dumps(rec) + "\n")
            if alerts:
                print(f"[STALL] {ts} {' | '.join(alerts)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze-recent", type=int, default=0, help="Analyze last N journal lines of agentic-api")
    ap.add_argument("--watch", action="store_true", help="Run continuous 5s stall monitor")
    ap.add_argument(
        "--out",
        default="./logs/swarm-monitor.jsonl",
    )
    ap.add_argument("--interval", type=float, default=5.0)
    args = ap.parse_args()
    if args.analyze_recent > 0:
        analyze_recent(args.analyze_recent)
    elif args.watch:
        watch(args.out, args.interval)
    else:
        analyze_recent(6000)


if __name__ == "__main__":
    main()
