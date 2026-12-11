"""Repeat the DP3 coding workload and capture per-request timing and token usage."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import time
from uuid import uuid4

from bench_myqwen4serve import BACKEND_PORTS, CODE_PROMPTS, MODEL, gpu_and_ram_snapshot, stream_chat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or len(set(BACKEND_PORTS)) != 3:
        parser.error("Require at least one repeat and three unique backend ports")

    urls = [f"http://127.0.0.1:{port}" for port in BACKEND_PORTS]
    run_id = uuid4().hex[:12]
    receipt = {
        "schema": "dp3-code-repeat-v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
        "topology": "DP3 (3x TP1), direct round-robin",
        "temperature": 0,
        "max_output_tokens": 512,
        "prompt_suite": "CODE_PROMPTS in bench_myqwen4serve.py",
        "system_before": gpu_and_ram_snapshot(),
        "waves": [],
    }
    for url in urls:
        stream_chat(url, [{"role": "user", "content": CODE_PROMPTS[0]}], 32)
    for repeat in range(args.repeats):
        for concurrency in (1, 12, 24):
            def run(index):
                replica = (index + repeat) % len(urls)
                prompt = CODE_PROMPTS[index % len(CODE_PROMPTS)]
                message = f"[Run {run_id}, wave {repeat}-{concurrency}, request {index}] {prompt}"
                result = stream_chat(urls[replica], [{"role": "user", "content": message}], 512)
                return {"replica": replica, **{k: v for k, v in result.items() if k not in {"text_head", "full_text"}}}

            started = time.perf_counter()
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                requests = list(pool.map(run, range(concurrency)))
            wall_s = time.perf_counter() - started
            if any(row["cached_tokens"] for row in requests):
                raise RuntimeError("Cold wave unexpectedly reused cached prompt tokens")
            wave = {
                "repeat": repeat + 1,
                "concurrency": concurrency,
                "wall_s": wall_s,
                "wall_output_tok_s": sum(row["completion_tokens"] for row in requests) / wall_s,
                "median_ttft_ms": statistics.median(row["ttft_ms"] for row in requests),
                "median_request_decode_tok_s": statistics.median(row["decode_tok_s"] for row in requests),
                "requests": requests,
            }
            receipt["waves"].append(wave)
            args.out.write_text(json.dumps(receipt, indent=2) + "\n")
            print(f"c={concurrency} repeat={repeat + 1}: {wave['wall_output_tok_s']:.1f} output tok/s", flush=True)
    receipt["system_after"] = gpu_and_ram_snapshot()
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
