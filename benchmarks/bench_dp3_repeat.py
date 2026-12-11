"""Repeat the DP3 coding workload and capture per-request timing and token usage."""

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import time
from uuid import uuid4

from bench_myqwen4serve import BACKEND_PORTS, CODE_PROMPTS, MODEL, gpu_and_ram_snapshot, stream_chat


BURST_PROMPT = (
    "<|im_start|>system\nYou are an expert CUDA and systems engineer.<|im_end|>\n"
    "<|im_start|>user\nDesign an optimal disaggregated prefill-decode serving architecture for 12 concurrent "
    "1M-context agents on 3x CMP 170HX GPUs over PCIe Gen3 x16. Reason step-by-step.<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n "
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--clients", default="1,12,24")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--output-cap", type=int, default=512)
    parser.add_argument("--tree-prompt", action="store_true")
    parser.add_argument("--warm-prefix", action="store_true")
    parser.add_argument("--long-prefix", action="store_true")
    parser.add_argument("--burst-prompt", action="store_true", help="Use the archived raw systems prompt")
    args = parser.parse_args()
    clients = [int(value) for value in args.clients.split(",")]
    if args.repeats < 1 or args.output_cap < 1 or len(set(BACKEND_PORTS)) != 3 or not all(1 <= c <= 24 for c in clients):
        parser.error("Require positive repeats and output cap, three backend ports, and 1–24 clients")
    if args.burst_prompt and (args.tree_prompt or args.long_prefix or args.warm_prefix):
        parser.error("--burst-prompt is a standalone cold workload")
    prompts = CODE_PROMPTS
    if args.tree_prompt:
        source = Path(__file__).with_name("bench_tree_ab.py").read_text()
        prompts = next(
            ast.literal_eval(node.value)
            for node in ast.parse(source).body
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "PROMPTS" for target in node.targets
            )
        )[:1]

    urls = [f"http://127.0.0.1:{port}" for port in BACKEND_PORTS]
    run_id = uuid4().hex[:12]
    receipt = {
        "schema": "dp3-code-repeat-v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
        "topology": "DP3 (3x TP1), direct round-robin",
        "temperature": args.temperature,
        "max_output_tokens": args.output_cap,
        "prompt_suite": "First PROMPTS entry in bench_tree_ab.py" if args.tree_prompt else "CODE_PROMPTS in bench_myqwen4serve.py",
        "prefix_mode": "warm" if args.warm_prefix else "cold",
        "long_prefix": args.long_prefix or args.warm_prefix,
        "thinking": True,
        "system_before": gpu_and_ram_snapshot(),
        "waves": [],
    }
    if args.burst_prompt:
        receipt["prompt_suite"] = "BURST_PROMPT in bench_dp3_repeat.py"
        receipt["endpoint"] = "/v1/completions"
        receipt["ignore_eos"] = True

    def burst_request(replica, seed, cap):
        return stream_chat(
            urls[replica], [], cap, args.temperature,
            raw_prompt=BURST_PROMPT, cache_salt=uuid4().hex, seed=seed,
        )

    for replica, url in enumerate(urls):
        if args.burst_prompt:
            burst_request(replica, replica, 64)
        else:
            stream_chat(url, [{"role": "user", "content": CODE_PROMPTS[0]}], 32)
    for repeat in range(args.repeats):
        for concurrency in clients:
            def messages(index):
                prompt = prompts[index % len(prompts)]
                prefix = f"[Run {run_id}, wave {repeat}-{concurrency}, request {index}]"
                if args.long_prefix or args.warm_prefix:
                    prefix += " " + ("Consider queue design, allocation lifetime and performance tradeoffs. " * 1250)
                return [{"role": "user", "content": f"{prefix} {prompt}"}]

            def run(index):
                replica = (index + repeat) % len(urls)
                if args.burst_prompt:
                    result = burst_request(replica, index, args.output_cap)
                else:
                    result = stream_chat(urls[replica], messages(index), args.output_cap, args.temperature, thinking=True)
                return {"replica": replica, **{k: v for k, v in result.items() if k not in {"text_head", "full_text"}}}

            if args.warm_prefix:
                def prime(index):
                    replica = (index + repeat) % len(urls)
                    stream_chat(urls[replica], messages(index), 1, thinking=True)

                with ThreadPoolExecutor(max_workers=3) as pool:
                    list(pool.map(prime, range(concurrency)))
            started = time.perf_counter()
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                requests = list(pool.map(run, range(concurrency)))
            wall_s = time.perf_counter() - started
            wave = {
                "repeat": repeat + 1,
                "concurrency": concurrency,
                "wall_s": wall_s,
                "wall_output_tok_s": sum(row["completion_tokens"] for row in requests) / wall_s,
                "median_ttft_ms": statistics.median(row["ttft_ms"] for row in requests),
                "median_request_decode_tok_s": statistics.median(row["decode_tok_s"] for row in requests),
                "requests": requests,
                "expected_prefix_hits": all(bool(row["cached_tokens"]) == args.warm_prefix for row in requests),
            }
            receipt["waves"].append(wave)
            args.out.write_text(json.dumps(receipt, indent=2) + "\n")
            print(f"c={concurrency} repeat={repeat + 1}: {wave['wall_output_tok_s']:.1f} output tok/s", flush=True)
    receipt["system_after"] = gpu_and_ram_snapshot()
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
