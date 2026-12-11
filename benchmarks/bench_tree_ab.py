#!/usr/bin/env python3
"""End-to-end vLLM A/B parity & throughput benchmark for Optimal N-Node Tree Verification."""

import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PORT = int(sys.argv[1])
LABEL = sys.argv[2]
OUT_JSON = sys.argv[3]
URL = f"http://127.0.0.1:{PORT}"

PROMPTS = [
    "Write a clean Python implementation of a lock-free ring buffer and a red-black tree with delete, then explain time complexity step by step.",
    "Explain the mathematical derivation of FlashAttention-2 online softmax tiling and write a Triton kernel skeleton with comments.",
    "Debug a subtle CUDA race condition in a warp-level reduction kernel when blockDim.x is not a power of two, and show the fixed version.",
]


def scrape_spec():
    txt = urllib.request.urlopen(f"{URL}/metrics", timeout=5).read().decode()
    out = {}
    for m in re.finditer(
        r'vllm:(spec_decode_num_drafts_total|spec_decode_num_draft_tokens_total|spec_decode_num_accepted_tokens_total|generation_tokens_total)\{[^}]*\}\s+([0-9.eE+-]+)',
        txt,
    ):
        out[m.group(1)] = float(m.group(2))
    for m in re.finditer(
        r'vllm:spec_decode_num_accepted_tokens_per_pos_total\{[^}]*position="(\d+)"[^}]*\}\s+([0-9.eE+-]+)',
        txt,
    ):
        out[f"pos{m.group(1)}"] = float(m.group(2))
    return out


def one_req(prompt, temp, max_tok=256, sid=0):
    body = json.dumps(
        {
            "model": "qwen4-35b-a3b",
            "messages": [
                {"role": "system", "content": f"You are a concise expert systems engineer. Session {sid}."},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tok,
            "temperature": temp,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": True},
        }
    ).encode()
    req = urllib.request.Request(
        f"{URL}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    first_t = None
    toks = 0
    chunks = []
    with urllib.request.urlopen(req, timeout=180) as r:
        for line in r:
            if not line.startswith(b"data: "):
                continue
            p = line[6:].strip()
            if p == b"[DONE]":
                break
            obj = json.loads(p)
            ch = obj.get("choices") or []
            if ch:
                delta = ch[0].get("delta") or {}
                txt = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                if txt:
                    if first_t is None:
                        first_t = time.perf_counter() - t0
                    chunks.append(txt)
            if obj.get("usage"):
                toks = obj["usage"].get("completion_tokens", toks)
    dt = time.perf_counter() - t0
    return toks, dt, first_t or 0.0, "".join(chunks)


def run_case(name, conc, temp, max_tok=256):
    s0 = scrape_spec()
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=conc) as ex:
        futs = [
            ex.submit(one_req, PROMPTS[i % len(PROMPTS)], temp, max_tok, i)
            for i in range(conc)
        ]
        res = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    s1 = scrape_spec()

    d_drafts = max(s1.get("spec_decode_num_drafts_total", 0) - s0.get("spec_decode_num_drafts_total", 0), 1.0)
    d_acc = s1.get("spec_decode_num_accepted_tokens_total", 0) - s0.get("spec_decode_num_accepted_tokens_total", 0)
    d_dtok = max(s1.get("spec_decode_num_draft_tokens_total", 0) - s0.get("spec_decode_num_draft_tokens_total", 0), 1.0)
    tok_per_round = 1.0 + d_acc / d_drafts
    pos0 = (s1.get("pos0", 0) - s0.get("pos0", 0)) / d_drafts
    pos1 = (s1.get("pos1", 0) - s0.get("pos1", 0)) / d_drafts
    pos2 = (s1.get("pos2", 0) - s0.get("pos2", 0)) / d_drafts

    toks = sum(r[0] for r in res)
    dec_times = [max(r[1] - r[2], 1e-6) for r in res]
    per_req_dec = sorted(r[0] / dt for r, dt in zip(res, dec_times))
    dec_wall = max(wall - min(r[2] for r in res), 1e-6)
    agg_e2e = toks / wall
    agg_dec = toks / dec_wall
    med_dec = per_req_dec[len(per_req_dec) // 2]
    row = {
        "name": name,
        "c": conc,
        "temp": temp,
        "toks": toks,
        "wall_s": round(wall, 3),
        "agg_e2e_tok_s": round(agg_e2e, 1),
        "agg_dec_tok_s": round(agg_dec, 1),
        "med_req_dec_tok_s": round(med_dec, 1),
        "tok_per_round": round(tok_per_round, 3),
        "acc_pct": round(100.0 * d_acc / d_dtok, 1),
        "pos0": round(pos0, 3),
        "pos1": round(pos1, 3),
        "pos2": round(pos2, 3),
    }
    print(
        f"[{LABEL}] {name:16s} c={conc:2d} t={temp}: dec={agg_dec:7.1f} tok/s (med/req={med_dec:5.1f}) "
        f"| tok/rnd={tok_per_round:.3f} (p0={pos0:.3f} p1={pos1:.3f} p2={pos2:.3f})",
        flush=True,
    )
    return row, [r[3] for r in res]


# Warmup
one_req(PROMPTS[0], 0.0, 64, 999)

# Parity texts (deterministic temp=0 across all 3 prompts)
parity_texts = []
for idx, p in enumerate(PROMPTS):
    toks, dt, ft, txt = one_req(p, 0.0, 256, 100 + idx)
    parity_texts.append(txt)

results = []
for name, conc, temp, mt in [
    ("c1_t0", 1, 0.0, 384),
    ("c1_t06", 1, 0.6, 384),
    ("c4_t0", 4, 0.0, 256),
    ("c4_t06", 4, 0.6, 256),
    ("c8_t0", 8, 0.0, 256),
    ("c8_t06", 8, 0.6, 256),
]:
    row, _ = run_case(name, conc, temp, mt)
    results.append(row)

with open(OUT_JSON, "w") as f:
    json.dump({"label": LABEL, "results": results, "parity_texts": parity_texts}, f, indent=2)
print(f"Saved {OUT_JSON}", flush=True)
