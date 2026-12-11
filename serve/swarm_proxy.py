#!/usr/bin/env python3
"""Workload- & Prefix-Affinity-Aware HTTP/SSE Router for the 3-GPU Qwen4 Seal2 Swarm.

Exposes a single OpenAI/Anthropic-compatible upstream endpoint (default 127.0.0.1:18042)
compatible with `qwen-profile` (`experiment` profile) and `agentic-api.service`:
  - GET /health        -> 200 iff all backends are healthy
  - GET /metrics       -> aggregated Prometheus metrics (num_requests_running/waiting, spec decode)
  - GET /swarm/status  -> live JSON routing/KV telemetry per backend
  - GET /v1/models     -> proxied to primary backend
  - POST /v1/*         ->
      1. Sticky 1M prefix-hash affinity (system + first user msg / session_id / cache_salt)
      2. Large cold prefill / compaction isolation (body >= LARGE_COLD_BYTES routes to TP2,
         protecting TP1's active decoding agents from 90s chunked-prefill stalls!)
      3. Live KV-pressure guard (steers new sessions away from replicas with kv_usage >= 82%)
      4. Recent-session-aware staggered balancing (only forces solo TP2 when truly idle with
         0 recently active sessions; staggered agents launching between tool calls spread
         cleanly across TP2 and TP1 at their configured weight ratio!).
"""

from __future__ import annotations

from collections import OrderedDict
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
import hashlib
import json
import os
import re
import threading
import time
from typing import Any


LISTEN_HOST = os.environ.get("SWARM_PROXY_HOST", "127.0.0.1")
LISTEN_PORT = int(os.environ.get("SWARM_PROXY_PORT", "18042"))
# Format: "http://127.0.0.1:18152@6,http://127.0.0.1:18151@4" (url@weight)
RAW_BACKENDS = os.environ.get(
    "SWARM_BACKENDS",
    "http://127.0.0.1:18152@6,http://127.0.0.1:18151@4",
)
SESSION_TTL_S = float(os.environ.get("SWARM_SESSION_TTL_S", "86400"))
RECENT_ACTIVE_WINDOW_S = float(os.environ.get("SWARM_RECENT_WINDOW_S", "300"))
MAX_SESSIONS = int(os.environ.get("SWARM_MAX_SESSIONS", "4096"))
BACKEND_TIMEOUT_S = float(os.environ.get("SWARM_BACKEND_TIMEOUT_S", "1800"))
# Uncached requests larger than this (~25K+ tokens) route to the fastest/highest-weight replica (TP2)
# so cold compactions never stall active decode agents on TP1.
LARGE_COLD_BODY_BYTES = int(os.environ.get("SWARM_LARGE_COLD_BYTES", "98304"))
KV_HIGH_WATERMARK = float(os.environ.get("SWARM_KV_HIGH_WATERMARK", "0.82"))
POLL_INTERVAL_S = float(os.environ.get("SWARM_POLL_INTERVAL_S", "3.0"))
EVENT_LOG_PATH = os.environ.get(
    "SWARM_PROXY_LOG",
    "",
)
STALL_WARN_TTFB_MS = float(os.environ.get("SWARM_STALL_TTFB_MS", "5000"))
STALL_WARN_GAP_MS = float(os.environ.get("SWARM_STALL_GAP_MS", "3000"))
_LOG_LOCK = threading.Lock()


def _log_event(ev: dict[str, Any]) -> None:
    if not EVENT_LOG_PATH:
        return
    try:
        line = json.dumps(ev, separators=(",", ":")) + "\n"
        with _LOG_LOCK:
            with open(EVENT_LOG_PATH, "a") as fp:
                fp.write(line)
        if ev.get("ttfb_ms", 0) >= STALL_WARN_TTFB_MS or ev.get("max_gap_ms", 0) >= STALL_WARN_GAP_MS:
            print(
                f"[PROXY_STALL] {ev['ts']} {ev['backend']} reason={ev['reason']} "
                f"st={ev['status']} stream={ev['stream']} body={ev['body_bytes']}B "
                f"ttfb={ev['ttfb_ms']}ms max_gap={ev['max_gap_ms']}ms tot={ev['total_ms']}ms",
                flush=True,
            )
    except Exception:
        pass


class Backend:
    def __init__(self, url: str, weight: int) -> None:
        parsed = urlsplit(url.strip())
        self.url = url.strip().rstrip("/")
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or 80
        self.weight = max(1, int(weight))
        self.inflight = 0
        self.assigned_sessions = 0
        self.healthy = True
        self.kv_usage = 0.0
        self.running_reqs = 0
        self.waiting_reqs = 0
        self.compactions_routed = 0


def _parse_backends(spec: str) -> list[Backend]:
    out: list[Backend] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "@" in item:
            url, w = item.rsplit("@", 1)
            out.append(Backend(url, int(w)))
        else:
            out.append(Backend(item, 4))
    if not out:
        raise ValueError("SWARM_BACKENDS must specify at least one backend")
    return out


BACKENDS = _parse_backends(RAW_BACKENDS)
_LOCK = threading.Lock()
# prefix_hash -> (backend_idx, last_used_monotonic)
_SESSIONS: OrderedDict[str, tuple[int, float]] = OrderedDict()

_SUM_METRICS = (
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:spec_decode_num_drafts_total",
    "vllm:spec_decode_num_draft_tokens_total",
    "vllm:spec_decode_num_accepted_tokens_total",
)
_METRIC_LINE_RE = re.compile(r"^([a-zA-Z0-9_:]+)(?:\{[^}]*\})?\s+([0-9eE.+\-]+)\s*$")


def _inspect_body(body: bytes, headers: Any) -> tuple[str | None, bool]:
    """Return (stable prefix key, is_streaming) for sticky routing and workload awareness."""
    is_stream = False
    pkey: str | None = None
    for hname in ("x-session-id", "x-conversation-id", "x-agent-id"):
        hv = headers.get(hname)
        if hv:
            pkey = hashlib.sha256(f"hdr:{hname}:{hv}".encode()).hexdigest()
            break
    if not body:
        return pkey, False
    try:
        obj = json.loads(body)
    except Exception:
        return pkey, False
    if not isinstance(obj, dict):
        return pkey, False
    is_stream = bool(obj.get("stream", False))
    if pkey is not None:
        return pkey, is_stream

    for k in ("cache_salt", "session_id", "conversation_id"):
        v = obj.get(k)
        if isinstance(v, str) and v:
            return hashlib.sha256(f"field:{k}:{v}".encode()).hexdigest(), is_stream

    # OpenAI / Anthropic chat messages: hash system + first user message (up to 4KB)
    msgs = obj.get("messages")
    if isinstance(msgs, list) and msgs:
        parts: list[str] = []
        sys_top = obj.get("system")
        if sys_top:
            parts.append(json.dumps(sys_top, sort_keys=True)[:2048])
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", ""))
            content = m.get("content", "")
            c_str = content if isinstance(content, str) else json.dumps(content, sort_keys=True)
            parts.append(f"{role}:{c_str[:4096]}")
            if role == "user":
                break
        if parts:
            return hashlib.sha256("|".join(parts).encode()).hexdigest(), is_stream

    # Responses API `input`
    inp = obj.get("input")
    if inp is not None:
        s = inp if isinstance(inp, str) else json.dumps(inp, sort_keys=True)
        return hashlib.sha256(s[:4096].encode()).hexdigest(), is_stream

    # Raw completions `prompt` (string or token-ID list)
    prompt = obj.get("prompt")
    if isinstance(prompt, str) and prompt:
        return hashlib.sha256(prompt[:4096].encode()).hexdigest(), is_stream
    if isinstance(prompt, list) and prompt:
        head = prompt[:512]
        return hashlib.sha256(json.dumps(head).encode()).hexdigest(), is_stream
    return None, is_stream


def _extract_prefix_key(body: bytes, headers: Any) -> str | None:
    return _inspect_body(body, headers)[0]


def _select_backend(
    prefix_key: str | None, body_len: int = 0, is_stream: bool = True
) -> tuple[int, str]:
    now = time.monotonic()
    with _LOCK:
        # Evict expired sessions
        expired = [k for k, (_, ts) in _SESSIONS.items() if now - ts > SESSION_TTL_S]
        for k in expired:
            idx, _ = _SESSIONS.pop(k)
            BACKENDS[idx].assigned_sessions = max(0, BACKENDS[idx].assigned_sessions - 1)

        # 1. Sticky hit for an existing multi-turn conversation (preserves 1M Seal2 prefix cache)
        if prefix_key and prefix_key in _SESSIONS:
            idx, _ = _SESSIONS[prefix_key]
            if BACKENDS[idx].healthy:
                _SESSIONS[prefix_key] = (idx, now)
                _SESSIONS.move_to_end(prefix_key)
                BACKENDS[idx].inflight += 1
                return idx, "sticky"

        healthy_indices = [i for i, b in enumerate(BACKENDS) if b.healthy]
        if not healthy_indices:
            healthy_indices = list(range(len(BACKENDS)))

        # Filter out KV-saturated backends when a cooler healthy backend exists
        cool_indices = [i for i in healthy_indices if BACKENDS[i].kv_usage < KV_HIGH_WATERMARK]
        candidates = cool_indices if cool_indices else healthy_indices
        kv_guarded = len(cool_indices) < len(healthy_indices) and bool(cool_indices)

        # Prefer backends with zero waiting queue if any exist (prevents HOL piling behind 500K prefill!)
        no_wait = [i for i in candidates if BACKENDS[i].waiting_reqs == 0]
        if no_wait:
            candidates = no_wait

        reason = "kv_guard" if kv_guarded else "balanced"

        # 2. Large uncached cold prefill / compaction isolation -> highest-weight replica (TP2 or primary DP3 GPUs)
        if body_len >= LARGE_COLD_BODY_BYTES and len(candidates) > 1:
            tp2_best = max(
                candidates,
                key=lambda i: (BACKENDS[i].weight, -BACKENDS[i].inflight, -BACKENDS[i].kv_usage, -i),
            )
            if BACKENDS[tp2_best].weight > min(BACKENDS[i].weight for i in candidates):
                BACKENDS[tp2_best].compactions_routed += 1
                best = tp2_best
                reason = "compaction_tp2"
            else:
                best = min(
                    candidates,
                    key=lambda i: (BACKENDS[i].kv_usage, BACKENDS[i].inflight / BACKENDS[i].weight, -i),
                )
        elif (
            not is_stream
            and body_len < 32768
            and len(candidates) > 1
            and any(BACKENDS[i].kv_usage < 0.80 for i in candidates)
        ):
            # 3. Short ephemeral non-streaming (BUF) requests: isolate onto lower-weight
            #    replica(s) (TP1 / DP3 GPU2) whenever cool & not congested (< 6 inflight, 0 waiting),
            #    keeping primary GPU(s) in pure FULL-CUDA-graph tree decode for interactive streaming agents!
            min_w = min(BACKENDS[i].weight for i in candidates)
            max_w = max(BACKENDS[i].weight for i in candidates)
            tp1_cool = [
                i
                for i in candidates
                if BACKENDS[i].weight == min_w
                and min_w < max_w
                and BACKENDS[i].waiting_reqs == 0
                and BACKENDS[i].inflight < 6
                and BACKENDS[i].kv_usage < 0.80
            ]
            pool = tp1_cool if tp1_cool else candidates
            best = min(
                pool,
                key=lambda i: (
                    BACKENDS[i].waiting_reqs,
                    BACKENDS[i].inflight / BACKENDS[i].weight,
                    BACKENDS[i].kv_usage,
                    i == 0,
                ),
            )
            reason = "ephemeral_buf_tp1" if tp1_cool else "ephemeral_buf"
        else:
            # 4. Recent-session-aware staggered balancing
            recent_counts = [0] * len(BACKENDS)
            for _, (b_idx, ts) in _SESSIONS.items():
                if now - ts <= RECENT_ACTIVE_WINDOW_S:
                    recent_counts[b_idx] += 1

            total_inflight = sum(BACKENDS[i].inflight for i in candidates)
            total_recent = sum(recent_counts[i] for i in candidates)
            if total_inflight == 0 and total_recent == 0:
                best = max(candidates, key=lambda i: (BACKENDS[i].weight, -i))
                reason = "solo_tp2"
            else:
                best = min(
                    candidates,
                    key=lambda i: (
                        BACKENDS[i].waiting_reqs,
                        BACKENDS[i].inflight / BACKENDS[i].weight,
                        recent_counts[i] / BACKENDS[i].weight,
                        BACKENDS[i].kv_usage,
                        BACKENDS[i].assigned_sessions / BACKENDS[i].weight,
                        -BACKENDS[i].weight,
                    ),
                )

        if prefix_key and (is_stream or body_len >= 32768):
            # Only track long-lived / streaming sessions in the sticky table so ephemeral BUF
            # requests don't churn the sticky session table!
            if prefix_key in _SESSIONS:
                old_idx, _ = _SESSIONS.pop(prefix_key)
                BACKENDS[old_idx].assigned_sessions = max(0, BACKENDS[old_idx].assigned_sessions - 1)
            _SESSIONS[prefix_key] = (best, now)
            BACKENDS[best].assigned_sessions += 1
            while len(_SESSIONS) > MAX_SESSIONS:
                _, (ev_idx, _) = _SESSIONS.popitem(last=False)
                BACKENDS[ev_idx].assigned_sessions = max(0, BACKENDS[ev_idx].assigned_sessions - 1)

        BACKENDS[best].inflight += 1
        return best, reason


def _release_backend(idx: int) -> None:
    with _LOCK:
        BACKENDS[idx].inflight = max(0, BACKENDS[idx].inflight - 1)


def _check_backend_health(b: Backend, timeout: float = 2.0) -> bool:
    conn = None
    try:
        conn = HTTPConnection(b.host, b.port, timeout=timeout)
        conn.request("GET", "/health")
        resp = conn.getresponse()
        resp.read()
        ok = resp.status == 200
        b.healthy = ok
        return ok
    except Exception:
        b.healthy = False
        return False
    finally:
        if conn is not None:
            conn.close()


def _poll_backend_metrics_loop() -> None:
    """Background poller updating live kv_usage & running_reqs for KV-pressure guard."""
    while True:
        for b in BACKENDS:
            conn = None
            try:
                conn = HTTPConnection(b.host, b.port, timeout=2.0)
                conn.request("GET", "/metrics")
                resp = conn.getresponse()
                body = resp.read().decode("utf-8", errors="replace")
                if resp.status == 200:
                    b.healthy = True
                    kv = b.kv_usage
                    run = b.running_reqs
                    wait = b.waiting_reqs
                    for line in body.splitlines():
                        if line.startswith("vllm:kv_cache_usage_perc"):
                            kv = float(line.split()[-1])
                        elif line.startswith("vllm:num_requests_running"):
                            run = int(float(line.split()[-1]))
                        elif line.startswith("vllm:num_requests_waiting{") or line.startswith("vllm:num_requests_waiting "):
                            wait = int(float(line.split()[-1]))
                    b.kv_usage = kv
                    b.running_reqs = run
                    b.waiting_reqs = wait
            except Exception:
                pass
            finally:
                if conn is not None:
                    conn.close()
        time.sleep(POLL_INTERVAL_S)


def _aggregate_metrics() -> bytes:
    sums = {m: 0.0 for m in _SUM_METRICS}
    for b in BACKENDS:
        conn = None
        try:
            conn = HTTPConnection(b.host, b.port, timeout=3.0)
            conn.request("GET", "/metrics")
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            if resp.status != 200:
                continue
            for line in body.splitlines():
                if not line or line.startswith("#"):
                    continue
                m = _METRIC_LINE_RE.match(line)
                if m and m.group(1) in sums:
                    sums[m.group(1)] += float(m.group(2))
        except Exception:
            continue
        finally:
            if conn is not None:
                conn.close()
    lines = []
    for k, v in sums.items():
        lines.append(f"{k} {v:g}")
    with _LOCK:
        lines.append(f"qwen4_swarm_backends_total {len(BACKENDS)}")
        lines.append(f"qwen4_swarm_sessions_tracked {len(_SESSIONS)}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _status_json() -> bytes:
    now = time.monotonic()
    with _LOCK:
        recent = [0] * len(BACKENDS)
        for _, (b_idx, ts) in _SESSIONS.items():
            if now - ts <= RECENT_ACTIVE_WINDOW_S:
                recent[b_idx] += 1
        payload = {
            "sessions_tracked": len(_SESSIONS),
            "recent_window_s": RECENT_ACTIVE_WINDOW_S,
            "large_cold_bytes": LARGE_COLD_BODY_BYTES,
            "kv_high_watermark": KV_HIGH_WATERMARK,
            "backends": [
                {
                    "url": b.url,
                    "weight": b.weight,
                    "healthy": b.healthy,
                    "inflight": b.inflight,
                    "running_reqs": b.running_reqs,
                    "waiting_reqs": b.waiting_reqs,
                    "recent_sessions": recent[i],
                    "assigned_sessions": b.assigned_sessions,
                    "kv_usage_pct": round(100.0 * b.kv_usage, 1),
                    "compactions_routed": b.compactions_routed,
                }
                for i, b in enumerate(BACKENDS)
            ],
        }
    return (json.dumps(payload, indent=2) + "\n").encode("utf-8")


class SwarmProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send_bytes(self, status: int, body: bytes, ctype: str = "text/plain; charset=utf-8") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _proxy(self, method: str) -> None:
        path = self.path
        if method == "GET" and path == "/health":
            ok = all(_check_backend_health(b) for b in BACKENDS)
            self._send_bytes(200 if ok else 503, b"ok\n" if ok else b"unhealthy\n")
            return
        if method == "GET" and path == "/metrics":
            self._send_bytes(200, _aggregate_metrics(), "text/plain; version=0.0.4; charset=utf-8")
            return
        if method == "GET" and path == "/swarm/status":
            self._send_bytes(200, _status_json(), "application/json")
            return

        clen = int(self.headers.get("Content-Length") or "0")
        body = self.rfile.read(clen) if clen > 0 else b""

        t_start = time.monotonic()
        is_stream = False
        reason = "models"
        if method == "GET" and path.startswith("/v1/models"):
            idx = 0
            with _LOCK:
                BACKENDS[idx].inflight += 1
        else:
            pkey, is_stream = _inspect_body(body, self.headers)
            idx, reason = _select_backend(pkey, body_len=len(body), is_stream=is_stream)

        backend = BACKENDS[idx]
        conn = None
        status_code = 502
        ttfb_ms = 0
        max_gap_ms = 0
        bytes_out = 0
        try:
            conn = HTTPConnection(backend.host, backend.port, timeout=BACKEND_TIMEOUT_S)
            fwd_headers = {}
            for k, v in self.headers.items():
                kl = k.lower()
                if kl in ("host", "connection", "transfer-encoding", "keep-alive"):
                    continue
                fwd_headers[k] = v
            fwd_headers["Host"] = f"{backend.host}:{backend.port}"
            fwd_headers["Connection"] = "close"
            conn.request(method, path, body=body if body else None, headers=fwd_headers)
            resp = conn.getresponse()
            status_code = resp.status

            self.send_response(resp.status, resp.reason)
            is_chunked = False
            has_clen = False
            for k, v in resp.getheaders():
                kl = k.lower()
                if kl in ("connection", "keep-alive"):
                    continue
                if kl == "transfer-encoding" and "chunked" in v.lower():
                    is_chunked = True
                    continue
                if kl == "content-length":
                    has_clen = True
                self.send_header(k, v)
            if not has_clen:
                is_chunked = True
                self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()

            last_chunk_t: float | None = None
            while True:
                chunk = resp.read1(16384) if hasattr(resp, "read1") else resp.read(16384)
                if not chunk:
                    break
                now_t = time.monotonic()
                if last_chunk_t is None:
                    ttfb_ms = int((now_t - t_start) * 1000.0)
                else:
                    gap_ms = int((now_t - last_chunk_t) * 1000.0)
                    if gap_ms > max_gap_ms:
                        max_gap_ms = gap_ms
                last_chunk_t = now_t
                bytes_out += len(chunk)
                if is_chunked:
                    self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                    self.wfile.write(chunk)
                    self.wfile.write(b"\r\n")
                else:
                    self.wfile.write(chunk)
                self.wfile.flush()
            if is_chunked:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            self.close_connection = True
        except Exception as exc:
            try:
                msg = json.dumps({"error": f"swarm proxy upstream error ({backend.url}): {exc}"}).encode()
                self._send_bytes(502, msg, "application/json")
            except Exception:
                pass
            self.close_connection = True
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            _release_backend(idx)
            if method == "POST":
                tot_ms = int((time.monotonic() - t_start) * 1000.0)
                _log_event(
                    {
                        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "backend": f":{backend.port}",
                        "reason": reason,
                        "path": path.split("?")[0],
                        "stream": is_stream,
                        "body_bytes": len(body),
                        "status": status_code,
                        "ttfb_ms": ttfb_ms or tot_ms,
                        "max_gap_ms": max_gap_ms,
                        "total_ms": tot_ms,
                        "bytes_out": bytes_out,
                    }
                )

    def do_GET(self) -> None:
        self._proxy("GET")

    def do_POST(self) -> None:
        self._proxy("POST")

    def do_DELETE(self) -> None:
        self._proxy("DELETE")


class SwarmHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128


def main() -> None:
    poller = threading.Thread(target=_poll_backend_metrics_loop, daemon=True)
    poller.start()
    srv = SwarmHTTPServer((LISTEN_HOST, LISTEN_PORT), SwarmProxyHandler)
    print(
        f"[qwen4-swarm-proxy] listening on http://{LISTEN_HOST}:{LISTEN_PORT} "
        f"-> backends={[(b.url, b.weight) for b in BACKENDS]} "
        f"(recent_win={RECENT_ACTIVE_WINDOW_S}s, large_cold={LARGE_COLD_BODY_BYTES}B, kv_hi={KV_HIGH_WATERMARK})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
