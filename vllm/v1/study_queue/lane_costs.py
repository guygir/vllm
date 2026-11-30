"""Empirical lane-cost tracker (inert unless QBENCH_EMPIRICAL_LANES=1).

Trailing-window lane coefficients measured in-process on the P engine:
  fetch path:   seconds-per-byte  over completed storage loads (decision->read_end)
  prefill path: seconds-per-token over first outputs (work_start->first output)
Both lanes are observed from ALL completions regardless of route, so no forced
exploration is required. Analytic estimates remain the fallback while a lane
is cold. Clock: time.monotonic() everywhere (single process on the P engine).
"""
import os
import threading
import time as _time

_lock = threading.Lock()
_enabled = None
_WINDOW_S = 30.0
_MIN_SAMPLES = 8
_MAX_TRACK = 20000

_reqs = {}            # rid -> {t_decide,n,u,k,fetch,read_end,read_bytes,noted}
_fetch_samples = []   # (t_sample, elapsed_s, bytes)
_prefill_samples = [] # (t_sample, elapsed_s, p_tokens)
_gpu_events = []     # (t_complete, p_tokens) ALL prefill completions
_arrivals = []       # [t_decide, gpu_tokens, fetch_bytes, rid]


def enabled():
    global _enabled
    if _enabled is None:
        _enabled = os.environ.get("QBENCH_EMPIRICAL_LANES") == "1"
    return _enabled


def note_decision(rid, t, n, u, k, effective_fetch):
    if not enabled():
        return
    with _lock:
        if len(_reqs) > _MAX_TRACK:
            for old in [r for r, v in _reqs.items() if t - v.get("t_decide", t) > 600.0]:
                del _reqs[old]
        _reqs[rid] = {"t_decide": t, "n": n, "u": u, "k": k,
                      "fetch": bool(effective_fetch),
                      "read_end": None, "read_bytes": 0, "noted": False}
        _arrivals.append([t, n - (k if effective_fetch else u), 0, rid])


def note_read_end(rid, t, num_bytes):
    if not enabled():
        return
    with _lock:
        v = _reqs.get(rid)
        if v is None or v["noted"] or v["read_end"] is not None:
            return
        v["read_end"] = t
        v["read_bytes"] = num_bytes
        for _a in reversed(_arrivals):
            if _a[3] == rid:
                _a[2] = num_bytes
                break
        if v["fetch"] and t > v["t_decide"] and num_bytes > 0:
            _fetch_samples.append((t, t - v["t_decide"], num_bytes))


def note_first_output(rid, t, computed_tokens):
    if not enabled():
        return
    with _lock:
        v = _reqs.pop(rid, None)
        if v is None or v["noted"]:
            return
        v["noted"] = True
        if v["fetch"] and v["read_end"] is not None and v["read_end"] > v["t_decide"]:
            start = v["read_end"]
            p_tokens = v["n"] - v["k"]
        else:
            start = v["t_decide"]
            p_tokens = v["n"] - v["u"]
        if p_tokens < 1 or t <= start:
            return
        _prefill_samples.append((t, t - start, p_tokens))
        _gpu_events.append((t, p_tokens))


def _window_ratio(samples, now):
    live = [s for s in samples if now - s[0] <= _WINDOW_S]
    samples[:] = live
    work = sum(s[2] for s in live)
    if len(live) < _MIN_SAMPLES or work <= 0:
        return None, len(live)
    return sum(s[1] for s in live) / work, len(live)


def lane_state(now=None):
    """Dict with fetch_s_per_byte / prefill_s_per_token (None while cold)."""
    if not enabled():
        return None
    now = now if now is not None else _time.monotonic()
    with _lock:
        f, fn = _window_ratio(_fetch_samples, now)
        p, pn = _window_ratio(_prefill_samples, now)
    return {"fetch_s_per_byte": f, "prefill_s_per_token": p,
            "fetch_samples": fn, "prefill_samples": pn,
            "window_s": _WINDOW_S, "min_samples": _MIN_SAMPLES}


def gpu_rate_state(now=None):
    """Windowed prefill-token completion throughput (tokens per wall second).

    Throughput form (work completed per wall second) is overlap-immune
    on a batched GPU, unlike per-request duration ratios which
    overstate seconds-per-token by average concurrency. None while
    cold or when the enabled flag is off.
    """
    if not enabled():
        return None
    now = now if now is not None else _time.monotonic()
    with _lock:
        live = [e for e in _gpu_events if now - e[0] <= _WINDOW_S]
        _gpu_events[:] = live
        if len(live) < _MIN_SAMPLES:
            return None
        span = now - live[0][0]
        if span < 0.25:
            return None
        return sum(e[1] for e in live) / span, len(live)


def arrival_state(now=None, window_s=None):
    """Windowed offered-load rates from past routing decisions.

    Returns (gpu_tokens_per_s, fetch_bytes_per_s, arrivals_per_s, n)
    or None while cold. Fetch bytes are joined from observed read
    completions, so in-flight reads count once they finish.
    """
    if not enabled():
        return None
    now = now if now is not None else _time.monotonic()
    window = window_s if window_s is not None else float(
        os.environ.get("QBENCH_ARRIVAL_WINDOW_S", "120"))
    with _lock:
        live = [a for a in _arrivals if now - a[0] <= window]
        _arrivals[:] = live
        if len(live) < _MIN_SAMPLES:
            return None
        span = now - live[0][0]
        if span < 0.25:
            return None
        return (sum(a[1] for a in live) / span,
                sum(a[2] for a in live) / span,
                len(live) / span, len(live))
