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
_gpu_work_events = []  # (t_dispatch, scheduled_tokens) per scheduler batch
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


def note_gpu_work(t, num_tokens):
    """One scheduler batch's scheduled token count (depletion-speed feed).

    Fed from trace.py's per-step batch_dispatched hook. This is the r_g
    signal that works on prefill-only protocols: first-output events never
    fire there (max_tokens=1 requests retire before the observation loop
    sees them -- v4n_codepl_online 2026-11-25 ran its whole r_g on the
    static prior for exactly that reason). Inert unless enabled().
    """
    if not enabled():
        return
    with _lock:
        _gpu_work_events.append((t, num_tokens))
        if len(_gpu_work_events) > 4096:
            del _gpu_work_events[:2048]


_gpu_busy_events = []   # (t_dispatch, t_output, tokens) -- v7.6 busy-time form
_step_count = [0]       # v7.31 G2: step outputs so far
_steps_all = []         # v7.31 G1: (t_dispatch, t_output, tokens) of every step


def step_count():
    return _step_count[0]


def step_fit(now=None, window_s=30.0, min_pairs=8):
    """v7.31 G1: step GPU time = t0 + tokens * per_token, least squares over back-to-back steps of the last window_s seconds.
    The engine dispatches a step before the previous one returns, so a step's GPU time is the gap between consecutive
    outputs (only where the next step was dispatched before the previous output). Returns (t0, per_token, pairs) or None."""
    now = now if now is not None else _time.monotonic()
    ev = sorted((e for e in list(_steps_all) if now - e[1] <= window_s), key=lambda e: e[1])
    xs, ys = [], []
    for a, b in zip(ev, ev[1:]):
        if b[0] < a[1] and b[1] > a[1]:
            xs.append(float(b[2])); ys.append(b[1] - a[1])
    n = len(xs)
    if n < min_pairs:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return None
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    if slope <= 0:
        return None
    t0 = max(0.0, my - slope * mx)
    return t0, slope, n



def busy_enabled():
    return os.environ.get("QBENCH_DEPLETION_BUSY") == "1"


def note_gpu_batch(t_dispatch, t_output, num_tokens):
    """v7.6: one executed scheduler batch (dispatch -> output available).

    Fed from trace.py's update_from_output hook, which already pairs each
    batch's dispatch time with its output. Inert unless EMPIRICAL_LANES and
    QBENCH_DEPLETION_BUSY are both on."""
    _step_count[0] += 1                      # v7.31 G2: every step output, whatever the flags
    _steps_all.append((t_dispatch, t_output, num_tokens))   # v7.31 G1: every step, small ones too (they carry the overhead)
    if os.environ.get("QBENCH_PV_GPU_STEP") == "1":          # v7.44: PV3-G sees only the output time and the tokens of each step
        try:
            from vllm.v1.study_queue import codeplete as _cp
            _cp.pv_note_step(t_output, num_tokens)
        except Exception:  # noqa: BLE001
            pass
    if len(_steps_all) > 4096:
        del _steps_all[:2048]
    if not (enabled() and busy_enabled()) or num_tokens <= 0 or t_output <= t_dispatch:
        return
    with _lock:
        _gpu_busy_events.append((t_dispatch, t_output, num_tokens))
        if len(_gpu_busy_events) > 4096:
            del _gpu_busy_events[:2048]


def _union_length(intervals):
    total, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def gpu_busy_rate_state(now=None):
    """v7.6: prefill-queue depletion per BUSY second.

    tokens of the batches that finished in the window / length of the union
    of their [dispatch, output] intervals. Seconds with no batch in flight
    are excluded, so the rate is the GPU's drain capacity at the observed
    batch sizes, not the offered load (the v7.3 wall-clock form collapsed to
    ~500 tok/s whenever the controller fetched most requests). None while
    fewer than _MIN_SAMPLES batches are in the window (the prior applies)."""
    if not (enabled() and busy_enabled()):
        return None
    now = now if now is not None else _time.monotonic()
    with _lock:
        live = [e for e in _gpu_busy_events if now - e[1] <= _WINDOW_S]
        _gpu_busy_events[:] = live
        # v7.16 (QBENCH_RG_MIN_STEP_TOKENS): measure prefill speed on prefill-sized steps
        # only. Small steps (FETCH tails, transfers) carry per-step overhead and read as
        # 8-14k tok/s, which made DIRECT look slow whenever the mix was fetch-heavy.
        try:
            _min = int(os.environ.get("QBENCH_RG_MIN_STEP_TOKENS", "0"))
        except ValueError:
            _min = 0
        if _min > 0:
            live = [e for e in live if e[2] >= _min]
            if not live:
                return None
        if len(live) < _MIN_SAMPLES:
            return None
        busy = _union_length([(s, e) for s, e, _ in live])
        if busy < 0.05:
            return None
        return sum(e[2] for e in live) / busy, len(live)


def gpu_rate_state(now=None):
    """Windowed GPU lane throughput (tokens per wall second).

    Prefers the depletion-speed form: total tokens dispatched to the model
    per wall second over the window, measured from the scheduler's own
    per-step batch sizes (overlap-immune, per-request-lifecycle-free).
    Falls back to the legacy first-output completion form (decode-heavy
    engines where requests linger across steps). None while cold or when
    the enabled flag is off.
    """
    if not enabled():
        return None
    if busy_enabled():
        return gpu_busy_rate_state(now)
    now = now if now is not None else _time.monotonic()
    with _lock:
        live = [e for e in _gpu_work_events if now - e[0] <= _WINDOW_S]
        _gpu_work_events[:] = live
        if len(live) >= _MIN_SAMPLES:
            span = now - live[0][0]
            if span >= 0.25:
                return sum(e[1] for e in live) / span, len(live)
        ge = [e for e in _gpu_events if now - e[0] <= _WINDOW_S]
        _gpu_events[:] = ge
        if len(ge) >= _MIN_SAMPLES:
            span = now - ge[0][0]
            if span >= 0.25:
                return sum(e[1] for e in ge) / span, len(ge)
        return None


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


# --- v7.25: the engine's own prefill scheduling limits (read from the live scheduler) -------------
# The GPU-lane simulation of the "sim" rule needs the engine's token budget per step and its per-request
# prefill cap (long_prefill_token_threshold). They are engine settings, not tuning constants: trace.py's
# schedule hook copies them from the scheduler object on its first step. None until then.
_engine_limits = {}


def note_engine_limits(budget, chunk_cap, adaptive):
    if _engine_limits:
        return
    try:
        _engine_limits.update({"budget": int(budget), "chunk_cap": int(chunk_cap or 0), "adaptive": bool(adaptive)})
    except (TypeError, ValueError):
        pass


def engine_limits():
    """{"budget", "chunk_cap", "adaptive"} or {} before the first scheduler step."""
    return dict(_engine_limits)
