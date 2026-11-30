"""Co-depletion routing controller (study step 6). Opt-in, inert by default.

Per P request, decide whether the prefill engine loads the prompt prefix from
the shared storage tier (FETCH) or computes it locally (DIRECT) so that the
prefill's private compute queue and the shared storage read queue finish
draining at the same time.

Model (horizon 0, "as if this were the last request"):

    T_g(action) = (Q_g + added_gpu_tokens) / R_g
    T_s(action) = (Q_s + added_read_bytes) / R_s

    FETCH  : added_gpu = n - k (~0), added_read = (k - u) * bytes_per_token
    DIRECT : added_gpu = n - u, added_read = 0

    action = argmin_action max(T_g, T_s)      with a hysteresis margin.

k is what the controller PRICES, and under the default (design v5) it is the
block-aligned UPPER BOUND of the remaining prompt (n - u), not a measured
storage-candidate length. Storage existence on this platform is
only knowable asynchronously (the fs tier's lookup queues a faccessat batch
that resolves a scheduler step later), so a synchronous per-request probe
structurally cannot see it -- v4n_codepl runs 1-2 (2026-11-25) failed their
positive controls on exactly that mismatch (three probe bugs: 0-based
tier_idx, the primary short-circuit, and the async resolution itself).
The default controller therefore does NO discovery: it prices the full
remaining prefix and delegates discovery to the platform's own deferred
lookup, which loads whatever storage actually holds, up to the cap. A request
the controller sends FETCH behaves exactly like the v4 FETCH arm (a cold
prefix simply misses and computes); the only added behavior is the
lane-aware switch to DIRECT.

With QBENCH_CODEPLETE_AVGK=1 (the avgk variant, user 2026-11-25 ~22:20Z) the
priced k becomes k̂ = ρ·(n - u): ρ is the workload-average realized-k
fraction over the last QBENCH_CODEPLETE_AVGK_WINDOW harvests, seeded from
the QBENCH_CODEPLETE_AVGK_INIT prior (workload-known; production seeds from
the system's observable prefix-hit rate). Realized k is harvested from the
same snapshot the controller already reads -- each active request's
accepted_cached_tokens is its resolved lookup's hit length -- so only
UNCENSORED harvests count (realized below the cap we set): a capped harvest
is a lower bound on the true k, not a measurement, and DIRECT-decided
requests are censored by construction. Under avgk, partial caps return: a
FETCH decision caps the load at k̂, and the platform lookup loads
min(true_k, k̂).

Q_g / Q_s are the read-only FCFS backlog from routing_stream.snapshot
(whole unfinished prefill work in tokens, pending storage reads in bytes).
R_g is lane_costs.gpu_rate_state (windowed completion throughput, tokens per
wall second, overlap-immune). R_s is physical_fs.read_rate_state (device
completion throughput, bytes per wall second). Both fall back to the static
calibration while the windows are cold.

The actuator is the connector's existing ``max_load_tokens`` cap: 0 reproduces
the v4 DIRECT arm exactly, ``k - u`` reproduces the v4 FETCH arm (full bound
by default, k̂ under avgk). Nothing else in the request path changes, so the
arm is comparable with the anchors.

Evidence: one JSONL record per decision (``QBENCH_CODEPLETE_LOG``), carrying
both queues, both rates, both projections, the chosen action and the margin.
"""

from __future__ import annotations

import json
import math
import os
import time

FETCH = "fetch"
DIRECT = "direct"

# --- static calibration while the online windows are cold -------------------
_DEFAULT_RP = 3000.0          # prefill tokens/s; v7.6 cells set CODEPLETE_RP=15000 (measured 10k-28k)
_DEFAULT_RS = 1.0e9           # storage bytes/s
_DEFAULT_MARGIN_REL = 0.05
_DEFAULT_MARGIN_ABS = 0.25
# Sanity bounds on an ONLINE measurement (not a calibration): wide enough that
# any real device/GPU inside the band is used as measured.
_RP_MIN, _RP_MAX = 20.0, 5.0e6      # prefill tokens/s
_RS_MIN, _RS_MAX = 1.0e6, 32.0e9    # storage bytes/s


def enabled() -> bool:
    return os.environ.get("QBENCH_CODEPLETE") == "1"


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if math.isfinite(value) and value > 0 else default


def static_rates() -> tuple[float, float]:
    return (_env_float("QBENCH_CODEPLETE_RP", _DEFAULT_RP),
            _env_float("QBENCH_CODEPLETE_RS", _DEFAULT_RS))


def margin(projection_seconds: float) -> float:
    rel = _env_float("QBENCH_CODEPLETE_MARGIN_REL", _DEFAULT_MARGIN_REL)
    ab = _env_float("QBENCH_CODEPLETE_MARGIN_ABS", _DEFAULT_MARGIN_ABS)
    return max(rel * max(projection_seconds, 0.0), ab)


# --- geometry ---------------------------------------------------------------
def bytes_per_token(manager, state) -> float:
    """KV bytes per prompt token on the storage tier (chunk granularity)."""
    try:
        tiers = manager.secondary_tiers
        if not tiers:
            return 0.0
        chunk_tokens = state.config.kv_group_configs[0].tokens_per_chunk
        if chunk_tokens <= 0:
            return 0.0
        return float(tiers[0].block_size_bytes) / float(chunk_tokens)
    except Exception:  # noqa: BLE001 - geometry is advisory only
        return 0.0



# --- lanes ------------------------------------------------------------------
def view_for(manager, states, target_id) -> dict:
    """Read-only FCFS backlog view (routing_stream.snapshot)."""
    from vllm.v1.kv_offload.tiering.routing_stream import snapshot
    return snapshot(states, manager, target_id)


# --- v7.6 depletion fixes (QBENCH_DEPLETION_BUSY=1) ---------------------------
# User design (2026-11-26): measure each queue's DEPLETION, per busy second,
# and count in the prefill queue only work the GPU can actually do.
#   r_g: lane_costs.gpu_busy_rate_state -- tokens per GPU-busy second
#   r_s: v7.5 wall-clock completion throughput (v7.7: the v7.6 busy-time
#        form under-read the parallel storage lane; opt-in QBENCH_RS_BUSY=1)
#   q_g: a FETCH-decided request whose load has not landed yet counts only
#        its TAIL (n - u - cap) in the prefill queue; its read is already in
#        q_s. Before v7.6 the whole prompt was charged to both queues
#        (deferred lookup -> loaded tokens 0), inflating q_g/r_g to 30-250 s.
_FETCH_REG_CAP = 8192
_fetch_reg: dict = {}             # rid -> {"t", "u", "cap"} for FETCH decisions


def busy_enabled() -> bool:
    return os.environ.get("QBENCH_DEPLETION_BUSY") == "1"


def note_fetch_decision(rid: str, u: int, cap: int, now: float) -> None:
    if not busy_enabled() or cap <= 0:
        return
    _fetch_reg[rid] = {"t": now, "u": u, "cap": cap}
    if len(_fetch_reg) > _FETCH_REG_CAP:
        for old in [r for r, v in _fetch_reg.items() if now - v["t"] > 600.0]:
            del _fetch_reg[old]


def prefill_queue_tokens(view: dict) -> tuple[int, int]:
    """(q_g, q_g_raw). q_g_raw is the v7.3 snapshot sum; q_g charges an
    in-flight FETCH request only its computable tail."""
    raw = int(view["compute_tokens"])
    if not busy_enabled():
        return raw, raw
    q = 0
    for r in view.get("compute_requests", []):
        tokens = int(r["whole_unfinished_prefill_tokens"])
        reg = _fetch_reg.get(r["request_id"])
        if reg is not None and int(r["accepted_cached_tokens"]) < reg["u"] + reg["cap"]:
            tail = max(0, int(r["prompt_tokens"]) - reg["u"] - reg["cap"])
            # v7.15 (QBENCH_QG_READY=1, user 2026-11-27 ~15:10Z): the read has not
            # landed, so the GPU cannot work on this tail yet -- count 0, not the tail.
            # On v7.14 these tails alone kept q_g >= 8,192 (p10 12k) while the GPU idled.
            tokens = 0 if qg_ready_only() else min(tokens, tail)
        q += tokens
    return q, raw


def qg_ready_only() -> bool:
    return os.environ.get("QBENCH_QG_READY") == "1"


# v7.15 storage-rate curve: aggregate read bytes/s by reads in flight, measured on the
# v4d2c25_fetch_v711 trace (storage_curve.py, k x median per-stream rate). Storage is a
# parallel lane: its drain rate depends on how many reads share it.
_DEFAULT_RS_CURVE = ("1:1.38,2:2.74,3:3.98,4:5.23,5:6.33,6:7.54,7:8.62,8:9.53,9:10.35,"
                     "10:11.05,11:11.63,12:11.97,13:12.14,14:12.27,15:12.4")


def rs_curve() -> dict:
    out = {}
    for part in os.environ.get("QBENCH_RS_CURVE", _DEFAULT_RS_CURVE).split(","):
        k, v = part.split(":")
        out[int(k)] = float(v) * 1e9
    return out


def rs_at(reads: int) -> float:
    """Aggregate storage rate (bytes/s) with `reads` in flight; clamped to the curve."""
    c = rs_curve()
    k = min(max(int(reads), min(c)), max(c))
    while k not in c:
        k -= 1
    return c[k]


def rs_mode() -> str:
    """v7.8 storage-rate source: "static" | "saturated" | "" (legacy online)."""
    return os.environ.get("QBENCH_RS_MODE", "")


def lane_from_view(view: dict, now: float) -> dict:
    """Both queue lengths and both drain rates, with their provenance."""
    from vllm.v1.study_queue import lane_costs

    rp_static, rs_static = static_rates()
    # Online values are the measurement; the constants above are only a
    # cold-start prior and a sanity bound, never a calibration to be trusted.
    rp, rp_src = rp_static, "static"
    gpu = lane_costs.gpu_rate_state(now)
    if gpu is not None and gpu[0] > 0:
        rp, rp_src = min(max(float(gpu[0]), _RP_MIN), _RP_MAX), "online"
    rs, rs_src = rs_static, "static"
    observed = view.get("read_bytes_s_observed")
    mode = rs_mode()
    if mode == "static":
        # v7.8 static: the user-given storage rate (CODEPLETE_RS), never measured
        rs_src = "static_user"
    elif mode == "curve":
        # v7.15: drain rate at the current number of reads in flight (at least 1)
        rs, rs_src = rs_at(max(1, len(view.get("read_jobs", [])))), "curve"
    elif mode == "knee":
        # v7.12: storage drain rate = aggregate capacity at the measured knee
        _cap = storage_knee()[1]
        if _cap:
            rs, rs_src = min(max(_cap, _RS_MIN), _RS_MAX), "knee_capacity"
    elif mode == "saturated":
        # v7.8 saturated: physical_fs only records samples from windows where
        # storage was loaded (>= QBENCH_RS_SAT_MIN_INFLIGHT reads in flight),
        # so the last such sample is a capacity measurement and does not age
        # out; until the first one exists the user-given rate applies.
        if observed is not None and view.get("read_rate_samples", 0) >= 3:
            rs, rs_src = min(max(float(observed), _RS_MIN), _RS_MAX), "online_saturated"
    elif (observed is not None and view.get("read_rate_samples", 0) >= 20
            and 0 <= view.get("read_rate_age_s", 1e9) <= 120):
        rs, rs_src = min(max(float(observed), _RS_MIN), _RS_MAX), "online"
    q_g, q_g_raw = prefill_queue_tokens(view)
    extra = {"q_g_raw": q_g_raw, "rate_mode": "busy"} if busy_enabled() else {}
    return {
        **extra,
        "q_g": q_g,
        "q_s": int(view["read_bytes"]),
        "r_g": rp,
        "r_s": rs,
        "r_g_source": rp_src,
        "r_s_source": rs_src,
    }


def lanes(manager, states, target_id, now: float) -> dict:
    """snapshot + lane_from_view (compat wrapper; cap_for calls the parts)."""
    return lane_from_view(view_for(manager, states, target_id), now)


def project(lane: dict, n: int, u: int, k: int, bpt: float, shared_bytes: float = 0.0) -> dict:
    """Both actions' drain-to-empty times; horizon 0, no offered-load forecast.
    v7.23: shared_bytes = part of the k - u tokens whose storage read is already in flight
    for another request (this request joins that read and does not read them itself)."""
    qg, qs, rg, rs = lane["q_g"], lane["q_s"], lane["r_g"], lane["r_s"]
    fetch_read = max(0.0, max(0, k - u) * bpt - max(0.0, float(shared_bytes)))
    return {
        FETCH: {"t_g": (qg + max(0, n - k)) / rg,
                "t_s": (qs + fetch_read) / rs,
                "added_gpu": max(0, n - k),
                "added_read": fetch_read},
        DIRECT: {"t_g": (qg + max(0, n - u)) / rg,
                 "t_s": qs / rs,
                 "added_gpu": max(0, n - u),
                 "added_read": 0.0},
    }


_explore_counts = {"s": 0, "g": 0}   # per-probe-kind cadence counters (v7.3)


def explore_due(cold: bool, every: int = 10, key: str = "s") -> bool:
    """Deterministic cold-lane probe.

    While the storage lane has no rate samples it can only be judged by the
    static prior, and if that prior is pessimistic the controller would never
    fetch -- so it would never observe the lane it is supposed to balance.
    Every ``every``-th decision pays one FETCH to keep the estimate alive, so
    exploration is bounded at 10% of decisions and stops as soon as the read
    window is warm (user bound, 2026-11-24). ``key`` keeps one cadence
    counter per probe kind (v7.3: "s" storage FETCH probe, "g" GPU DIRECT
    probe) so the two never steal each other's rhythm.
    """
    if not cold:
        return False
    n = _explore_counts.get(key, 0) + 1
    _explore_counts[key] = n
    return n % max(1, every) == 0


def _rg_probe_due(lane: dict) -> bool:
    """GPU-lane probe condition (v7.3, user bootstrap-loop theory 2026-11-26).

    r_g falls back to the static prior whenever the work-event window is
    empty (cold start, or everything routed FETCH for > _WINDOW_S). That
    prior UNDERSTATES a real engine by ~7x (3k vs ~20k tok/s measured on
    this platform), so every projection overprices DIRECT and the controller
    over-fetches -- the one action that cannot produce the missing samples,
    so the loop never breaks on its own. Probe DIRECT instead. Inert in avgk
    mode (frozen v7.2 semantics) and when EMPIRICAL_LANES is off (r_g can
    never go online there; static-prior cells must not pay for it).
    """
    if avgk_enabled():
        return False
    if lane["r_g_source"] != "static" or lane["r_s_source"] != "online":
        return False
    from vllm.v1.study_queue import lane_costs
    return lane_costs.enabled()


_last_tie = {"tie": False}


def margin_symmetric() -> bool:
    return os.environ.get("QBENCH_MARGIN_SYMMETRIC") == "1"


def choose(projections: dict) -> tuple[str, float]:
    """argmin over lanes of max(T_g, T_s), with a hysteresis margin.

    Legacy (v7.0-v7.7): one-sided -- FETCH must win by the margin, so every
    near-tie went DIRECT (v7.5 rs4: 464 of its 465 DIRECTs were margin-only).
    v7.8 (QBENCH_MARGIN_SYMMETRIC=1, user 2026-11-26 19:05Z): the lower
    projection wins whenever the gap exceeds the margin, in either direction.
    Inside the margin (a real tie) the action whose two lanes end closest
    together -- smallest |T_g - T_s| -- wins: the user's golden-ratio rule,
    both queues empty at the same time. Exact balance ties go FETCH."""
    worst = {a: max(p["t_g"], p["t_s"]) for a, p in projections.items()}
    need = margin(min(worst.values()))
    gap = worst[DIRECT] - worst[FETCH]
    _last_tie["tie"] = False
    if not margin_symmetric():
        if worst[FETCH] + need < worst[DIRECT]:
            return FETCH, gap
        return DIRECT, gap
    if gap > need:
        return FETCH, gap
    if gap < -need:
        return DIRECT, gap
    _last_tie["tie"] = True
    imbalance = {a: abs(p["t_g"] - p["t_s"]) for a, p in projections.items()}
    return (DIRECT if imbalance[DIRECT] < imbalance[FETCH] else FETCH), gap


# --- avgk k-model (user 2026-11-25 ~22:20Z) ---------------------------------
# k̂ = ρ·(n-u): ρ is the workload-average realized-k fraction over the last
# AVGK_WINDOW harvests, seeded from the AVGK_INIT prior. Realized k comes
# from the same snapshot the controller already reads (accepted_cached_tokens
# = num_hit_chunks × chunk of each active request). Only uncensored harvests
# count (realized < the cap we set); DIRECT-decided requests never enter the
# window (cap 0 suppresses their lookup). A FETCH decision caps the load at
# k̂, so the platform's deferred lookup loads min(true_k, k̂).

_AVGK_HARVEST_MIN_AGE_S = 20.0   # must outlive this to count as a true miss
_avgk = {"pending": {}, "window": [], "last_push": None}


def avgk_enabled() -> bool:
    return os.environ.get("QBENCH_CODEPLETE_AVGK") == "1"


def _avgk_prior() -> float:
    return min(max(_env_float("QBENCH_CODEPLETE_AVGK_INIT", 0.8), 0.05), 0.99)


def _avgk_window_len() -> int:
    try:
        w = int(os.environ.get("QBENCH_CODEPLETE_AVGK_WINDOW", "256"))
    except ValueError:
        return 256
    return max(w, 8)


def _avgk_push(n: int, realized: float) -> None:
    window = _avgk["window"]
    window.append(realized / float(n))
    del window[:-_avgk_window_len()]
    _avgk["last_push"] = time.monotonic()


def _avgk_starved(now: float) -> bool:
    """The ρ window needs a full-bound probe (keeps the estimate alive).

    Once the read lane is warm, k̂ caps make most fetches censored
    (realized == cap), so only naturally-uncensored small-availability
    requests feed the window and ρ drifts into the small-n tail (run4
    analysis, 2026-11-26). The user's exploration bound exists precisely
    to keep estimates alive (2026-11-24), so starvation re-arms the
    every-10th probe cadence. Bounded: probes fire only while the window
    is thin (<32 samples) or its last sample is >120 s old."""
    if not avgk_enabled():
        return False
    if len(_avgk["window"]) < 32:
        return True
    lp = _avgk.get("last_push")
    return lp is None or now - lp > 120.0


def _harvest_avgk(view: dict, now: float) -> None:
    """Fold realized k of past fetch decisions into the ρ window."""
    if not _avgk["pending"]:
        return
    live = {r["request_id"]: r for r in view.get("compute_requests", [])}
    for rid, rec in list(_avgk["pending"].items()):
        r = live.get(rid)
        if r is None:
            # Left the view. Only trust an aged zero from a request we
            # actually observed while live ("checked"): an unchecked
            # departure may have loaded its cap and finished between two
            # decisions, and counting it as k=0 poisons ρ (run2 cold-start
            # false zero, 2026-11-26 00:00Z — a departed pre-driver fetch
            # was the window's only sample). True misses ARE observable
            # while resident (cached stays 0 across checks).
            if (rec.get("checked") and rec.get("seen", 0) == 0
                    and now - rec["t"] >= _AVGK_HARVEST_MIN_AGE_S):
                _avgk_push(rec["n"], 0.0)
            _avgk["pending"].pop(rid, None)
            continue
        rec["checked"] = True
        cached = int(r.get("accepted_cached_tokens") or 0)
        if cached > rec.get("seen", 0):
            rec["seen"] = cached
            if cached < rec["cap"]:        # uncensored: a real measurement
                _avgk_push(int(r["prompt_tokens"]), float(cached))
                _avgk["pending"].pop(rid, None)
            # censored (cached >= cap): keep pending; dropped on exit
    if len(_avgk["pending"]) > 4096:
        for rid in [k for k, v in _avgk["pending"].items()
                    if now - v["t"] > 600.0]:
            _avgk["pending"].pop(rid, None)


def note_realized_k(rid: str, realized: float) -> None:
    """Load-completion feed (trace.py observe_remote_kv_result hook):
    the AUTHORITATIVE realized k of a fetch-decided request, measured at
    the connector's ack. The snapshot-based harvest in _harvest_avgk
    structurally misses it: a P-leg (max_tokens=1) request leaves the
    snapshot view (first output / FINISHED) the same step its deferred
    lookup resolves, i.e. between two ~0.3 s-apart decisions (run3
    evidence: 584/603 fetch acks carried credits, zero live-view
    harvests, k_samples pinned at 0). Credit = num_computed_tokens at
    ack ≈ loaded prefix (P-legs show u=0; residual GPU-local hits are
    bounded by the <5% prefix-cache rule)."""
    rec = _avgk["pending"].pop(rid, None)
    if rec is None:
        return                    # DIRECT-decided / foreign / already folded
    if realized < rec["cap"]:     # uncensored: a real measurement
        _avgk_push(rec["n"], max(float(realized), 0.0))
    # censored (realized >= cap): a lower bound, not a measurement: dropped


def avgk_ratio() -> tuple[float | None, int]:
    """(ρ, samples); None while the window is empty (the prior applies)."""
    w = _avgk["window"]
    return (sum(w) / len(w), len(w)) if w else (None, 0)


def avgk_k(n: int, u: int, chunk: int, limit: int) -> tuple[int, float | None, int]:
    """k̂ under the avgk model: block-aligned ρ·(n-u), clamped to the bound."""
    rho, samples = avgk_ratio()
    prior = rho if rho is not None else _avgk_prior()
    want = int(prior * (n - u)) // chunk * chunk
    return min(limit, u + want), rho, samples


# --- klookup: decide on the storage lookup's answer, before any read (v7.5) --
# User design (2026-11-26): the lookup reports "k of the n prompt tokens are
# fetchable from storage"; only THEN does the controller choose FETCH (load
# those k, compute the rest) or DIRECT (compute everything, as if nothing
# were found).
#
# Why v7.4 could not do this: it decided after the NATIVE lookup resolved,
# and the native walk is also the loader -- every storage hit starts a
# promotion (tiering/manager.py lookup -> _initiate_promotion), and the walk
# only resolves once those reads finish. By decision time the prefix had
# already been read, and a DIRECT would have orphaned the staged chunks, so
# v7.4 forced FETCH for every k > 0.
#
# v7.5 discovers with the platform's promotion-free probe instead:
# TieringOffloadingManager.inspect_lookup (manager.py:518, "Discover a chunk
# without reserving space or initiating promotion") -- the same probe the
# v2 routing path uses before its own decision (scheduler.py _routing_lookup,
# the inspect loop at ~1100-1135). Its storage answer comes from the fs
# tier's AsyncLookupManager: the first probe of a key only queues it
# (RETRY), the tier's on_schedule_end flush posts one faccessat batch per
# step to a worker thread, and the verdict is read on a later step. While
# any probe is unresolved the patched scheduler hook skips the native lookup
# and the request defers (nothing promoted, nothing read). Once every probed
# chunk has an answer:
#   extent == 0 -> DIRECT, cap 0 (reason klookup_miss)
#   extent  > 0 -> the v7.3 co-depletion decision with k = u + extent and a
#                  fresh queue/rate snapshot: FETCH caps the load at exactly
#                  extent; DIRECT caps it at 0 and the native lookup walks
#                  no keys at all, so no chunk is promoted or orphaned.
# Then the native lookup runs under that cap (verdicts are cached per key,
# so a FETCH does not pay a second metadata round trip).
#
# A CPU-resident chunk seen during discovery (a store cascade still in
# flight from an earlier turn; under TIERING_ALWAYS_FROM_STORAGE CPU is never
# a read source and such chunks leave once the store completes) counts as
# pending, exactly as the native lookup waits on HIT_PENDING for it.
# A deadline (QBENCH_CODEPLETE_KLOOKUP_DEADLINE_S, default 2.0 s from the
# first probe) bounds the wait: past it the controller decides with the v5
# bound (k = n - u). That is safe for both actions here because discovery
# never promotes anything.
_KLOOKUP_PENDING_CAP = 4096      # registry hygiene, mirrors _avgk's discipline
_KLOOKUP_SWEEP_S = 600.0
_klookup = {"pending": {}, "shared": {}}   # pending: rid -> {"t": first probe, "steps": n}; shared (v7.23): rid -> chunks read for someone else


def klookup_enabled() -> bool:
    return os.environ.get("QBENCH_CODEPLETE_KLOOKUP") == "1"


def klookup_staged_enabled() -> bool:
    """v7.23 (QBENCH_KLOOKUP_STAGED, default on; 0 = the v7.22 discovery): a chunk found in
    CPU staging counts as a resolved storage hit, and chunks whose storage read is already
    in flight for another request are not charged to this request's own read."""
    return os.environ.get("QBENCH_KLOOKUP_STAGED", "1") != "0"


def klookup_deadline_s() -> float:
    return _env_float("QBENCH_CODEPLETE_KLOOKUP_DEADLINE_S", 2.0)


def klookup_waiting(state) -> bool:
    """True while this request's storage discovery is unresolved.

    The scheduler hook calls this when cap_for returned None, and skips the
    native lookup (deferring the request) only if it is True. False for
    every request the klookup path never registered (KLOOKUP off, router
    cap, n <= 1, unsupported geometry), so those keep v7.3 behavior.
    """
    try:
        return (enabled() and klookup_enabled()
                and getattr(state, "max_load_tokens", None) is None
                and state.req.request_id in _klookup["pending"])
    except Exception:  # noqa: BLE001 - serving must never break on the controller
        return False


def _klookup_sweep(now: float) -> None:
    if len(_klookup["pending"]) <= _KLOOKUP_PENDING_CAP:
        return
    for rid in [r for r, rec in _klookup["pending"].items()
                if now - rec["t"] > _KLOOKUP_SWEEP_S]:
        del _klookup["pending"][rid]
        _klookup["shared"].pop(rid, None)


def klookup_discover(manager, state, n: int, u: int) -> int | None:
    """Storage-fetchable extent beyond u, in tokens; None while pending.

    Mirrors the v2 routing discovery walk (scheduler.py _routing_lookup):
    complete chunks only, one prompt token kept to compute, scan stops at
    the first MISS but continues past RETRY so every chunk's metadata probe
    is queued in the same step. Raises LookupError when the request is
    outside the supported geometry (the caller falls back to the bound).
    """
    if not hasattr(manager, "inspect_lookup"):
        raise LookupError("manager has no promotion-free probe")
    if len(state.group_states) != 1 or len(manager.secondary_tiers) != 1:
        raise LookupError("klookup needs one KV group and one storage tier")
    if getattr(state.req, "num_tokens", n) != n:
        raise LookupError("request already carries output tokens")
    chunk = state.config.kv_group_configs[0].tokens_per_chunk
    limit = max(u, n - 1)
    start, end = u // chunk, limit // chunk
    if (end - start) * chunk - u % chunk < chunk:
        return 0
    pending = False
    hits = 0
    shared = 0
    staged_ok = klookup_staged_enabled()
    inflight = getattr(manager, "_study_promo_waiters", None) if staged_ok else None
    for key in state.group_states[0].offload_keys[start:end]:
        probe = manager.inspect_lookup(key, state.req_context)
        result = probe.result.name
        if result == "MISS":
            break
        if staged_ok and probe.tier_idx is None and result in ("HIT", "HIT_PENDING"):
            # v7.23: the chunk sits in CPU staging. Under the storage-only mask that
            # means it is being read from storage for a request, held for the group
            # that waited for that read, or on its way to storage: a FETCH will get
            # it. It is a resolved hit, not an unknown. (Before v7.23 this kept the
            # discovery pending; on workload 1 the shared system prompt is in staging
            # almost all the time, so 87-98 % of discoveries ran into the 2 s deadline.)
            if not pending:
                hits += 1
                if inflight is not None and key in inflight:
                    shared += 1          # read in flight for someone else: we join it
            continue
        if probe.tier_idx is None or result in ("RETRY", "HIT_PENDING"):
            # unresolved storage verdict, or a CPU-resident chunk (in-flight
            # store cascade) that the native lookup would also wait on
            pending = True
            continue
        if not pending:
            hits += 1
    if pending:
        return None
    _klookup["shared"][state.req.request_id] = shared
    k = max(u, (start + hits) * chunk)
    return k - u if k - u >= chunk else 0


# --- v7.9 saturate-then-balance (QBENCH_SATURATE=1, user 2026-11-26 ~19:40Z) ------
# "Make sure BOTH lanes are saturated; ONCE they are, push toward the golden ratio of
# the queues' depletion -- to avoid local minima." Every rate the earlier versions
# measured was wrong when its lane was underused (wall r_g collapsed while P fetched;
# r_s read one stream while P computed), and the controller then confirmed its own
# belief. Here the policy itself keeps both lanes loaded, so the rates it measures are
# capacities and no lane can be starved into looking slow.
#   fill   : storage unsaturated (< QBENCH_SAT_READS read jobs queued or in flight,
#            default 6 ~ 8 GB/s / ~1.4 GB/s per stream) -> FETCH (reason fill_storage);
#            else GPU unsaturated (q_g < QBENCH_SAT_GPU_TOKENS, default 8192 = one full
#            batch) -> DIRECT (fill_gpu)
#   balance: both saturated -> the action whose two lanes end closest together,
#            argmin |T_g - T_s| (both queues empty at the same time); ties -> FETCH
# Exploration hatches are off: filling IS the exploration.


def saturate_enabled() -> bool:
    return os.environ.get("QBENCH_SATURATE") == "1"


def _sat_int(name: str, default: int) -> int:
    try:
        return max(1, int(os.environ.get(name, str(default))))
    except ValueError:
        return default


def storage_knee() -> tuple[int, float | None, str]:
    """(saturation threshold in concurrent reads, capacity bytes/s or None, source).
    v7.12: with QBENCH_RS_KNEE=1 the threshold is the measured bandwidth knee
    (physical_fs.knee_state); until it is measured, QBENCH_RS_KNEE_DEFAULT (4)."""
    if os.environ.get("QBENCH_RS_KNEE") == "1":
        try:
            from vllm.v1.study_queue import physical_fs
            st = physical_fs.knee_state()
        except Exception:  # noqa: BLE001
            st = None
        if st is not None:
            return max(1, int(st[0])), float(st[1]), "knee_online"
        return _sat_int("QBENCH_RS_KNEE_DEFAULT", 4), None, "knee_default"
    return _sat_int("QBENCH_SAT_READS", 6), None, "sat_reads"


def storage_drain_saturated(lane: dict, own_read_bytes: float) -> tuple[bool, float, float]:
    """v7.13 (QBENCH_SAT_STORAGE_MODE=drain, user 2026-11-27 ~13:45Z): storage is
    saturated when its backlog would take at least one more read to drain:
    Q_s / r_s >= own_read_bytes / r_s (this request's own read), or
    QBENCH_SAT_STORAGE_S (0.35 s) when the request has no read. The read COUNT
    (v7.9-v7.12) missed backlogs in bytes: one read is a whole prompt (2.5-3.4 GB),
    so 4 reads held a median 17.6 GB (~2 s) yet counted as "not saturated".
    Returns (saturated, drain_s, threshold_s)."""
    rs = max(float(lane["r_s"]), 1.0)
    drain = float(lane["q_s"]) / rs
    thr = own_read_bytes / rs if own_read_bytes > 0 else _env_float("QBENCH_SAT_STORAGE_S", 0.35)
    return drain >= thr, drain, thr


_ff_seed = {"n": 0}               # fetchable decisions forced to FETCH at cold start (v7.16)


_direct_reg: dict = {}            # rid -> decision time, DIRECT decisions (v7.17)


def note_direct_decision(rid: str, now: float) -> None:
    _direct_reg[rid] = now
    if len(_direct_reg) > _FETCH_REG_CAP:
        for old in [r for r, t in _direct_reg.items() if now - t > 600.0]:
            del _direct_reg[old]


def directs_in_progress(view: dict) -> int:
    """DIRECT-decided requests whose prefill is not finished yet."""
    return sum(1 for r in view.get("compute_requests", [])
               if r["request_id"] in _direct_reg and int(r["whole_unfinished_prefill_tokens"]) > 0)


def rule() -> str:
    """v7.16 decision rule selector: "finish_first" | "marginal" (v7.24) | "" (earlier rules)."""
    return os.environ.get("QBENCH_RULE", "")


def stream_rate_at(reads: int) -> tuple[float, str]:
    """Per-read storage bytes/s when `reads` reads share the lane. Learned online from
    completed reads (physical_fs.stream_rate) once a level has >= 5 samples; until then
    the measured curve (aggregate / reads)."""
    k = max(1, int(reads))
    try:
        from vllm.v1.study_queue import physical_fs
        v = physical_fs.stream_rate(k)
    except Exception:  # noqa: BLE001
        v = None
    if v and v > 0:
        return min(max(v, _RS_MIN), _RS_MAX), "online"
    return rs_at(k) / min(k, max(rs_curve())), "curve"


def finish_first(n: int, u: int, k: int, own_read_bytes: float, reads: int,
                 q_g_ready: float, r_g: float) -> dict:
    """v7.16 (QBENCH_RULE=finish_first): send the request to the lane where it finishes
    sooner, with estimators that match what was measured (estimator_fit.py):
      FETCH : its read shares storage with the reads in flight (processor sharing), so it
              lands after own_bytes / stream_rate(reads + 1); then its tail needs the GPU,
              which must first clear the work that is ready now.
      DIRECT: it computes behind the GPU work that is ready now.
    When both lanes are loaded this equalises the two finish times, which is co-depletion
    (the golden ratio); when a lane is idle it uses it. Tie -> FETCH."""
    rg = max(float(r_g), 1.0)
    per, src = stream_rate_at(reads + 1)
    t_read = own_read_bytes / per if own_read_bytes > 0 else 0.0
    t_gq = max(0.0, float(q_g_ready)) / rg
    t_fetch = max(t_read, t_gq) + max(0, n - k) / rg
    t_direct = (max(0.0, float(q_g_ready)) + max(0, n - u)) / rg
    return {"action": DIRECT if t_direct < t_fetch else FETCH,
            "ff_t_read": t_read, "ff_t_fetch": t_fetch, "ff_t_direct": t_direct,
            "ff_stream_bps": per, "ff_stream_src": src}


def gpu_work_list(view: dict) -> list[int]:
    """v7.24: remaining GPU prompt tokens of every request in the engine that still needs the GPU.
    A FETCH-decided request whose read has not landed counts only its tail (n - u - cap): that is
    all it will ask of the GPU. Unlike q_g, not-yet-ready tails are included, because work started
    now is still running when they become ready and competes with them."""
    out = []
    for r in view.get("compute_requests", []):
        tokens = int(r["whole_unfinished_prefill_tokens"])
        reg = _fetch_reg.get(r["request_id"])
        if reg is not None and int(r["accepted_cached_tokens"]) < reg["u"] + reg["cap"]:
            tokens = min(tokens, max(0, int(r["prompt_tokens"]) - reg["u"] - reg["cap"]))
        if tokens > 0:
            out.append(tokens)
    return out


def marginal_delay(n: int, u: int, k: int, own_read_bytes: float, view: dict,
                   ff: dict, r_g: float) -> dict:
    """v7.24 (QBENCH_RULE=marginal, user 2026-11-29: no fixed limits or factors, only queue lengths
    and speeds). Each lane's cost = this request's own finish time (finish_first's estimate) + the
    delay this choice adds to the requests already in the engine. Both lanes are modelled as
    processor sharing at their measured aggregate rate: adding a job of size x delays each existing
    job j of remaining size r_j by min(x, r_j) / rate.
      FETCH : its read delays every read in flight (bytes / aggregate storage rate, the per-read rate
              at reads + 1 times reads + 1); its tail (n - k tokens) delays every request needing the GPU.
      DIRECT: its whole prompt (n - u tokens) delays every request needing the GPU, including the
              tails of fetched requests still waiting for their reads.
    Read sizes are whole-job bytes (an upper bound on what is left). The sum of own + added delay is
    the change in the total of all finish times, i.e. it minimises average prefill latency.
    Lower cost wins; a tie goes to FETCH. Replaces the fixed limit on recomputes (QBENCH_FF_MAX_DIRECT
    is not applied under this rule)."""
    reads = view.get("read_jobs", [])
    agg = max(float(ff["ff_stream_bps"]) * (len(reads) + 1), 1.0)
    rg = max(float(r_g), 1.0)
    x = max(0.0, float(own_read_bytes))
    gpu = gpu_work_list(view)
    tail = max(0, n - k)
    prompt = max(0, n - u)
    ext_fetch_s = sum(min(x, float(r["bytes"])) for r in reads) / agg if x > 0 else 0.0
    ext_fetch_g = sum(min(tail, g) for g in gpu) / rg if tail > 0 else 0.0
    ext_direct = sum(min(prompt, g) for g in gpu) / rg if prompt > 0 else 0.0
    cost_fetch = float(ff["ff_t_fetch"]) + ext_fetch_s + ext_fetch_g
    cost_direct = float(ff["ff_t_direct"]) + ext_direct
    return {"action": DIRECT if cost_direct < cost_fetch else FETCH,
            "mc_cost_fetch": cost_fetch, "mc_cost_direct": cost_direct,
            "mc_ext_fetch_storage": ext_fetch_s, "mc_ext_fetch_gpu": ext_fetch_g,
            "mc_ext_direct": ext_direct, "mc_gpu_requests": len(gpu),
            "mc_storage_agg_bps": agg}


def balance_only() -> bool:
    return os.environ.get("QBENCH_BALANCE_ONLY") == "1"


def gpu_coupled() -> bool:
    return os.environ.get("QBENCH_SAT_GPU_COUPLED") == "1"


def read_landing_s(read_jobs: int, own_read_bytes: float, r_s: float) -> float:
    """v7.14: when would a FETCH decided now land on the GPU? Its read shares the
    storage capacity r_s with the reads already in flight, so it gets about
    r_s / (read_jobs + 1) and lands after own_read_bytes at that rate."""
    if own_read_bytes <= 0:
        return 0.0
    return own_read_bytes * (read_jobs + 1) / max(float(r_s), 1.0)


def saturation_choice(read_jobs: int, q_g: int, projections: dict,
                      storage_saturated: bool | None = None,
                      landing_s: float | None = None) -> tuple[str, str]:
    """(action, reason) under the v7.9 saturate-then-balance rule. v7.13: when
    storage_saturated is given (drain-time test), it replaces the read-count test.
    v7.14 (QBENCH_SAT_GPU_COUPLED=1, landing_s given): the two lanes share P's GPU
    -- every FETCH needs it (KV space, transfer, tail) when its read lands. A DIRECT
    is allowed only if the GPU queue it creates drains before reads decided now land
    (t_g_direct <= landing_s); otherwise FETCH. On v7.13 the balance step pushed the
    GPU to 99 % busy and FETCH requests waited 1.6 s for it (fetch-only: 0.12 s)."""
    guard = landing_s is not None and projections[DIRECT]["t_g"] > landing_s
    if balance_only():
        # v7.15 (QBENCH_BALANCE_ONLY=1, user ~15:10Z: the 11-read gate kept us off the
        # golden ratio): no fill gates, every decision balances the two drain times.
        imbalance = {a: abs(p["t_g"] - p["t_s"]) for a, p in projections.items()}
        if imbalance[DIRECT] < imbalance[FETCH]:
            return (FETCH, "balance_gpu_guard") if guard else (DIRECT, "balance")
        return FETCH, "balance"
    if storage_saturated is None:
        storage_saturated = read_jobs >= storage_knee()[0]
    if not storage_saturated:
        return FETCH, "fill_storage"
    if q_g < _sat_int("QBENCH_SAT_GPU_TOKENS", 8192):
        return (FETCH, "fill_gpu_guard") if guard else (DIRECT, "fill_gpu")
    imbalance = {a: abs(p["t_g"] - p["t_s"]) for a, p in projections.items()}
    if imbalance[DIRECT] < imbalance[FETCH]:
        return (FETCH, "balance_gpu_guard") if guard else (DIRECT, "balance")
    return FETCH, "balance"


def _klookup_decide(connector, state, n: int, u: int, k: int, k_source: str,
                    rec: dict, timed_out: bool) -> int:
    """v7.3 decision sequence with k swapped in; returns the cap (0 = DIRECT)."""
    now = time.monotonic()
    bpt = bytes_per_token(connector.manager, state)
    view = view_for(connector.manager, connector._req_status,
                    state.req.request_id)
    lane = lane_from_view(view, now)
    # v7.23: chunks whose storage read is already in flight for another request
    _shared_chunks = int(_klookup["shared"].pop(state.req.request_id, 0) or 0)
    if k_source != "lookup":
        _shared_chunks = 0
    try:
        _chunk_tok = int(state.config.kv_group_configs[0].tokens_per_chunk)
    except Exception:  # noqa: BLE001
        _chunk_tok = 0
    _shared_bytes = float(_shared_chunks * _chunk_tok) * bpt
    projections = project(lane, n, u, k, bpt, _shared_bytes)
    action, advantage = choose(projections)
    reason = "co_depletion_tie" if _last_tie["tie"] else "co_depletion"
    sat_fields = {}
    if rule() in ("finish_first", "marginal"):
        n_reads = len(view.get("read_jobs", []))
        ff = finish_first(n, u, k, projections[FETCH]["added_read"], n_reads,
                          lane["q_g"], lane["r_g"])
        action, reason = ff.pop("action"), "finish_first"
        advantage = ff["ff_t_fetch"] - ff["ff_t_direct"]
        # v7.24: the aggregate storage rate this decision implies (per-read rate x reads incl. this
        # one); logged for both rules so the golden-ratio graph can use what the decision used.
        ff["rs_used_bps"] = float(ff["ff_stream_bps"]) * (n_reads + 1)
        if rule() == "marginal":
            mc = marginal_delay(n, u, k, projections[FETCH]["added_read"], view, ff, lane["r_g"])
            action, reason = mc.pop("action"), "marginal"
            advantage = mc["mc_cost_fetch"] - mc["mc_cost_direct"]
            ff.update(mc)
        # cold start: the first QBENCH_FF_SEED_FETCH (4) fetchable requests load from
        # storage, so the read path is exercised (positive control) and the per-read
        # rate tracker gets its first samples before the rule relies on it.
        if projections[FETCH]["added_read"] > 0 and _ff_seed["n"] < _sat_int("QBENCH_FF_SEED_FETCH", 4):
            _ff_seed["n"] += 1
            action, reason = FETCH, "seed_fetch"
        # v7.17 (QBENCH_FF_MAX_DIRECT, 0 = off): with the engine's prefill cap C each running
        # DIRECT takes C tokens of every step, so N of them leave 8,192 - N*C for FETCH tails.
        # On v7.16 (C = 2,048, no limit) the ready queue was 2.5-5 prompts deep and FETCH
        # requests still needed ~9 steps after their read. Keep at most N DIRECTs in progress.
        _nd = directs_in_progress(view)
        _max_d = _env_float("QBENCH_FF_MAX_DIRECT", 0)
        if (action == DIRECT and _max_d > 0 and _nd >= _max_d and projections[FETCH]["added_read"] > 0
                and rule() == "finish_first"):
            action, reason = FETCH, "direct_limit"
        sat_fields = {"sat_read_jobs": n_reads, "ff_directs_running": _nd, **ff}
    elif saturate_enabled():
        n_reads = len(view.get("read_jobs", []))
        _kn, _cap, _ksrc = storage_knee()
        if os.environ.get("QBENCH_SAT_STORAGE_MODE") == "drain":
            _ssat, _sdrain, _sthr = storage_drain_saturated(lane, projections[FETCH]["added_read"])
        else:
            _ssat, _sdrain, _sthr = n_reads >= _kn, None, None
        # v7.15 curve mode: the new read would share the rate at n_reads + 1
        _rs_land = rs_at(n_reads + 1) if rs_mode() == "curve" else lane["r_s"]
        _land = (read_landing_s(n_reads, projections[FETCH]["added_read"], _rs_land)
                 if gpu_coupled() else None)
        action, reason = saturation_choice(n_reads, lane["q_g"], projections, _ssat, _land)
        sat_fields = {"sat_landing_s": _land,"sat_read_jobs": n_reads, "sat_knee": _kn, "sat_knee_src": _ksrc,
                      "sat_capacity_bps": _cap, "sat_storage_drain_s": _sdrain,
                      "sat_storage_thr_s": _sthr,
                      "sat_storage": _ssat,
                      "sat_gpu": lane["q_g"] >= _sat_int("QBENCH_SAT_GPU_TOKENS", 8192)}
    elif explore_due(lane["r_s_source"] == "static"):
        action, reason = FETCH, "explore_cold_lane"
    elif explore_due(_rg_probe_due(lane), 10, "g"):
        action, advantage, reason = DIRECT, 0.0, "explore_cold_gpu"
    if timed_out:
        reason = "klookup_timeout_" + reason
    cap = 0 if action == DIRECT else k - u
    note_fetch_decision(state.req.request_id, u, cap, now)
    if action == DIRECT:
        note_direct_decision(state.req.request_id, now)
    record(os.environ.get("QBENCH_CODEPLETE_LOG"), {
        "t": now, "request_id": state.req.request_id,
        "n": n, "u": u, "k": k, "bytes_per_token": bpt, "cap": cap,
        "action": action, "advantage_s": advantage, "reason": reason,
        "k_mode": "lookup" if k_source == "lookup" else "bound",
        "k_ratio": None, "k_samples": 0, "k_source": k_source,
        "lookup_wait_s": now - rec["t"], "lookup_steps": rec["steps"],
        "shared_inflight_chunks": _shared_chunks, "own_read_bytes": projections[FETCH]["added_read"],
        **sat_fields,
        **lane,
        "t_g_fetch": projections[FETCH]["t_g"],
        "t_s_fetch": projections[FETCH]["t_s"],
        "t_g_direct": projections[DIRECT]["t_g"],
        "t_s_direct": projections[DIRECT]["t_s"],
    })
    return cap


def _klookup_step(connector, state, n: int, u: int) -> int | None:
    """cap_for's klookup branch: probe, then decide once the answer is in.

    Returns None while discovery is pending (the hook then defers the
    request without running the native lookup), else the cap. A controller
    failure drops the registration and returns None, which leaves the
    request on the plain fetch arm (native lookup, no cap) -- never a
    wedged request.
    """
    if avgk_enabled():
        raise RuntimeError(
            "QBENCH_CODEPLETE_KLOOKUP=1 and QBENCH_CODEPLETE_AVGK=1 are "
            "mutually exclusive: one k-model per cell (ladder discipline)")
    rid = state.req.request_id
    now = time.monotonic()
    rec = _klookup["pending"].get(rid)
    if rec is None:
        rec = {"t": now, "steps": 0}
        _klookup["pending"][rid] = rec
        _klookup_sweep(now)
    rec["steps"] += 1
    chunk = state.config.kv_group_configs[0].tokens_per_chunk
    bound = max(u, (n - 1) // chunk * chunk)
    try:
        try:
            extent = klookup_discover(connector.manager, state, n, u)
        except LookupError:
            _klookup["pending"].pop(rid, None)
            return _klookup_decide(connector, state, n, u, bound,
                                   "bound_unsupported", rec, False)
        if extent is None:
            if now - rec["t"] <= klookup_deadline_s():
                return None                  # still discovering: defer
            _klookup["pending"].pop(rid, None)
            return _klookup_decide(connector, state, n, u, bound,
                                   "bound_fallback", rec, True)
        _klookup["pending"].pop(rid, None)
        if extent == 0:
            note_direct_decision(rid, now)   # v7.17: a miss is a DIRECT in progress too
            record(os.environ.get("QBENCH_CODEPLETE_LOG"), {
                "t": now, "request_id": rid, "n": n, "u": u, "k": u,
                "cap": 0, "action": DIRECT, "advantage_s": 0.0,
                "reason": "klookup_miss", "k_mode": "lookup",
                "k_ratio": None, "k_samples": 0, "k_source": "lookup",
                "lookup_wait_s": now - rec["t"], "lookup_steps": rec["steps"],
            })
            return 0
        return _klookup_decide(connector, state, n, u, u + extent,
                               "lookup", rec, False)
    except Exception:  # noqa: BLE001 - serving must never break on the controller
        _klookup["pending"].pop(rid, None)
        return None


# --- evidence ---------------------------------------------------------------
def record(path: str | None, payload: dict) -> None:
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")
    except Exception:  # noqa: BLE001 - evidence must never break serving
        pass


# --- entry point used by the connector --------------------------------------
def cap_for(connector, state) -> int | None:
    """Load cap for this request (0 = DIRECT), or None to leave it untouched.

    Called once per request, before the first tier lookup. The cap persists on
    the request state, so every later scheduler step reuses the same decision.
    """
    if not enabled():
        return None
    if getattr(state, "max_load_tokens", None) is not None:
        return None            # router already chose; never override it
    now = time.monotonic()
    n = state.req.num_prompt_tokens
    u = state.num_locally_computed_tokens
    if n <= 1 or u >= n:
        return None
    if klookup_enabled():
        # v7.5 klookup: probe storage without loading, decide on the answer
        # (see the klookup section). None = still discovering; the hook then
        # defers the request. With KLOOKUP unset the v7.3 body below is
        # reached unchanged.
        return _klookup_step(connector, state, n, u)
    chunk = state.config.kv_group_configs[0].tokens_per_chunk
    limit = max(u, (n - 1) // chunk * chunk)          # keep one token to compute
    bpt = bytes_per_token(connector.manager, state)
    view = view_for(connector.manager, connector._req_status,
                    state.req.request_id)
    lane = lane_from_view(view, now)
    k = limit            # default (design v5): full remaining-prompt bound
    k_mode, k_ratio, k_samples = "bound", None, 0
    if avgk_enabled():
        _harvest_avgk(view, now)
        k, rho, k_samples = avgk_k(n, u, chunk, limit)
        k_mode = "avgk"
        k_ratio = rho if rho is not None else _avgk_prior()
    projections = project(lane, n, u, k, bpt)
    action, advantage = choose(projections)
    reason = "co_depletion_tie" if _last_tie["tie"] else "co_depletion"
    if explore_due(lane["r_s_source"] == "static" or _avgk_starved(now)):
        action, reason = FETCH, "explore_cold_lane"
        if avgk_enabled() and k < limit:
            # A probe with k̂ < one chunk would load nothing and measure
            # nothing — and with ρ poisoned low the too-small override would
            # kill the only mechanism that can learn ρ (run2 absorbing state,
            # 2026-11-26 00:00Z). Exploration is the escape hatch, so it
            # probes with the FULL bound (v5 probe semantics): realized k of
            # the probe is an uncensored ρ sample whenever the prefix is
            # partially present.
            k = limit
            projections = project(lane, n, u, k, bpt)
            _, advantage = choose(projections)
    elif explore_due(_rg_probe_due(lane), 10, "g"):
        # v7.3: r_g is on the static prior while r_s is trusted online. The
        # prior understates a real engine ~7x, so the projections overprice
        # DIRECT and the controller over-fetches -- starving the very window
        # that would fix r_g (user bootstrap-loop theory, 2026-11-26). Pay one
        # DIRECT every 10th decision: the scheduler work events it generates
        # are exactly the note_gpu_work feed, so the probe is what breaks the
        # loop. Bounded <=10%, deterministic, self-disarming the moment r_g
        # goes online; never fires in avgk mode or without EMPIRICAL_LANES.
        action, advantage, reason = DIRECT, 0.0, "explore_cold_gpu"
    elif avgk_enabled() and k - u < chunk:
        # an avgk FETCH below one chunk of load would load nothing at all
        action, advantage, reason = DIRECT, 0.0, "avgk_too_small"
    cap = 0 if action == DIRECT else k - u
    note_fetch_decision(state.req.request_id, u, cap, now)
    if cap > 0 and avgk_enabled():
        _avgk["pending"][state.req.request_id] = {
            "t": now, "n": n, "cap": cap, "checked": False}
    record(os.environ.get("QBENCH_CODEPLETE_LOG"), {
        "t": now, "request_id": state.req.request_id,
        "n": n, "u": u, "k": k, "bytes_per_token": bpt, "cap": cap,
        "action": action, "advantage_s": advantage, "reason": reason,
        "k_mode": k_mode, "k_ratio": k_ratio, "k_samples": k_samples,
        **lane,
        "t_g_fetch": projections[FETCH]["t_g"],
        "t_s_fetch": projections[FETCH]["t_s"],
        "t_g_direct": projections[DIRECT]["t_g"],
        "t_s_direct": projections[DIRECT]["t_s"],
    })
    return cap
