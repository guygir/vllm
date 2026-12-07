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


def bpt_all_groups() -> bool:
    """v7.37 (QBENCH_BPT_ALL_GROUPS=1, sweep 5): size a fetch by what the load actually reads in EVERY KV group. Off (default):
    group 0's bytes per token, exactly as v7.36 (Llama: identical either way; Qwen: ~10% low, the GDN state; Gemma: ~35% low,
    the sliding-window groups)."""
    return os.environ.get("QBENCH_BPT_ALL_GROUPS") == "1"


def read_bytes_all_groups(manager, state, u: int, k: int) -> float | None:
    """Bytes a load of prompt tokens [u, k) reads from the storage tier, summed over the KV groups, with the connector's own
    per-group rule (GroupOffloadConfig.load_window_size_in_chunks): full attention loads every chunk, a sliding-window group
    at most its window, a Mamba/GDN state group one chunk. Each stored chunk of each group is one block_size_bytes file.
    None when the geometry is unavailable (the caller keeps group 0's figure)."""
    try:
        tiers = manager.secondary_tiers
        if not tiers or k <= u:
            return None
        blk = float(tiers[0].block_size_bytes)
        total = 0.0
        for g in state.config.kv_group_configs:
            tpc = int(g.tokens_per_chunk)
            if tpc <= 0:
                return None
            chunks = max(0, k // tpc - u // tpc)
            w = g.load_window_size_in_chunks(k)
            if w is not None:
                chunks = min(chunks, int(w))
            total += chunks * blk
        return total if total > 0 else None
    except Exception:  # noqa: BLE001 - geometry is advisory only
        return None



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


def decided_only() -> bool:
    """v7.25 fix (a) for the v7.24 rules (QBENCH_DECIDED_ONLY=1): a request whose storage answer is still
    pending has no lane yet and is left out of the GPU queue (q_g and gpu_work_list). The "sim" rule always
    does this. Off = exactly v7.24."""
    return os.environ.get("QBENCH_DECIDED_ONLY") == "1"


def _undecided(rid: str) -> bool:
    return rid not in _fetch_reg and rid not in _direct_reg

def prefill_queue_tokens(view: dict) -> tuple[int, int]:
    """(q_g, q_g_raw). q_g_raw is the v7.3 snapshot sum; q_g charges an
    in-flight FETCH request only its computable tail."""
    raw = int(view["compute_tokens"])
    if not busy_enabled():
        return raw, raw
    q = 0
    skip = decided_only()
    for r in view.get("compute_requests", []):
        if skip and _undecided(r["request_id"]):
            continue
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


def _window_groups(state) -> list:
    """v7.28: indices of KV groups whose hit needs a stored state/window at the hit boundary (sliding-window and
    mamba/GDN groups: sliding_window_size_in_chunks is not None). Empty for plain full-attention models (Llama)."""
    try:
        return [i for i, c in enumerate(state.config.kv_group_configs)
                if getattr(c, "sliding_window_size_in_chunks", None) is not None]
    except Exception:  # noqa: BLE001
        return []


def klookup_discover(manager, state, n: int, u: int) -> int | None:
    """Storage-fetchable extent beyond u, in tokens; None while pending.

    Mirrors the v2 routing discovery walk (scheduler.py _routing_lookup):
    complete chunks only, one prompt token kept to compute, scan stops at
    the first MISS but continues past RETRY so every chunk's metadata probe
    is queued in the same step. Raises LookupError when the request is
    outside the supported geometry (the caller falls back to the bound).
    v7.28 (Qwen3.8 hybrid): several KV groups. The full-attention groups are walked chunk by chunk as before; then
    the hit is cut back to the furthest chunk boundary at which every window/state group (GDN state) is stored,
    because such a group can only resume from a state stored exactly at the boundary (vLLM stores it at prompt
    ends, rounded down to the chunk).
    """
    if not hasattr(manager, "inspect_lookup"):
        raise LookupError("manager has no promotion-free probe")
    if len(manager.secondary_tiers) != 1:
        raise LookupError("klookup needs one storage tier")
    if getattr(state.req, "num_tokens", n) != n:
        raise LookupError("request already carries output tokens")
    cfgs = state.config.kv_group_configs
    window = _window_groups(state)
    full = [i for i in range(len(cfgs)) if i not in window]
    if not full or len({cfgs[i].tokens_per_chunk for i in range(len(cfgs))}) != 1:
        raise LookupError("klookup needs a full-attention group and one chunk size")
    if len(cfgs) > 1 and os.environ.get("QBENCH_KLOOKUP_MULTIGROUP", "1") == "0":
        raise LookupError("multi-group discovery switched off")
    chunk = cfgs[full[0]].tokens_per_chunk
    limit = max(u, n - 1)
    start, end = u // chunk, limit // chunk
    if (end - start) * chunk - u % chunk < chunk:
        return 0
    pending = False
    hits = 0
    shared = 0
    staged_ok = klookup_staged_enabled()
    inflight = getattr(manager, "_study_promo_waiters", None) if staged_ok else None
    keys0 = state.group_states[full[0]].offload_keys
    for idx in range(start, end):
        key = keys0[idx]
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
    boundary = start + hits
    if window and hits > 0:
        # v7.28: cut back to the furthest boundary where every window/state group has its chunk stored
        found = None
        for b in range(boundary, start, -1):
            if boundary - b > 64:
                break
            state_ok, wait = True, False
            for g in window:
                r = manager.inspect_lookup(state.group_states[g].offload_keys[b - 1], state.req_context)
                rn = r.result.name
                if rn == "MISS":
                    state_ok = False
                    break
                if rn in ("RETRY", "HIT_PENDING") and not (staged_ok and r.tier_idx is None):
                    wait = True
            if not state_ok:
                continue
            if wait:
                return None
            found = b
            break
        if found is None:
            boundary = start
        else:
            shared = min(shared, found - start)
            boundary = found
    _klookup["shared"][state.req.request_id] = shared
    k = max(u, boundary * chunk)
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
    """v7.16 decision rule selector: "finish_first" | "marginal" (v7.24) | "sim" (v7.25) | "" (earlier rules)."""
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
    if os.environ.get("QBENCH_RS_NEAREST") == "1":
        a = measured_aggregate_at(k)
        if a is not None:
            return min(max(a / k, _RS_MIN), _RS_MAX), "nearest"
    return rs_at(k) / min(k, max(rs_curve())), "curve"


def measured_aggregate_at(k: int) -> float | None:
    """v7.25 (QBENCH_RS_NEAREST=1): aggregate storage bytes/s at k reads for a level that has too few
    samples of its own, from the levels that do (>= 5 samples). Before v7.25 such a level used the
    pre-measured curve, taken WITHOUT a read cap, which is several times too optimistic at a slow cap
    until every level has filled. Physical bounds only, no constants:
      - the aggregate never exceeds the uncapped curve at k (the device without a cap);
      - below the lowest measured level the aggregate is at most what was measured there;
      - between measured levels it is interpolated; above the highest it follows the curve's shape
        scaled to the highest measured level.
    None when no level has samples yet (the caller then uses the curve)."""
    try:
        from vllm.v1.study_queue import physical_fs
        lv = physical_fs.stream_levels()
    except Exception:  # noqa: BLE001
        return None
    agg = {m: r * m for m, (r, n) in lv.items() if n >= 5 and r > 0}
    if not agg:
        return None
    k = max(1, int(k))
    curve = lambda m: rs_at(m)  # noqa: E731
    if k in agg:
        a = agg[k]
    else:
        lo = [m for m in agg if m < k]
        hi = [m for m in agg if m > k]
        if lo and hi:
            m0, m1 = max(lo), min(hi)
            a = agg[m0] + (agg[m1] - agg[m0]) * (k - m0) / (m1 - m0)
        elif hi:
            a = agg[min(hi)]
        else:
            m0 = max(lo)
            a = agg[m0] * curve(k) / curve(m0)
    return min(a, curve(k))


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
    skip = decided_only()
    for r in view.get("compute_requests", []):
        if skip and _undecided(r["request_id"]):
            continue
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



# --- v7.25 rule "sim" (QBENCH_RULE=sim): simulate both queues instead of closed-form estimates ---------
# Fixes (2026-11-30 list):
#  (a) a request whose storage answer is still pending has no lane yet: it is left out of the GPU queue
#      (v7.24 counted its whole prompt even when it later went to storage);
#  (d) storage = processor sharing over the reads in flight with their REMAINING bytes, at the aggregate
#      rate measured for each number of reads (the crowd shrinks as reads finish; v7.24 priced the whole
#      read at the crowd of the moment and charged whole-job bytes);
#  (e) GPU = the engine's own chunked-prefill scheduling: a token budget per step, at most the per-request
#      cap per request (lifted when only one request is left), FCFS. A recompute's own speed is bounded by
#      the cap, so its time depends on what is already running (v7.24: tokens / total rate);
#  (f) a fetched request's short leftover piece waits for a step with budget left, in order (v7.24:
#      processor-sharing share of the rate).
# Objective unchanged from v7.24: the sum of predicted prefill finish times of every request in the engine
# plus this one (= own time + delay added to the others). Lower wins; a tie goes to FETCH.
_SIM_MAX_STEPS = 20000      # loop guard only (a run never needs more than total tokens / budget steps)


def sim_storage(reads: list, agg_fn) -> dict:
    """Processor sharing: reads = [(key, remaining_bytes)]; agg_fn(m) = aggregate bytes/s with m reads.
    Returns {key: completion time (s from now)}."""
    rem = {k: float(b) for k, b in reads if b > 0}
    done = {k: 0.0 for k, b in reads if b <= 0}
    t = 0.0
    while rem:
        m = len(rem)
        per = max(float(agg_fn(m)), 1.0) / m
        k_min = min(rem, key=rem.get)
        dt = rem[k_min] / per
        t += dt
        for k in list(rem):
            rem[k] -= per * dt
            if rem[k] <= 1.0 or k == k_min:          # within a byte: done together
                done[k] = t
                del rem[k]
    return done


# --- v7.29 (PLAN_fetch_pricing.md O1, QBENCH_SIM_JOINERS=1) -------------------------------------------------------------
# Today's sim_storage shares the rate among the reads already listed and lets no read start later, so a fetch is priced as if
# no other fetch will follow it. Measured on fixed-cap traces: with the true speed and no later reads the read time is still
# 37-42% short; with the actual later reads it is within 0-10%. O1 adds the reads that will join: a stream of reads of the
# measured mean size at the measured start rate (both from the read starts of the last window, physical_fs.join_stats), in
# both branches. It also applies the read-thread limit: at most `threads` reads share the rate, the rest wait in order
# (QBENCH_FS_READ_THREADS, the engine's configured read threads; 0 = no limit). Entries are per request (a request's fs jobs
# are counted as one read), the order is the view's (submitted jobs, then pending), the own read and joiners go last.
_SIM_MAX_EVENTS = 20000        # compute guard only; a decision needs a few dozen events


def sim_storage_joined(reads: list, agg_fn, join_bps: float = 0.0, join_bytes: float = 0.0, threads: int = 0) -> dict:
    """Processor sharing with reads joining over time and a thread limit. reads = [(key, remaining_bytes)] in service order.
    Joiners: reads of join_bytes each, the first one join_bytes/join_bps seconds from now, then evenly at that interval.
    Returns {key: completion time (s from now)} for the listed keys only."""
    from collections import deque
    rem = {k: float(b) for k, b in reads if b > 0}
    done = {k: 0.0 for k, b in reads if b <= 0}
    tracked = set(rem)
    waiting = deque(k for k, _ in reads if k in rem)
    active = []
    cap_t = int(threads) if threads and threads > 0 else None
    # joiners are modelled only with the thread limit: storage serves at most `threads` reads, so the reads in service stay
    # bounded however fast reads are decided (without it, an overload would put thousands of joiners in service)
    gap = ((float(join_bytes) / float(join_bps)) if cap_t and join_bps and join_bps > 0 and join_bytes and join_bytes > 0
           else None)
    next_arr = gap if gap is not None else float("inf")
    t, j, ev = 0.0, 0, 0

    def fill():
        while waiting and (cap_t is None or len(active) < cap_t):
            active.append(waiting.popleft())
    fill()
    while tracked - done.keys() and ev < _SIM_MAX_EVENTS:
        ev += 1
        if not active:                          # nothing in service: jump to the next joiner (only joiners can be waiting)
            if next_arr == float("inf"):
                break
            t = next_arr
        m = len(active)
        per = max(float(agg_fn(m)), 1.0) / m if m else 0.0
        if m:
            k_min = min(active, key=rem.get)
            t_fin = t + rem[k_min] / per
        else:
            t_fin = float("inf")
        if next_arr < t_fin:
            for k in active:
                rem[k] -= per * (next_arr - t)
            t = next_arr
            key = f"__join{j}"; j += 1
            rem[key] = float(join_bytes); waiting.append(key)
            next_arr = t + gap
        else:
            for k in active:
                rem[k] -= per * (t_fin - t)
            t = t_fin
            for k in list(active):
                if rem[k] <= 1.0 or k == k_min:
                    active.remove(k); del rem[k]
                    if k in tracked:
                        done[k] = t
        fill()
    for k in tracked - done.keys():             # event guard hit: finish at the fluid bound
        done[k] = t + rem.get(k, 0.0) / max(float(agg_fn(1)), 1.0)
    return done


# --- v7.30 G3 (PLAN_fetch_pricing.md, QBENCH_SIM_GPU_JOINERS=1) ----------------------------------------------------------
# O1 (v7.29) forecasts the reads that will join a fetch, but the GPU side still saw no future work: a request decided after
# a FETCH can start on the GPU before that FETCH's tail is ready, and then runs ahead of it. So O1 alone priced future
# congestion on storage only, which tilts decisions toward DIRECT. G3 adds the GPU work that will arrive: jobs of the
# measured mean size (GPU tokens each recent decision added: n - u - cap, i.e. the whole prompt for DIRECT, the tail for
# FETCH) at the measured rate over the last window, ready on arrival, queued behind the jobs already there, in both branches.
_gpu_arrivals = []               # (t, tokens)


def note_gpu_arrival(now: float, tokens: int) -> None:
    _gpu_arrivals.append((float(now), max(0, int(tokens))))
    if len(_gpu_arrivals) > 4000:
        del _gpu_arrivals[:2000]


def gpu_join_stats(now: float, window_s: float, min_decisions: int = 3) -> tuple[float, float, int]:
    """(GPU tokens/s arriving, mean tokens per decision, decisions) over the last window_s seconds; zeros below min_decisions."""
    live = [tok for t, tok in _gpu_arrivals if now - window_s <= t <= now]
    if len(live) < min_decisions or window_s <= 0:
        return 0.0, 0.0, len(live)
    return sum(live) / window_s, sum(live) / len(live), len(live)


# --- v7.41 (QBENCH_SIM_STORAGE_SERVICE=serial; user 2026-12-06: "fix the storage model for the PR first") ------------------------
# With upstream PR 58404 (delta v7.40) a load job's files are split across all read threads and the dispatcher hands out the next
# job only after the current job's items are taken: storage serves ONE job at a time at the device's full speed, in an order that
# alternates first-come-first-served and shortest-job-first (QBENCH_FS_JOB_ORDER=pr), or plain FCFS (fcs). Processor sharing (every
# read slowing every other) no longer describes it. Here: a single server at rate agg_fn(1) (fc: the measured speed of one job alone;
# PV3: the busy-time speed). Reads already listed keep their order (the first is in service); the own read goes last; forecast reads
# (O1 joiners: join_bytes each, every join_bytes/join_bps s) arrive while the queue is busy and are TRACKED up to the horizon (the
# time the queue drains in that future), so the cost counts the delay a fetch imposes on reads that arrive behind it, which is the
# only storage-side delay a fetch causes under FCFS. Returns {key: completion time} for listed keys and "__j<i>" joiners.
_SIM_SERIAL_MAX_JOINERS = 200


def sim_storage_serial(reads: list, agg_fn, join_bps: float = 0.0, join_bytes: float = 0.0, order: str = "pr",
                       horizon: float = None) -> dict:
    rate = max(float(agg_fn(1)), 1.0)
    done = {k: 0.0 for k, b in reads if b <= 0}
    queue = [(k, float(b), 0.0, i) for i, (k, b) in enumerate(reads) if b > 0]      # (key, bytes, arrival, seq)
    gap = (float(join_bytes) / float(join_bps)) if join_bps and join_bps > 0 and join_bytes and join_bytes > 0 else None
    if horizon is None:
        horizon = sum(b for _, b, _, _ in queue) / rate
    arrivals = []
    if gap is not None:
        t, i = gap, 0
        while t <= horizon and i < _SIM_SERIAL_MAX_JOINERS:
            arrivals.append(("__j%d" % i, float(join_bytes), t, len(reads) + i)); t += gap; i += 1
    t, turn, first = 0.0, "fcfs", True
    waiting = list(queue)
    while waiting or arrivals:
        while arrivals and arrivals[0][2] <= t + 1e-12:
            waiting.append(arrivals.pop(0))
        if not waiting:
            t = arrivals[0][2]; continue
        if first or order != "pr" or turn == "fcfs":        # the first listed read is the one in service now
            nxt = min(waiting, key=lambda x: (x[2], x[3])) if not first else waiting[0]
        else:
            nxt = min(waiting, key=lambda x: (x[1], x[2], x[3]))
        waiting.remove(nxt)
        t += nxt[1] / rate
        done[nxt[0]] = t
        if not first:
            turn = "sjf" if turn == "fcfs" else "fcfs"
        first = False
    return done


def storage_serial_enabled() -> bool:
    return os.environ.get("QBENCH_SIM_STORAGE_SERVICE", "") == "serial"


# --- v7.42 (QBENCH_SIM_STORAGE_SERVICE=shared; review REVIEW_FINDINGS.md A1/A2/A4/A5, user 2026-12-06) -------------------------
# v7.41 served one job at a time. On P (16 read + 16 write threads, 1-block pacer slices) a second load job is taken at once by the
# idle write threads and shares the pacer with the first, so the job in service IS slowed by a later one. Measured on the live
# s5q_f100_bw01_b1 trace (1 GB/s read cap): "first s jobs share the device speed equally, the rest wait in order" fits landings
# best at s=2 overall (RMSE 0.254 vs 0.326 s at s=1), but the best s changes over the cell with the size of the job in service
# (re-review N1): a job of <= 16 blocks has one block per part, reserves all its pacer slots at start and is not slowed by a later
# job; a larger job comes back for slots and is. A model with that 16-block head start fitted the whole cell worse (RMSE 0.56-0.59
# vs 0.36-0.44 s), so it is not used.
# So s is not a constant: it is fitted online, every QBENCH_SIM_SHARE_REFIT_S (5 s), by replaying the last QBENCH_SIM_SHARE_WINDOW_S
# (120 s) of completed read jobs (start, end, bytes) under s = 1..4 at the measured device speed and keeping the s with the least
# RMSE of landing times; with fewer than QBENCH_SIM_SHARE_MIN_JOBS (15) jobs, s = QBENCH_SIM_SHARE_S_DEFAULT (2). QBENCH_SIM_SHARE_S
# pins it. The device speed R is bytes / busy time of the same jobs (the PV3 busy speed: unaffected by batching, A4); below 3 jobs
# the controller's own agg(1). Waiting jobs are served first-come-first-served (A3: the PR queue's turn is not observable).
# Same model for fc and PV3: both read the job record (the storage client's own job start/end), fed by physical_fs whenever this
# switch is on. No forecast joiners and no joiner cost (A2: the GPU side has no matching term; turned off, user 2026-12-06).
_SH_S_MAX = 4
_sh_open = {}                    # (rid, job_id) -> (t_start, bytes) of read jobs in flight
_sh_done = []                    # (t_start, t_end, bytes, rid) of completed read jobs, completion order
_sh_rid_done = {}                # rid -> [bytes completed, last completion]
_sh_fit = {"t": -1e9, "v": None}
import threading as _sh_threading
_sh_lock = _sh_threading.Lock()  # v7.42b (re-review N3): pool threads write the record, the scheduler thread reads snapshots


def _sh_snapshot() -> tuple:
    """(open jobs [((rid, job_id), (t_start, bytes))], done jobs list copy, per-rid done dict copy), taken under the lock."""
    with _sh_lock:
        return list(_sh_open.items()), list(_sh_done), dict(_sh_rid_done)


def storage_shared_enabled() -> bool:
    return os.environ.get("QBENCH_SIM_STORAGE_SERVICE", "") == "shared"


_sh_block_bytes = [None]          # v7.45: bytes per storage block, learned from read jobs (bytes / blocks)
_sh_writes = {}                   # v7.45: write job_id -> blocks, write jobs in flight


def shared_note_write(job_id, blocks: int, started: bool) -> None:
    with _sh_lock:
        if started:
            _sh_writes[job_id] = int(blocks)
            if len(_sh_writes) > 4000:
                for k in list(_sh_writes)[:2000]:
                    _sh_writes.pop(k, None)
        else:
            _sh_writes.pop(job_id, None)


def shared_derived_s(reads: list) -> tuple:
    """v7.45 (QBENCH_SIM_SHARE_S_MODE=threads; user 2026-12-08: no benchmark-specific pin). How many of the listed reads storage serves
    at once, from the pool's thread setup: PR 58404 gives a read job up to QBENCH_FS_READ_THREADS parts (one block each); read threads
    take reads first, idle write threads take reads too. So reads are in service, in order, while their parts fit the read threads plus
    the write threads not holding a write: need = min(read threads, blocks of the read). At least 1. Offline replay on four cluster traces:
    landing RMSE within 1% of a fixed s = 2. Returns (s, evidence)."""
    rt = int(os.environ.get("QBENCH_FS_READ_THREADS", "16") or 16)
    wt = int(os.environ.get("QBENCH_FS_WRITE_THREADS", "16") or 16)
    with _sh_lock:
        wbusy = min(wt, sum(min(wt, b) for b in _sh_writes.values()))
    bb = _sh_block_bytes[0]
    free = rt + wt - wbusy
    k, used = 0, 0
    for _, b in reads:
        if b <= 0:
            continue
        blocks = max(1, int(math.ceil(float(b) / bb))) if bb else rt
        need = min(rt, blocks)
        if k > 0 and used + need > free:
            break
        used += need; k += 1
    return max(1, k), {"sim_share_s_src": "threads", "sim_share_free_threads": free, "sim_share_write_threads_busy": wbusy}


def shared_note_job(rid: str, job_id, now: float, nbytes: float, started: bool, failed: bool = False, blocks: int = None) -> None:
    """physical_fs feed (v7.42): one read job of any request started / completed / failed."""
    key = (rid, job_id)
    if started and blocks:
        _sh_block_bytes[0] = float(nbytes) / max(1, int(blocks))
    with _sh_lock:
        if started:
            _sh_open[key] = (float(now), float(nbytes))
            if len(_sh_open) > 4000:
                for k in list(_sh_open)[:2000]:
                    _sh_open.pop(k, None)
            return
        s = _sh_open.pop(key, None)
        if s is None or failed:
            return
        _sh_done.append((s[0], float(now), float(nbytes), rid))
        r = _sh_rid_done.setdefault(rid, [0.0, 0.0])
        r[0] += float(nbytes); r[1] = max(r[1], float(now))
        if len(_sh_done) > 20000:
            del _sh_done[:10000]
        if len(_sh_rid_done) > 8000:
            for k in list(_sh_rid_done)[:4000]:
                _sh_rid_done.pop(k, None)


def _sh_replay(jobs: list, rate: float, s: int) -> list:
    """jobs = [(t_start, bytes)] sorted by start. First s in flight share `rate` equally, the rest wait FCFS.
    Returns the simulated completion time of each job, in input order."""
    rate = max(float(rate), 1.0)
    n = len(jobs); out = [None] * n; rem = {}; wait = []; t = 0.0; i = 0; guard = 0
    while (i < n or rem or wait) and guard < 100000:
        guard += 1
        if not rem and not wait:
            t = max(t, jobs[i][0])
        while i < n and jobs[i][0] <= t + 1e-12:
            wait.append(i); i += 1
        while wait and len(rem) < s:
            x = wait.pop(0); rem[x] = float(jobs[x][1])
        if not rem:
            continue
        k = len(rem); m = min(rem.values()); dt = m * k / rate
        if i < n and jobs[i][0] < t + dt:
            dt = jobs[i][0] - t
        for x in list(rem):
            rem[x] -= dt * rate / k
            if rem[x] <= 1.0:
                out[x] = t + dt; del rem[x]
        t += dt
    return out


def shared_params(now: float, fallback_rate: float) -> tuple:
    """(device bytes/s, s, evidence) for the shared model; refitted at most every QBENCH_SIM_SHARE_REFIT_S."""
    refit = float(os.environ.get("QBENCH_SIM_SHARE_REFIT_S", "5") or 5)
    if _sh_fit["v"] is not None and now - _sh_fit["t"] < refit:
        r, s, ev = _sh_fit["v"]
        return (r if r else max(float(fallback_rate), 1.0)), s, dict(ev, sim_share_rate_src=("busy" if r else "agg1"))
    w = float(os.environ.get("QBENCH_SIM_SHARE_WINDOW_S", "120") or 120)
    min_jobs = int(os.environ.get("QBENCH_SIM_SHARE_MIN_JOBS", "15") or 15)
    s_def = int(os.environ.get("QBENCH_SIM_SHARE_S_DEFAULT", "2") or 2)
    _, done_snap, _ = _sh_snapshot()
    live = sorted((a, b, y) for a, b, y, _ in done_snap if b >= now - w and b > a)
    r = None
    if len(live) >= 3:
        iv = sorted((a, b) for a, b, _ in live)
        busy = 0.0; cs, ce = iv[0]
        for a, b in iv[1:]:
            if a > ce:
                busy += ce - cs; cs, ce = a, b
            else:
                ce = max(ce, b)
        busy += ce - cs
        r = sum(y for _, _, y in live) / busy if busy > 0.05 else None
    pin = os.environ.get("QBENCH_SIM_SHARE_S", "")
    ev = {"sim_share_jobs": len(live)}
    if pin:
        s = max(1, int(pin)); ev["sim_share_s_src"] = "pinned"
    elif r and len(live) >= min_jobs:
        jobs = [(a, y) for a, _, y in live]
        rmse = {}
        for sv in range(1, _SH_S_MAX + 1):
            p = _sh_replay(jobs, r, sv)
            e = [(p[i] - live[i][1]) for i in range(len(live)) if p[i] is not None]
            rmse[sv] = (sum(x * x for x in e) / len(e)) ** 0.5 if e else float("inf")
        # v7.42b (re-review N2): another s replaces the default only if it beats it clearly (RMSE lower by >= 5% and >= 10 ms);
        # a window with no overlapping jobs replays identically under every s and must not fall back to s=1 (the v7.41 model)
        d = max(1, min(_SH_S_MAX, s_def)); best = min(rmse, key=lambda k: (rmse[k], k))
        if best != d and rmse[best] <= 0.95 * rmse[d] and rmse[d] - rmse[best] >= 0.010:
            s = best; src = "fit"
        else:
            s = d; src = "fit" if best == d else "uninformative"
        ev.update(sim_share_s_src=src, sim_share_rmse={k: round(v, 4) for k, v in rmse.items()})
    else:
        s = max(1, s_def); ev["sim_share_s_src"] = "default"
    _sh_fit.update(t=now, v=(r, s, ev))
    return (r if r else max(float(fallback_rate), 1.0)), s, dict(ev, sim_share_rate_src=("busy" if r else "agg1"))


_SH_MAX_JOINERS = 200


def sim_storage_shared(reads: list, rate: float, s: int, join_bps: float = 0.0, join_bytes: float = 0.0) -> dict:
    """reads = [(key, remaining bytes)] in service order (the first s are in service now). Forecast reads (O1 joiners: join_bytes
    each, every join_bytes/join_bps s) queue behind them and share the device once they reach service, so they can slow the listed
    reads (as G3's forecast GPU work slows listed prefills); their own landing times are NOT returned or charged (review A2).
    Returns {key: completion time from now} for the listed keys."""
    rate = max(float(rate), 1.0); s = max(1, int(s))
    keys = [k for k, b in reads if b > 0]
    jobs = [(0.0, float(b)) for _, b in reads if b > 0]
    out = {k: 0.0 for k, b in reads if b <= 0}
    if join_bps and join_bps > 0 and join_bytes and join_bytes > 0 and jobs:
        gap = float(join_bytes) / float(join_bps)
        h = 2.0 * sum(b for _, b in jobs) / rate + gap         # listed reads are done well before this, joiners or not
        t, i = gap, 0
        while t <= h and i < _SH_MAX_JOINERS:
            jobs.append((t, float(join_bytes))); t += gap; i += 1
    for k, t in zip(keys, _sh_replay(jobs, rate, s)):
        out[k] = t
    return out


def shared_open_order(now: float, snap: tuple = None) -> list:
    """Requests with read jobs in flight, oldest job start first (the jobs in service come first)."""
    first = {}
    open_snap = _sh_snapshot()[0] if snap is None else snap[0]
    for (rid, _), (t0, _) in open_snap:
        first[rid] = min(first.get(rid, t0), t0)
    return sorted(first, key=first.get)


def shared_open_progress(now: float, rate: float, s: int, snap: tuple = None) -> dict:
    """rid -> bytes of its in-flight jobs already served by now: replay of the open jobs and the jobs completed since the oldest
    open start, under the same model, with the completed jobs leaving at their measured completion."""
    open_snap, done_snap, _ = _sh_snapshot() if snap is None else snap
    if not open_snap:
        return {}
    opens = sorted(((t0, y, rid) for (rid, _), (t0, y) in open_snap))
    t_lo = opens[0][0]
    done = [(a, b, y) for a, b, y, _ in done_snap[-200:] if b > t_lo]
    ev = sorted([(a, 1, ("d", i)) for i, (a, _, _) in enumerate(done)] + [(b, -1, ("d", i)) for i, (_, b, _) in enumerate(done)] +
                [(t0, 1, ("o", i)) for i, (t0, _, _) in enumerate(opens)] + [(now, 0, None)])
    rate = max(float(rate), 1.0); s = max(1, int(s))
    in_flight = []; served = [0.0] * len(opens); last = None
    for t, d, key in ev:
        if t > now:
            break
        if last is not None and in_flight:
            svc = in_flight[:s]; per = rate / len(svc)
            for kind, i in svc:
                if kind == "o":
                    served[i] += per * (t - last)
        last = t
        if d == 1:
            in_flight.append(key); in_flight.sort(key=lambda k: (done[k[1]][0] if k[0] == "d" else opens[k[1]][0]))
        elif d == -1 and key in in_flight:
            in_flight.remove(key)
    out = {}
    for i, (_, y, rid) in enumerate(opens):
        out[rid] = out.get(rid, 0.0) + min(y, served[i])
    return out


def pv_storage_queue_shared(now: float, rate: float, s: int, snap: tuple = None) -> list:
    """v7.42 PV3: [(rid, remaining bytes)], requests with jobs in flight first (oldest job first), then the others by decision.
    A request stays until its decided bytes are read: it is dropped only with no job in flight and >= 90% of its bytes completed,
    or no job in flight for 2 s after its last completion (review A5: a request between two jobs is not done)."""
    snap = _sh_snapshot() if snap is None else snap
    prog = shared_open_progress(now, rate, s, snap)
    open_rids = set(rid for (rid, _), _ in snap[0])
    order = shared_open_order(now, snap)
    out = []
    for rid, (t0, b) in sorted(list(_pv_store.items()), key=lambda kv: kv[1][0]):
        dn, last = snap[2].get(rid, (0.0, 0.0))
        if rid not in open_rids and dn > 0 and (dn >= 0.9 * b or now - last > 2.0):
            continue
        out.append((rid, max(0.0, b - dn - prog.get(rid, 0.0))))
    pos = {rid: i for i, rid in enumerate(order)}
    out.sort(key=lambda x: (0, pos[x[0]]) if x[0] in pos else (1, 0))
    return out


def sim_gpu_joined(jobs: list, budget: int, cap: int, r_g: float, join_tps: float = 0.0, join_tokens: float = 0.0) -> dict:
    """sim_gpu plus GPU work that arrives later: jobs of join_tokens tokens, the first one join_tokens/join_tps seconds from
    now, then evenly, each ready on arrival and queued after everything already listed. Arrivals stop once every listed job
    is done. Returns finish times of the listed jobs only (no arrivals: exactly sim_gpu)."""
    if not join_tps or join_tps <= 0 or not join_tokens or join_tokens < 1:
        return sim_gpu(jobs, budget, cap, r_g)
    gap = float(join_tokens) / float(join_tps)
    rem = {k: int(n) for k, n, _ in jobs}
    ready = {k: float(r) for k, _, r in jobs}
    order = [k for k, _, _ in jobs]
    listed = set(order)
    fin = {k: 0.0 for k in order if rem[k] <= 0}
    live = [k for k in order if rem[k] > 0]
    t, steps, j, next_arr = 0.0, 0, 0, gap
    rg = max(float(r_g), 1.0)
    budget = max(1, int(budget))
    while any(k in listed for k in live) and steps < _SIM_MAX_STEPS:
        while next_arr <= t + 1e-12:              # arrivals so far join the queue, in order
            key = f"__gjoin{j}"; j += 1
            rem[key] = max(1, int(round(join_tokens))); ready[key] = next_arr; live.append(key)
            next_arr += gap
        steps += 1
        elig = [k for k in live if ready[k] <= t + 1e-12]
        if not elig:
            t = min(min(ready[k] for k in live), next_arr)
            continue
        per_cap = cap if (cap and cap > 0 and len(live) > 1) else budget
        left, used, ended = budget, 0, []
        for k in elig:
            if left <= 0:
                break
            g = min(rem[k], per_cap, left)
            rem[k] -= g; left -= g; used += g
            if rem[k] <= 0:
                ended.append(k)
        t += used / rg
        for k in ended:
            if k in listed:
                fin[k] = t
            live.remove(k)
    for k in live:
        if k in listed:
            fin[k] = t + rem[k] / rg
    return fin


# --- v7.31 G1 + G2 (PLAN_fetch_pricing.md) --------------------------------------------------------------------------------
# G1 (QBENCH_SIM_GPU_STEPFIT=1): a step lasts t0 + tokens * per_token, both fitted online (lane_costs.step_fit), instead of
#   tokens / r_g with no per-step cost. Falls back to r_g and t0 = 0 while there are too few steps.
# G2 (QBENCH_SIM_HANDOFF=1): a fetched request's KV reaches the GPU some scheduler steps after its read is done (handed over
#   at step boundaries). The number of steps is measured online (median over fetches of the last window, between the
#   connector reporting KV in CPU and the KV-in-GPU acknowledgement); in the simulation a fetched tail can start only after
#   that many simulated steps have ended after its read lands.
_handoff_open = {}               # rid -> step count at KV in CPU
_handoffs = []                   # (t, steps)


def note_handoff_start(rid: str) -> None:
    if rid in _handoff_open:
        return
    try:
        from vllm.v1.study_queue import lane_costs
        _handoff_open[rid] = lane_costs.step_count()
    except Exception:  # noqa: BLE001
        pass
    if len(_handoff_open) > 8000:
        for k in list(_handoff_open)[:4000]:
            _handoff_open.pop(k, None)


def note_handoff_end(rid: str, now: float) -> None:
    s0 = _handoff_open.pop(rid, None)
    if s0 is None:
        return
    try:
        from vllm.v1.study_queue import lane_costs
        _handoffs.append((float(now), max(0, lane_costs.step_count() - s0)))
    except Exception:  # noqa: BLE001
        return
    if len(_handoffs) > 4000:
        del _handoffs[:2000]


def handoff_steps(now: float, window_s: float, min_samples: int = 3):
    """Median steps from KV in CPU to KV in GPU over the last window_s seconds; None below min_samples."""
    v = sorted(n for t, n in _handoffs if now - window_s <= t <= now)
    if len(v) < min_samples:
        return None
    return v[len(v) // 2]


def sim_gpu_full(jobs: list, budget: int, cap: int, r_g: float, join_tps: float = 0.0, join_tokens: float = 0.0,
                 t0: float = 0.0, handoff: int = 0, handoff_keys=()) -> dict:
    """sim_gpu with: GPU work arriving later (G3), a per-step cost t0 (G1), and a handoff of `handoff` steps for the jobs in
    handoff_keys after they become ready (G2). With all three off it is exactly sim_gpu; with only arrivals, sim_gpu_joined."""
    if t0 <= 0 and (handoff <= 0 or not handoff_keys):
        return sim_gpu_joined(jobs, budget, cap, r_g, join_tps, join_tokens)
    gap = (float(join_tokens) / float(join_tps)) if join_tps and join_tps > 0 and join_tokens and join_tokens >= 1 else None
    rem = {k: int(n) for k, n, _ in jobs}
    ready = {k: float(r) for k, _, r in jobs}
    order = [k for k, _, _ in jobs]
    listed = set(order)
    hk = set(handoff_keys) & listed if handoff > 0 else set()
    armed = {}                                   # job -> steps done when it became ready
    fin = {k: 0.0 for k in order if rem[k] <= 0}
    live = [k for k in order if rem[k] > 0]
    t, steps, done_steps, j = 0.0, 0, 0, 0
    next_arr = gap if gap is not None else float("inf")
    rg = max(float(r_g), 1.0)
    budget = max(1, int(budget))
    idle_step = t0 if t0 > 0 else 0.005           # an empty engine still steps; a handoff then takes a few short steps
    while any(k in listed for k in live) and steps < _SIM_MAX_STEPS:
        while next_arr <= t + 1e-12:
            key = f"__gjoin{j}"; j += 1
            rem[key] = max(1, int(round(join_tokens))); ready[key] = next_arr; live.append(key)
            next_arr += gap
        steps += 1
        for k in live:
            if k in hk and k not in armed and ready[k] <= t + 1e-12:
                armed[k] = done_steps
        elig = [k for k in live if ready[k] <= t + 1e-12 and (k not in hk or done_steps - armed.get(k, done_steps) >= handoff)]
        if not elig:
            waiting_handoff = [k for k in live if k in armed and done_steps - armed[k] < handoff]
            if waiting_handoff:                  # only handoffs pending: the engine steps empty until they land
                t += idle_step; done_steps += 1
                continue
            t = min(min(ready[k] for k in live), next_arr)
            continue
        per_cap = cap if (cap and cap > 0 and len(live) > 1) else budget
        left, used, ended = budget, 0, []
        for k in elig:
            if left <= 0:
                break
            g = min(rem[k], per_cap, left)
            rem[k] -= g; left -= g; used += g
            if rem[k] <= 0:
                ended.append(k)
        t += t0 + used / rg
        done_steps += 1
        for k in ended:
            if k in listed:
                fin[k] = t
            live.remove(k)
    for k in live:
        if k in listed:
            fin[k] = t + rem[k] / rg
    return fin


# --- v7.32 PV: portable variant (QBENCH_PORTABLE=1; user 2026-12-01: "Yes, add it") --------------------------------------
# The same decision rule, fed ONLY by request-level events, no vLLM internals: the controller's own decisions, each request's
# read finishing (KV in CPU), and each request's prefill finishing (first token out). Not used: scheduler step hooks, the
# scheduler's queue snapshot, the engine's budget and per-request cap, the offload manager's read jobs, the KV handoff.
#   speeds  storage SP = bytes of requests whose read finished in the last window / union of their [decision, read done];
#           GPU     RP = tokens of requests whose prefill finished in the window / union of their [ready, prefill done]
#           (ready = the decision for DIRECT, read done for FETCH). Both are "per busy second", like r_g.
#   queues  the controller's own open requests; progress estimated by fluid sharing: remaining = size - speed x elapsed / open.
#   sims    storage: processor sharing at the flat speed SP (+ O1 joiners from fetch decisions, 16 threads);
#           GPU: fluid first-come-first-served at RP, no steps, no budget, no cap (+ G3 arrivals from decisions).
_pv_store = {}                   # rid -> (t_decision, bytes)
_pv_gpu = {}                     # rid -> [tokens, t_ready or None]
_pv_store_done = []              # (t_start, t_end, bytes)
_pv_gpu_done = []                # (t_start, t_end, tokens)
_pv_fetch_dec = []               # (t, bytes) of fetch decisions (O1 joiners, portable)


def pv_enabled() -> bool:
    return os.environ.get("QBENCH_PORTABLE") == "1"


def pv_note_decision(rid: str, now: float, action: str, gpu_tokens: int, read_bytes: float) -> None:
    if action == FETCH and read_bytes > 0:
        _pv_store[rid] = (float(now), float(read_bytes))
        _pv_gpu[rid] = [max(0, int(gpu_tokens)), None]
        _pv_fetch_dec.append((float(now), float(read_bytes)))
    else:
        _pv_gpu[rid] = [max(0, int(gpu_tokens)), float(now)]
    for lst in (_pv_fetch_dec, _pv_store_done, _pv_gpu_done):
        if len(lst) > 4000:
            del lst[:2000]
    if len(_pv_gpu) > 8000:
        for k in list(_pv_gpu)[:4000]:
            _pv_gpu.pop(k, None)
    if len(_pv_rd) > 8000:
        for k in list(_pv_rd)[:4000]:
            _pv_rd.pop(k, None)
    if len(_pv_store) > 8000:
        for k in list(_pv_store)[:4000]:
            _pv_store.pop(k, None)


_pv_rd = {}                      # v7.33 PV2: rid -> [bytes the storage client read, last read completion, read jobs open]


def pv2_enabled() -> bool:
    """v7.33 PV2 (QBENCH_PV_READ_END=client): the storage interval ends at the storage client's last read completion for the
    request, not when the engine picks the KV up from CPU memory (median 1.3 s later: scheduler polling)."""
    return pv_enabled() and os.environ.get("QBENCH_PV_READ_END", "cpu") == "client"


def pv_note_read_job(rid: str, now: float, nbytes: float, started: bool) -> None:
    """Storage-client event for one read job of a fetched request (started=True at its start, False at its completion)."""
    if not pv2_enabled() or rid not in _pv_store:
        return
    r = _pv_rd.setdefault(rid, [0.0, 0.0, 0])
    if started:
        r[2] += 1
    else:
        r[0] += float(nbytes); r[1] = max(r[1], float(now)); r[2] = max(0, r[2] - 1)


_pv_jobs_open = {}               # v7.34 PV3: (rid, job_id) -> (t_start, bytes) of storage-client read jobs running
_pv_jobs_done = []               # v7.34 PV3: (t_start, t_end, bytes) of completed read jobs


def pv3_enabled() -> bool:
    """v7.34 PV3 (QBENCH_PV_STORAGE_SPEED=busy): the portable storage speed is the storage client's own throughput while it is
    reading: bytes of completed read jobs / union of their [start, end], both clipped to the window. It reads the device's
    speed whether or not the controller keeps it busy; the request-interval form (v7.32) read the controller's own load."""
    return pv_enabled() and os.environ.get("QBENCH_PV_STORAGE_SPEED", "") == "busy"


def pv_note_read_job_io(rid: str, job_id, now: float, nbytes: float, started: bool) -> None:
    """Storage-client event for one read job (any request)."""
    if not pv3_enabled():
        return
    key = (rid, job_id)
    if started:
        _pv_jobs_open[key] = (float(now), float(nbytes))
        if len(_pv_jobs_open) > 4000:
            for k in list(_pv_jobs_open)[:2000]:
                _pv_jobs_open.pop(k, None)
    else:
        s = _pv_jobs_open.pop(key, None)
        if s is not None and now > s[0]:
            if pv_curve_enabled():   # v7.38: per-level stream speed, before this job joins _pv_jobs_done
                pv_curve_note(s[0], float(now), float(nbytes))
            _pv_jobs_done.append((s[0], float(now), float(nbytes)))
            if len(_pv_jobs_done) > 20000:
                del _pv_jobs_done[:10000]


# --- v7.38/v7.39 PV3-GK: portable storage speed by reads in flight (QBENCH_PV_STORAGE_CURVE=jobs; user 2026-12-06) -----------
# PV3 shares ONE measured storage speed equally among the open reads, so a new read is priced as taking bandwidth from the others.
# On storage where each read is one stream (vLLM 0.31: a request's load is one job on one thread, ~1.3-1.4 GB/s), a new read
# brings its own stream and the total grows with reads in flight. This builds the total-by-reads table from the storage client's
# read-job timestamps only (the jobs PV3 already records):
#   v7.39: the last QBENCH_PV_CURVE_WINDOW_S (default 120 s) of completed jobs, cut into 0.5 s bins; each job spreads its bytes
#   evenly over its [start, end]; per bin, over the time at least one job runs (busy): level k = round(job-seconds / busy),
#   total[k] = bytes / busy time summed over the bins at level k, used once a level has >= QBENCH_PV_CURVE_MIN_S (default 3) s. This measures the total directly.
#   (v7.38 averaged each job's own speed and multiplied by k: under the read pacer, jobs that start together get staggered slots,
#   so early per-job speeds overshoot and the total at 3 reads read 2.9 GB/s under a 1 GB/s cap for the first ~2 min.)
# Used only when the device serves reads in parallel: two reads together each keep >= 0.85 of one read's speed. Then the storage
# sim's total with m reads: total[m] at a measured level; linear between levels; below the lowest, m x per-read of the lowest;
# above the highest, m x per-read of the highest. Otherwise (a shared limit such as a read cap, or reads rarely overlapping), and
# with fewer than two levels: the flat v7.34 speed, exactly as PV3-G.
_PV_CURVE_PAR = 0.85           # v7.39: per-read speed at 2 reads >= 0.85 x at 1 read -> the device serves reads in parallel
_PV_CURVE_BIN = 0.5
_pv_lvl = {}                     # v7.38 (unused since v7.39; kept for record compatibility)


def pv_curve_enabled() -> bool:
    return pv3_enabled() and os.environ.get("QBENCH_PV_STORAGE_CURVE", "") == "jobs"


def pv_curve_note(s: float, e: float, nbytes: float) -> None:
    """v7.39: nothing to accumulate (the table is computed from _pv_jobs_done at decision time)."""
    return None


def pv_curve_totals(now: float, window_s: float = None, min_s: float = None) -> dict:
    """{k: total bytes/s with about k read jobs running} over the window, from completed jobs' timestamps (levels with >= min_s s)."""
    if window_s is None:
        window_s = float(os.environ.get("QBENCH_PV_CURVE_WINDOW_S", "120") or 120)
    if min_s is None:
        min_s = float(os.environ.get("QBENCH_PV_CURVE_MIN_S", "3") or 3)
    lo = now - window_s
    jobs = [(a, b, w / (b - a)) for a, b, w in _pv_jobs_done if b > lo and b > a]
    if not jobs:
        return {}
    t0 = max(lo, min(a for a, _, _ in jobs)); t1 = min(now, max(b for _, b, _ in jobs))
    nb = int((t1 - t0) / _PV_CURVE_BIN)
    if nb <= 0:
        return {}
    conc = [0.0] * nb; byt = [0.0] * nb; ivs = [[] for _ in range(nb)]
    for a, b, r in jobs:
        i0 = max(0, int((a - t0) / _PV_CURVE_BIN)); i1 = min(nb - 1, int((b - t0) / _PV_CURVE_BIN))
        for i in range(i0, i1 + 1):
            bs = t0 + i * _PV_CURVE_BIN; be = bs + _PV_CURVE_BIN
            x0, x1 = max(a, bs), min(b, be)
            if x1 > x0:
                conc[i] += x1 - x0; byt[i] += r * (x1 - x0); ivs[i].append((x0, x1))
    tim = {}; tot = {}
    for i in range(nb):
        busy = _union_len(ivs[i]) if ivs[i] else 0.0   # time in the bin with at least one job running
        if busy < 0.1 * _PV_CURVE_BIN:
            continue
        k = min(32, max(1, int(round(conc[i] / busy))))  # mean jobs in flight while busy
        tim[k] = tim.get(k, 0.0) + busy; tot[k] = tot.get(k, 0.0) + byt[i]
    return {k: tot[k] / tim[k] for k in tim if tim[k] >= min_s}


def pv_curve_agg(now: float = None, busy_bps: float = None):
    """(agg_fn(m) -> total bytes/s, info) when the device serves several reads at once, else (None, info) and the caller keeps the
    flat v7.34 speed. Separate streams = at 2 reads in flight each read keeps >= _PV_CURVE_PAR of its speed alone (busy_bps is
    recorded only). Under a shared limit such as a read cap the
    total over time does not grow with reads in flight, even though short moments with more reads run above it (the pacer's
    bursts: 1.3-1.5 GB/s at 2-3 reads under a 1 GB/s cap), so the curve is not used there."""
    import time as _tt
    lv = pv_curve_totals(_tt.monotonic() if now is None else now)
    info = {"pv_curve_levels": len(lv)}
    if len(lv) < 2:
        return None, info
    ks = sorted(lv)
    tot = dict(lv)
    per_lo, per_hi = tot[ks[0]] / ks[0], tot[ks[-1]] / ks[-1]
    # separate streams: two reads together each keep >= 0.85 of one read's speed (traces: capped 0.53-0.93, p90 <= 0.81; uncapped
    # Gemma 0.80-1.01, p10 0.88). Needs both levels 1 and 2.
    indep = 1 in tot and 2 in tot and (tot[2] / 2) >= _PV_CURVE_PAR * tot[1]
    info.update(pv_curve_indep=int(indep), pv_curve_kmax=ks[-1], pv_curve_tot_kmax=tot[ks[-1]], pv_curve_per1=per_lo)
    if not indep:
        return None, info

    def agg(m, _ks=ks, _tot=tot, _per_lo=per_lo, _per_hi=per_hi):
        m = max(1, int(m))
        if m in _tot:
            return _tot[m]
        if m < _ks[0]:
            return m * _per_lo
        if m > _ks[-1]:
            return m * _per_hi
        lo = max(k for k in _ks if k < m); hi = min(k for k in _ks if k > m)
        return _tot[lo] + (_tot[hi] - _tot[lo]) * (m - lo) / (hi - lo)
    return agg, info


def pv3g_mode() -> str:
    """v7.35 PV3-G (QBENCH_PV_GPU_SPEED): the portable GPU speed.
    "flow":    tokens of the prefills that finished in the window / the time at least one request was ready for the GPU or
               in it (every request's [ready, min(done, now)] clipped to the window, those still running included). What
               finishes is what was processed, so this reads the GPU's speed while it has work. Offline, honest inputs only:
               1.03-1.05x the engine's step speed (median; p10 0.89, p90 1.20) on four traces.
    "clipped": requests that finished in the window, each clipped to it, tokens pro rata: 0.86-0.98x (a little slow).
    "": v7.32, whole intervals of requests that finished: 0.78-0.95x."""
    return os.environ.get("QBENCH_PV_GPU_SPEED", "") if pv_enabled() else ""


def pv3g_enabled() -> bool:
    return pv3g_mode() in ("flow", "clipped")


def pv_flow_speed(done: list, open_ready: list, now: float, window_s: float, min_samples: int = 3):
    """Work finished in [now - window, now] / union of the clipped [ready, done or now] of every request present then."""
    lo = now - window_s
    work = sum(w for a, b, w in done if lo <= b <= now)
    n = sum(1 for a, b, w in done if lo <= b <= now)
    iv = [(max(a, lo), min(b, now)) for a, b, w in done if b >= lo and a <= now and b > a]
    iv += [(max(r, lo), now) for r in open_ready if r is not None and r < now]
    if n < min_samples:
        return None
    busy = _union_len(iv)
    return work / busy if busy > 0.05 else None


def pv_busy_speed(done: list, now: float, window_s: float, min_samples: int = 3):
    """Bytes of the jobs overlapping [now - window, now], each taken pro rata to its overlap, / union of the clipped intervals."""
    lo = now - window_s
    work, iv = 0.0, []
    for a, b, w in done:
        if b < lo or a > now or b <= a:
            continue
        a0, b0 = max(a, lo), min(b, now)
        work += w * (b0 - a0) / (b - a)
        iv.append((a0, b0))
    if len(iv) < min_samples:
        return None
    busy = _union_len(iv)
    return work / busy if busy > 0.05 else None


def pv_note_read_done(rid: str, now: float) -> None:
    s = _pv_store.pop(rid, None)
    rd = _pv_rd.pop(rid, None)
    if s is not None and pv2_enabled():
        # PV2: one sample per request that read anything itself; a request served wholly by another request's read gives none
        if rd is not None and rd[0] > 0 and rd[1] > s[0]:
            _pv_store_done.append((s[0], rd[1], rd[0]))
    elif s is not None and now > s[0]:
        _pv_store_done.append((s[0], float(now), s[1]))
    g = _pv_gpu.get(rid)
    if g is not None and g[1] is None:
        g[1] = float(now)


# --- v7.44 PV3-G step fit (QBENCH_PV_GPU_STEP=1; user 2026-12-08: per-step GPU model for PV3-G only) ------------------------------
# PV3-G's flow GPU speed (finished tokens / time a request was ready or running) read ~30% low under the PR (7.0k vs ~11k tok/s):
# idle-but-ready time and short tail jobs count as GPU time, so the more it fetched the slower the GPU looked. Here PV3-G fits
# step time = t0 + tokens / speed from what a per-request token stream shows: each step's output time and the tokens it carried
# (no dispatch times, no scheduler state); see pv_step_fit. A free least-squares fit was unstable when most steps are short tails
# (PV3-G b1: 30 s windows p10 4.8k tok/s), hence the two-stage form.
_pv_steps = []                     # (t_output, tokens)


def pv_step_enabled() -> bool:
    return pv_enabled() and os.environ.get("QBENCH_PV_GPU_STEP", "") == "1"


def pv_note_step(t_out: float, tokens: int) -> None:
    if tokens <= 0:
        return
    _pv_steps.append((float(t_out), int(tokens)))
    if len(_pv_steps) > 8000:
        del _pv_steps[:4000]


def _ls(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return None
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - b * mx, b


_pv_step_last = [None]             # last good (t0, tokens/s, pairs): kept while a window lacks enough large steps


def pv_step_fit(now: float, window_s: float = None, min_small: int = 5, min_big: int = 10):
    """(t0 s, tokens/s, pairs) or None. Two stages, from output times and token counts only:
    pairs = consecutive outputs whose gap is at most 50 ms + tokens/4000 (a gap longer than even a slow GPU needs held idle time);
    t0 = median gap of small steps (<= 128 tokens) minus their tokens at 11k tok/s (>= 0); speed = median tokens / (gap - t0) of
    large steps (>= 512 tokens). Window QBENCH_PV_STEP_WINDOW_S (120 s). Offline on four cells (30 s refits): median 10.6-11.2k,
    p10 9.6-10.3k tok/s, t0 0-4 ms (engine back-to-back fit 10.6-13k). Falls back to the last good fit."""
    w = float(window_s if window_s is not None else (os.environ.get("QBENCH_PV_STEP_WINDOW_S", "120") or 120))
    ev = [e for e in list(_pv_steps) if now - w <= e[0] <= now]
    small, big = [], []
    for a, b in zip(ev, ev[1:]):
        g = b[0] - a[0]
        if 0 < g <= 0.05 + b[1] / 4000.0:
            if b[1] <= 128:
                small.append((b[1], g))
            elif b[1] >= 512:
                big.append((b[1], g))
    if len(small) >= min_small and len(big) >= min_big:
        sg = sorted(g for _, g in small); sx = sorted(x for x, _ in small)
        t0 = max(0.0, sg[len(sg) // 2] - sx[len(sx) // 2] / 11000.0)
        r = sorted(x / (g - t0) for x, g in big if g > t0)
        if r:
            _pv_step_last[0] = (t0, r[len(r) // 2], len(big))
    return _pv_step_last[0]


def pv_note_prefill_done(rid: str, now: float) -> None:
    g = _pv_gpu.pop(rid, None)
    if g is not None and g[1] is not None and g[0] > 0 and now > g[1]:
        _pv_gpu_done.append((g[1], float(now), g[0]))


def _union_len(iv) -> float:
    tot, cs, ce = 0.0, None, None
    for a, b in sorted(iv):
        if ce is None or a > ce:
            if ce is not None:
                tot += ce - cs
            cs, ce = a, b
        else:
            ce = max(ce, b)
    return tot + (ce - cs if ce is not None else 0.0)


def pv_speed(done: list, now: float, window_s: float, min_samples: int = 3):
    """Work of the items that finished in the window / union of their intervals (None below min_samples)."""
    live = [d for d in done if now - window_s <= d[1] <= now]
    if len(live) < min_samples:
        return None
    busy = _union_len([(a, b) for a, b, _ in live])
    return sum(w for _, _, w in live) / busy if busy > 0.05 else None


def pv_storage_queue_serial(now: float, sp: float) -> list:
    """v7.41: [(rid, remaining bytes)] in decision order when storage serves one read at a time: the oldest open read has been in
    service since the later of its decision and the last read completion; the others have not started."""
    items = list(_pv_store.items())
    if pv2_enabled():
        items = [(rid, v) for rid, v in items if not (rid in _pv_rd and _pv_rd[rid][2] == 0 and _pv_rd[rid][0] > 0)]
    if not items:
        return []
    last_done = max((b for _, b, _ in _pv_jobs_done[-50:]), default=0.0)
    rid0, (t0, b0) = items[0]
    head = max(0.0, b0 - (sp or 0.0) * max(0.0, now - max(t0, last_done)))
    return [(rid0, head)] + [(rid, b) for rid, (t, b) in items[1:]]


def pv_storage_queue(now: float, sp: float, agg=None) -> list:
    """[(rid, remaining bytes)] of the open reads, progress by fluid sharing at sp (v7.38: at agg(m) when given)."""
    items = _pv_store.items()
    if pv2_enabled():   # v7.33 PV2: a request whose read jobs have all completed has left storage (waiting for pickup only)
        items = [(rid, v) for rid, v in items if not (rid in _pv_rd and _pv_rd[rid][2] == 0 and _pv_rd[rid][0] > 0)]
    items = list(items)
    m = max(1, len(items))
    tot = float(agg(m)) if agg is not None else (sp or 0.0)
    return [(rid, max(0.0, b - tot * max(0.0, now - t0) / m)) for rid, (t0, b) in items]


def pv_gpu_queue(now: float, rp: float) -> list:
    """[(rid, remaining tokens, waiting for its read)] in decision order; ready jobs progress by fluid sharing at rp."""
    ready = [rid for rid, g in _pv_gpu.items() if g[1] is not None]
    m = max(1, len(ready))
    out = []
    for rid, (tok, t_ready) in _pv_gpu.items():
        if t_ready is None:
            out.append((rid, tok, True))
        else:
            out.append((rid, int(max(0.0, tok - (rp or 0.0) * max(0.0, now - t_ready) / m)), False))
    return out


def pv_join_stats(now: float, window_s: float, min_samples: int = 3):
    live = [b for t, b in _pv_fetch_dec if now - window_s <= t <= now]
    if len(live) < min_samples:
        return 0.0, 0.0, len(live)
    return sum(live) / window_s, sum(live) / len(live), len(live)


def _join_inputs(now: float) -> tuple[float, float, int, int]:
    """(join bytes/s, bytes per joining read, requests seen, read threads) for O1; zeros when the switch is off."""
    if os.environ.get("QBENCH_SIM_JOINERS") != "1":
        return 0.0, 0.0, 0, 0
    try:
        threads = int(os.environ.get("QBENCH_FS_READ_THREADS", "0") or 0)
    except ValueError:
        threads = 0
    try:
        from vllm.v1.study_queue import physical_fs
        w = float(os.environ.get("QBENCH_SIM_JOIN_WINDOW_S", "30") or 30)
        bps, per_req, n = physical_fs.join_stats(now, w)
    except Exception:  # noqa: BLE001
        bps, per_req, n = 0.0, 0.0, 0
    return float(bps), float(per_req), int(n), threads


def sim_gpu(jobs: list, budget: int, cap: int, r_g: float) -> dict:
    """The engine's chunked prefill, step by step. jobs = [(key, tokens, ready_s)] in FCFS order.
    Each step: budget tokens; each ready job in order gets min(remaining, cap, budget left), the cap
    lifted when one job is left (as the engine does); step time = its tokens / r_g.
    Returns {key: finish time (s from now)}."""
    rem = {k: int(n) for k, n, _ in jobs}
    ready = {k: float(r) for k, _, r in jobs}
    order = [k for k, _, _ in jobs]
    fin = {k: 0.0 for k in order if rem[k] <= 0}
    live = [k for k in order if rem[k] > 0]
    t, steps = 0.0, 0
    rg = max(float(r_g), 1.0)
    budget = max(1, int(budget))
    while live and steps < _SIM_MAX_STEPS:
        steps += 1
        elig = [k for k in live if ready[k] <= t + 1e-12]
        if not elig:
            t = min(ready[k] for k in live)
            continue
        per_cap = cap if (cap and cap > 0 and len(live) > 1) else budget
        left, used, ended = budget, 0, []
        for k in elig:
            if left <= 0:
                break
            g = min(rem[k], per_cap, left)
            rem[k] -= g
            left -= g
            used += g
            if rem[k] <= 0:
                ended.append(k)
        t += used / rg
        for k in ended:
            fin[k] = t
            live.remove(k)
    for k in live:              # loop guard hit: finish at the fluid bound
        fin[k] = t + rem[k] / rg
    return fin


def _sim_limits() -> tuple[int, int, str]:
    """(budget, per-request cap, source) from the live engine; before its first step, the largest step
    seen and no cap."""
    try:
        from vllm.v1.study_queue import lane_costs
        lim = lane_costs.engine_limits()
    except Exception:  # noqa: BLE001
        lim = {}
    if lim.get("budget"):
        return int(lim["budget"]), int(lim.get("chunk_cap") or 0), "engine"
    try:
        from vllm.v1.study_queue import lane_costs
        with lane_costs._lock:
            big = max((e[2] for e in lane_costs._gpu_busy_events), default=0)
    except Exception:  # noqa: BLE001
        big = 0
    return max(1, int(big) or 8192), 0, "observed"


# --- v7.26 step 1.5: storage speed from the storage lane estimators (speed_est.STORAGE, bytes) ---------------------------
# QBENCH_RS_EST = s1 (queue time per byte of each fetched request, from its FETCH decision to its KV in GPU) | s2 (bytes read per busy
# second, 1 s bins) | "" (v7.25: per-read EWMA by reads in flight). QBENCH_RS_SHAPE = b (default, user 2026-12-01): keep the per-k shape
# of the v7.25 table, scaled so that at the reads in flight the level was measured at it equals the level | a: one flat total.
_rs_last = {}


def rs_est() -> str:
    return os.environ.get("QBENCH_RS_EST", "")


def storage_agg_fn(now: float):
    """Aggregate storage bytes/s as a function of reads in flight, and the evidence of where it came from."""
    def s0(m):
        return stream_rate_at(m)[0] * m
    est = rs_est()
    if est not in ("s1", "s2", "s3"):
        return s0, {"rs_est": "s0"}
    try:
        from vllm.v1.study_queue import speed_est, physical_fs
        r = speed_est.STORAGE.rate(est, now)
        kref = physical_fs.inflight_ref(now, speed_est.STORAGE.window_s)
    except Exception:  # noqa: BLE001
        r, kref = None, None
    if not r or r[0] <= 0:
        return s0, {"rs_est": est, "rs_level_src": "fallback_s0"}
    level = min(max(float(r[0]), _RS_MIN), _RS_MAX)
    shape = os.environ.get("QBENCH_RS_SHAPE", "b")
    ev = {"rs_est": est, "rs_shape": shape, "rs_level_bps": level, "rs_level_samples": r[1],
          "rs_kref": kref}
    if shape == "a" or not kref:
        return (lambda m: level), ev
    ref = s0(max(1, int(round(kref))))
    if ref <= 0:
        return (lambda m: level), ev
    return (lambda m: level * s0(m) / ref), ev


def note_storage_enter(rid: str, now: float, ahead_bytes: float, own_bytes: float) -> None:
    if rs_est() not in ("s1", "s2", "s3") or own_bytes <= 0:
        return
    try:
        from vllm.v1.study_queue import speed_est
        speed_est.STORAGE.enter(rid, now, ahead_bytes, own_bytes)
    except Exception:  # noqa: BLE001
        pass


def note_storage_done(rid: str, now: float) -> None:
    """Connector load-completion feed (trace.py observe_remote_kv_result): this request's KV is in GPU memory."""
    if rs_est() not in ("s1", "s2", "s3") or os.environ.get("QBENCH_RS_EST_END", "gpu") == "cpu":
        return                     # v7.27: with the cpu end point, physical_fs ends the request when its read completes
    try:
        from vllm.v1.study_queue import speed_est
        speed_est.STORAGE.leave(rid, now)
    except Exception:  # noqa: BLE001
        pass


def sim_decide(n: int, u: int, k: int, own_read_bytes: float, view: dict, r_g: float) -> dict:
    """Both actions simulated on the current engine state; returns the action and its evidence."""
    try:
        from vllm.v1.study_queue import physical_fs
        progress = physical_fs.read_progress
    except Exception:  # noqa: BLE001
        progress = lambda rid: 0  # noqa: E731
    # storage: remaining bytes per request with reads in flight
    per_req = {}
    for r in view.get("read_jobs", []):
        per_req[r["request_id"]] = per_req.get(r["request_id"], 0.0) + float(r["bytes"])
    u1_ev = {}
    if os.environ.get("QBENCH_SIM_UNPACED_PROGRESS") == "1":
        # v7.30 U1: an unpaced read (no cap) reports no progress; estimate it as elapsed x the per-read rate at the current crowd
        try:
            import time as _tu
            _now_u = _tu.monotonic()
            _per_read = stream_rate_at(max(1, len(per_req)))[0]
            _est = sum(physical_fs.unpaced_progress(r, _now_u, _per_read) for r in per_req)   # fails here if unavailable
            u1_ev = {"sim_unpaced_progress": 1, "sim_unpaced_rate_bps": _per_read, "sim_unpaced_est_bytes": _est}
            _paced = progress
            progress = lambda rid: max(float(_paced(rid) or 0), physical_fs.unpaced_progress(rid, _now_u, _per_read))  # noqa: E731
        except Exception:  # noqa: BLE001
            u1_ev = {"sim_unpaced_progress": 0}
    reads = [(rid, max(0.0, b - float(progress(rid) or 0))) for rid, b in per_req.items()]

    import time as _t
    agg, rs_ev = storage_agg_fn(_t.monotonic())
    pv_ev, pv_sp, pv_rp = {}, None, None
    if pv_enabled():
        _w_pv = float(os.environ.get("QBENCH_SIM_JOIN_WINDOW_S", "30") or 30)
        _now_pv = _t.monotonic()
        pv_sp = pv_speed(_pv_store_done, _now_pv, _w_pv)
        if pv3_enabled():   # v7.34 PV3: device-busy speed; falls back to the request-interval form until it has 3 jobs
            pv_sp = pv_busy_speed(_pv_jobs_done, _now_pv, _w_pv) or pv_sp
        pv_rp = pv_speed(_pv_gpu_done, _now_pv, _w_pv)
        if pv3g_mode() == "flow":       # v7.35 PV3-G: finished work / time any request was ready or running on the GPU
            pv_rp = pv_flow_speed(_pv_gpu_done, [g[1] for g in _pv_gpu.values()], _now_pv, _w_pv) or pv_rp
        elif pv3g_mode() == "clipped":  # v7.35 alternative: finished requests clipped to the window, tokens pro rata
            pv_rp = pv_busy_speed(_pv_gpu_done, _now_pv, _w_pv) or pv_rp
        _pvc_ev = {}
        if pv_sp:
            agg = (lambda m, _v=pv_sp: _v)              # flat: one measured storage speed, no per-read table
            if pv_curve_enabled():                       # v7.38: per-read speed by reads in flight, from job timestamps
                _c, _pvc_ev = pv_curve_agg(_now_pv, pv_sp)
                if _c is not None:
                    agg = _c
                _pvc_ev["pv_curve_used"] = int(_c is not None)
            if storage_shared_enabled():                 # v7.42: queue under the shared model (built below, after the fit)
                pass
            else:
                reads = pv_storage_queue_serial(_now_pv, pv_sp) if storage_serial_enabled() else pv_storage_queue(_now_pv, pv_sp, agg)
        pv_ev = {"pv": 1, "pv_sp_bps": pv_sp, "pv_rp_tps": pv_rp, "pv_open_reads": len(_pv_store), "pv_open_gpu": len(_pv_gpu),
                 **_pvc_ev}

    own = "__own__"
    x = max(0.0, float(own_read_bytes))
    j_bps, j_bytes, j_n, j_threads = _join_inputs(_t.monotonic())
    if pv_enabled() and os.environ.get("QBENCH_SIM_JOINERS") == "1":
        j_bps, j_bytes, j_n = pv_join_stats(_t.monotonic(), float(os.environ.get("QBENCH_SIM_JOIN_WINDOW_S", "30") or 30))
    if storage_shared_enabled():
        _now_sh = _t.monotonic()
        _rate, _s, _sh_ev = shared_params(_now_sh, float(agg(1)))
        _snap = _sh_snapshot()                           # v7.42b (N3): one consistent view of the job record per decision
        if pv_enabled():
            reads = pv_storage_queue_shared(_now_sh, _rate, _s, _snap)
        else:                                            # fc: the view's per-request remaining bytes, jobs in service first
            # v7.42b (re-review N4): without a cap the pacer reports no progress, so take the larger of the paced progress and
            # the shared model's estimate of the bytes already served to the request's in-flight jobs
            _sp = shared_open_progress(_now_sh, _rate, _s, _snap)
            # v7.42c (re-review b, point 3): the model's estimate only where the pacer reports no progress (uncapped reads);
            # a measured paced progress is never overridden
            reads = [(rid, (max(0.0, float(per_req.get(rid, b)) - _sp.get(rid, 0.0)) if b >= float(per_req.get(rid, b)) else b))
                     for rid, b in reads]
            _pos = {rid: i for i, rid in enumerate(shared_open_order(_now_sh, _snap))}
            reads = sorted(reads, key=lambda kv: (0, _pos[kv[0]]) if kv[0] in _pos else (1, 0))
        _jb, _jy = (j_bps, j_bytes) if os.environ.get("QBENCH_SIM_JOINERS") == "1" else (0.0, 0.0)
        if os.environ.get("QBENCH_SIM_SHARE_S_MODE", "") == "threads" and not os.environ.get("QBENCH_SIM_SHARE_S", ""):
            _s, _ds_ev = shared_derived_s(reads + [(own, x)])   # v7.45: s from the thread setup, per decision
            _sh_ev = dict(_sh_ev, **_ds_ev)
        land_base = sim_storage_shared(reads, _rate, _s, _jb, _jy)
        land_fetch = sim_storage_shared(reads + [(own, x)], _rate, _s, _jb, _jy) if x > 0 else dict(land_base, **{own: 0.0})
        join_ev = {"sim_storage_service": "shared", "sim_storage_order": "fcfs", "sim_share_rate_bps": _rate, "sim_share_s": _s,
                   "sim_share_in_service": min(_s, sum(1 for _, b in reads if b > 0)),
                   "sim_join_bps": _jb, "sim_join_bytes": _jy, "sim_join_reqs": j_n, "sim_joiner_cost": 0, **_sh_ev}
    elif storage_serial_enabled():
        _order = os.environ.get("QBENCH_SIM_STORAGE_ORDER", "pr") or "pr"
        _jb, _jy = (j_bps, j_bytes) if os.environ.get("QBENCH_SIM_JOINERS") == "1" else (0.0, 0.0)
        _rate1 = max(float(agg(1)), 1.0)
        _h = (sum(b for _, b in reads) + x) / _rate1          # same horizon in both futures: the fetch future's drain
        land_base = sim_storage_serial(reads, agg, _jb, _jy, _order, _h)
        land_fetch = sim_storage_serial(reads + [(own, x)], agg, _jb, _jy, _order, _h) if x > 0 else dict(land_base, **{own: 0.0})
        join_ev = {"sim_storage_service": "serial", "sim_storage_order": _order, "sim_serial_rate_bps": _rate1,
                   "sim_join_bps": _jb, "sim_join_bytes": _jy, "sim_join_reqs": j_n,
                   "sim_serial_joiners": sum(1 for k in land_fetch if str(k).startswith("__j"))}
    elif os.environ.get("QBENCH_SIM_JOINERS") == "1":
        land_base = sim_storage_joined(reads, agg, j_bps, j_bytes, j_threads)
        land_fetch = (sim_storage_joined(reads + [(own, x)], agg, j_bps, j_bytes, j_threads) if x > 0
                      else dict(land_base, **{own: 0.0}))
        own_nojoin = sim_storage(reads + [(own, x)], agg).get(own, 0.0) if x > 0 else 0.0
        join_ev = {"sim_joiners": 1, "sim_join_bps": j_bps, "sim_join_bytes": j_bytes, "sim_join_reqs": j_n,
                   "sim_threads": j_threads, "sim_own_land_s_nojoin": own_nojoin}
    else:
        land_base = sim_storage(reads, agg)
        land_fetch = sim_storage(reads + [(own, x)], agg) if x > 0 else dict(land_base, **{own: 0.0})
        join_ev = {}
    # GPU: decided requests only (a); fetched-not-landed -> tail ready when its reads land
    base = []
    for r in view.get("compute_requests", []):
        rid = r["request_id"]
        tokens = int(r["whole_unfinished_prefill_tokens"])
        if tokens <= 0:
            continue
        reg = _fetch_reg.get(rid)
        if reg is None and rid not in _direct_reg:
            continue                      # (a) no decision yet: in neither lane
        tail_wait = reg is not None and int(r["accepted_cached_tokens"]) < reg["u"] + reg["cap"]
        if tail_wait:
            tokens = min(tokens, max(0, int(r["prompt_tokens"]) - reg["u"] - reg["cap"]))
        base.append((rid, tokens, tail_wait))
    budget, cap, lim_src = _sim_limits()
    if pv_enabled() and pv_rp:
        base = [(rid, tok, wait) for rid, tok, wait in pv_gpu_queue(_t.monotonic(), pv_rp) if rid in _fetch_reg or rid in _direct_reg]
        budget, cap, lim_src = 10 ** 9, 0, "portable"       # fluid first come, first served: no steps, budget or cap

    def gpu_jobs(land):
        return [(rid, tok, land.get(rid, 0.0) if wait else 0.0) for rid, tok, wait in base if tok > 0]

    g3_ev = {}
    _w = float(os.environ.get("QBENCH_SIM_JOIN_WINDOW_S", "30") or 30)
    _now_g = _t.monotonic()
    g_tps, g_tok = 0.0, 0.0
    if os.environ.get("QBENCH_SIM_GPU_JOINERS") == "1":
        g_tps, g_tok, g_n = gpu_join_stats(_now_g, _w)
        g3_ev = {"sim_gpu_joiners": 1, "sim_gjoin_tps": g_tps, "sim_gjoin_tokens": g_tok, "sim_gjoin_n": g_n}
    t0_step, rg_sim = 0.0, r_g
    if os.environ.get("QBENCH_SIM_GPU_STEPFIT") == "1":
        try:
            from vllm.v1.study_queue import lane_costs as _lc
            fit = _lc.step_fit(_now_g, _w)
        except Exception:  # noqa: BLE001
            fit = None
        if fit:
            t0_step, rg_sim = fit[0], 1.0 / fit[1]
        g3_ev.update({"sim_stepfit": 1, "sim_step_t0": t0_step, "sim_step_rg": rg_sim, "sim_step_pairs": fit[2] if fit else 0})
    h_steps = 0
    if os.environ.get("QBENCH_SIM_HANDOFF") == "1":
        h = handoff_steps(_now_g, _w)
        h_steps = int(h) if h else 0
        g3_ev.update({"sim_handoff": 1, "sim_handoff_steps": h_steps})
    if pv_enabled():
        t0_step, h_steps = 0.0, 0                           # no step model and no handoff: those need vLLM internals
        if pv_rp:
            rg_sim = pv_rp
        if pv_step_enabled():                               # v7.44: step time from per-step output times and token counts
            _sf = pv_step_fit(_now_g)
            if _sf:
                t0_step, rg_sim = _sf[0], _sf[1]
            g3_ev.update({"pv_step": 1, "pv_step_t0": t0_step if _sf else None, "pv_step_tps": _sf[1] if _sf else None,
                          "pv_step_pairs": _sf[2] if _sf else 0, "pv_flow_tps": pv_rp})
    hk_f = {rid for rid, tok, wait in base if wait} | {own}
    hk_d = {rid for rid, tok, wait in base if wait}
    fin_f = sim_gpu_full(gpu_jobs(land_fetch) + [(own, max(1, n - k), land_fetch.get(own, 0.0))], budget, cap, rg_sim,
                         g_tps, g_tok, t0_step, h_steps, hk_f)
    fin_d = sim_gpu_full(gpu_jobs(land_base) + [(own, max(1, n - u), 0.0)], budget, cap, rg_sim,
                         g_tps, g_tok, t0_step, h_steps, hk_d)
    cost_f, cost_d = sum(fin_f.values()), sum(fin_d.values())
    if storage_serial_enabled():      # v7.41: reads forecast to arrive behind r are delayed by a fetch; count their landing times
        jf = sum(v for k, v in land_fetch.items() if str(k).startswith("__j"))
        jd = sum(v for k, v in land_base.items() if str(k).startswith("__j"))
        cost_f += jf; cost_d += jd
        join_ev.update(sim_serial_joiner_cost_fetch=jf, sim_serial_joiner_cost_direct=jd)
    # v7.36 (QBENCH_SIM_OBJECTIVE): what the two simulated futures are compared on. Same simulations either way.
    #   "" / "sum": least total prefill finish time of the listed requests (mean TTFT; the v7.25 rule)
    #   "balance": equal drain times (user, 2026-12-02): storage drain = last listed read lands, GPU drain = last listed
    #              prefill finishes; keep the future where the two are closest; equally close: the one that drains sooner
    #   "last": earliest last finish (makespan of the work listed now): keep the future whose later drain is earlier
    obj = os.environ.get("QBENCH_SIM_OBJECTIVE", "") or "sum"
    ts_f = max((v for k, v in land_fetch.items() if not str(k).startswith("__j")), default=0.0)
    ts_d = max((v for k, v in land_base.items() if not str(k).startswith("__j")), default=0.0)
    tg_f = max(fin_f.values(), default=0.0); tg_d = max(fin_d.values(), default=0.0)
    if obj == "balance_e" and not any(b > 0 for _, b in reads) and not base:
        action = DIRECT          # v7.46 (user 2026-12-08): both lanes empty -> recompute; otherwise as balance
    elif obj in ("balance", "balance_e"):
        gap_f, gap_d = abs(ts_f - tg_f), abs(ts_d - tg_d)
        if abs(gap_f - gap_d) <= 1e-6:     # equally balanced: the one that drains sooner
            action = DIRECT if max(ts_d, tg_d) < max(ts_f, tg_f) else FETCH
        else:
            action = DIRECT if gap_d < gap_f else FETCH
    elif obj == "last":
        action = DIRECT if max(ts_d, tg_d) < max(ts_f, tg_f) else FETCH
    else:
        action = DIRECT if cost_d < cost_f else FETCH
    return {"action": action, "sim_objective": obj,
            "sim_drain_s_fetch": ts_f, "sim_drain_g_fetch": tg_f, "sim_drain_s_direct": ts_d, "sim_drain_g_direct": tg_d,
            "sim_cost_fetch": cost_f, "sim_cost_direct": cost_d,
            "sim_own_fetch": fin_f[own], "sim_own_direct": fin_d[own],
            "sim_own_land_s": land_fetch.get(own, 0.0),
            "sim_gpu_jobs": len(base), "sim_reads": len(reads),
            "sim_budget": budget, "sim_cap": cap, "sim_limits_src": lim_src,
            "sim_ahead_bytes": sum(b for _, b in reads), **rs_ev, **join_ev, **u1_ev, **g3_ev, **pv_ev}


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
    _bpt_g0, _rb_all = bpt, None
    if bpt_all_groups() and k > u:
        _rb_all = read_bytes_all_groups(connector.manager, state, u, k)
        if _rb_all:
            bpt = _rb_all / float(k - u)       # v7.37: this request's real read bytes per token to load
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
    if rule() in ("finish_first", "marginal", "sim"):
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
        elif rule() == "sim":
            sm = sim_decide(n, u, k, projections[FETCH]["added_read"], view, lane["r_g"])
            action, reason = sm.pop("action"), "sim"
            advantage = sm["sim_cost_fetch"] - sm["sim_cost_direct"]
            ff.update(sm)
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
    if cap > 0 and _window_groups(state):
        # v7.28: vLLM's lookup subtracts one token from the hit limit before rounding it down to the chunk when the model
        # has window/state groups (Qwen3.8 GDN); a cap of exactly k - u would round to one chunk less, a boundary with no
        # stored state, and load nothing (smoke test 2026-12-01). One more token keeps the hit at k.
        cap = min(cap + 1, max(0, n - u))
    note_fetch_decision(state.req.request_id, u, cap, now)
    note_gpu_arrival(now, n - u - cap)                                     # v7.30 G3
    if pv_enabled():
        pv_note_decision(state.req.request_id, now, action, n - u - cap, (cap or 0) * bpt if action == FETCH else 0.0)   # v7.32 PV
    if action == DIRECT:
        note_direct_decision(state.req.request_id, now)
    elif rs_est():
        # v7.26: the request joins the storage lane; bytes ahead = remaining bytes of the reads in flight
        try:
            from vllm.v1.study_queue import physical_fs as _pfs
            _per = {}
            for _r in view.get("read_jobs", []):
                _per[_r["request_id"]] = _per.get(_r["request_id"], 0.0) + float(_r["bytes"])
            _ahead = sum(max(0.0, b - float(_pfs.read_progress(r) or 0)) for r, b in _per.items())
        except Exception:  # noqa: BLE001
            _ahead = 0.0
        note_storage_enter(state.req.request_id, now, _ahead, projections[FETCH]["added_read"])
    record(os.environ.get("QBENCH_CODEPLETE_LOG"), {
        "t": now, "request_id": state.req.request_id,
        "n": n, "u": u, "k": k, "bytes_per_token": bpt, "bpt_group0": _bpt_g0, "read_bytes_all_groups": _rb_all, "cap": cap,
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
            note_gpu_arrival(now, n - u)     # v7.30 G3
            if pv_enabled():
                pv_note_decision(rid, now, DIRECT, n - u, 0.0)   # v7.32 PV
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
