"""Conservative local backlog snapshots and fixed stream-rate estimates."""
from dataclasses import dataclass
import os
import math


@dataclass(frozen=True)
class StreamCalibration:
    calibration_id: str
    prefill_tokens_s: float
    read_bytes_s: float
    bytes_per_token: int
    chunk_tokens: int

    @classmethod
    def parse(cls, raw):
        if not isinstance(raw, dict) or set(raw) != set(cls.__dataclass_fields__):
            raise ValueError("Exact stream calibration fields required")
        x = cls(**raw)
        if not isinstance(x.calibration_id, str) or not x.calibration_id:
            raise ValueError("Calibration identity required")
        if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
               for v in (x.prefill_tokens_s, x.read_bytes_s)):
            raise ValueError("Positive finite measured stream rates required")
        if any(type(v) is not int or v <= 0
               for v in (x.bytes_per_token, x.chunk_tokens)):
            raise ValueError("Positive integer KV geometry required")
        return x


def snapshot(states, manager, target_id):
    """Read only; no polling, scheduling, reservation, or completion credits.

    Registry insertion order supplies FCFS admission order. Include all running
    prefills and earlier eligible waiters; exclude remote-KV blocked requests.
    Whole remaining prompt work stays charged until native output appears.
    """
    if target_id not in states:
        raise ValueError("Target is not admitted")
    earlier = True
    compute = []
    for rid, state in states.items():
        if rid == target_id:
            earlier = False
            continue
        req = state.req
        status = req.status.name
        if req.num_output_tokens > 0:
            continue
        if status not in ("RUNNING", "WAITING", "PREEMPTED"):
            continue
        if status != "RUNNING" and not earlier:
            continue
        # v7.28: several KV groups (hybrid models) -> the first full-attention group carries the hit length
        _g = next((i for i, c in enumerate(state.config.kv_group_configs)
                   if getattr(c, "sliding_window_size_in_chunks", None) is None), 0)
        chunk = state.config.kv_group_configs[_g].tokens_per_chunk
        cached = state.group_states[_g].num_hit_chunks * chunk
        if not 0 <= cached <= req.num_prompt_tokens:
            raise ValueError("Invalid accepted cache geometry")
        tokens = req.num_prompt_tokens - cached
        if tokens:
            compute.append({"request_id": rid, "status": status,
                            "prompt_tokens": req.num_prompt_tokens,
                            "accepted_cached_tokens": cached,
                            "whole_unfinished_prefill_tokens": tokens})
    reads = []
    for jid, meta in manager._jobs.items():
        job = meta.transfer_job
        if job.is_promotion:
            reads.append({"kind": "registered", "job_id": jid,
                          "request_id": job.req_context.req_id,
                          "bytes": len(job.keys) * manager.secondary_tiers[
                              meta.tier_idx].block_size_bytes})
    for tier, pending in manager._pending_load_submissions.items():
        for rid, entry in pending.items():
            reads.append({"kind": "pending", "request_id": rid,
                          "bytes": len(entry.keys) * manager.secondary_tiers[
                              tier].block_size_bytes})
    if any(r['request_id'] == target_id for r in reads):
        raise ValueError("Target payload read preceded routing decision")
    view = {"scope": "local_worker", "kind": "whole_unfinished_work_upper_bound",
            "compute_tokens": sum(r['whole_unfinished_prefill_tokens'] for r in compute),
            "read_bytes": sum(r['bytes'] for r in reads),
            "compute_requests": compute, "read_jobs": reads,
            "num_computed_tokens_credits_used": False,
            "decode_future_tokens_used": False}
    import time as _time
    from vllm.v1.study_queue import physical_fs as _pfs
    _st = _pfs.read_rate_state()
    if _st is not None:
        view["read_bytes_s_observed"] = _st[0]
        view["read_rate_samples"] = _st[1]
        view["read_rate_age_s"] = _time.monotonic() - _st[2]
    return view


def estimate(context, calibration, view, weight, now):
    from .routing_policy import RoutingEstimate
    n, u, k = context.prompt_tokens, context.local_tokens, context.candidate_tokens
    if not 0 <= u < k <= n or k % calibration.chunk_tokens:
        return None
    if any(type(view[x]) is not int or view[x] < 0
           for x in ('compute_tokens', 'read_bytes')):
        raise ValueError("Nonnegative integer backlog required")
    _cold_rs = os.environ.get('QBENCH_READ_RATE_COLD_BPS')
    rp = calibration.prefill_tokens_s
    rs = float(_cold_rs) if _cold_rs else calibration.read_bytes_s
    observed = view.get('read_bytes_s_observed')
    online = (observed is not None
              and view.get('read_rate_samples', 0) >= 20
              and 0 <= view.get('read_rate_age_s', 1e9) <= 120)
    if online:
        rs = min(max(observed, 50e6), 8e9)
    qp = view['compute_tokens'] / rp
    fetch_bytes = (k - u // calibration.chunk_tokens * calibration.chunk_tokens) * calibration.bytes_per_token
    read = (view['read_bytes'] + fetch_bytes) / rs
    direct_s = qp + (n - u) / rp
    fetch_s = read
    suffix_s = max(0., qp - read) + (n - k) / rp
    predictor_id = calibration.calibration_id + ('+online' if online else '')
    from vllm.v1.study_queue import lane_costs as _lane_costs
    if _lane_costs.enabled():
        _emp = _lane_costs.lane_state(now)
        if _emp is not None:
            if _emp['prefill_s_per_token'] is not None:
                direct_s = (n - u) * _emp['prefill_s_per_token']
                suffix_s = (n - k) * _emp['prefill_s_per_token']
                predictor_id += '+empD'
            if _emp['fetch_s_per_byte'] is not None:
                fetch_s = fetch_bytes * _emp['fetch_s_per_byte']
                predictor_id += '+empF'
    depletion_pair = None
    if os.environ.get('QBENCH_DEPLETION') == '1':
        rp_eff = rp
        _g = _lane_costs.gpu_rate_state(now)
        if _g is not None:
            rp_eff = min(max(_g[0], 0.2 * rp), 5.0 * rp)
        _arr = _lane_costs.arrival_state(now)
        lam_gpu = _arr[0] if _arr is not None else 0.0
        lam_read = _arr[1] if _arr is not None else 0.0
        _h = float(os.environ.get('QBENCH_DEPLETION_HORIZON_S', '30'))
        depletion_pair = (
            max((view['compute_tokens'] + (n-k) + lam_gpu * _h) / rp_eff,
                (view['read_bytes'] + fetch_bytes + lam_read * _h) / rs),
            max((view['compute_tokens'] + (n-u) + lam_gpu * _h) / rp_eff,
                view['read_bytes'] / rs + lam_read * _h / rs),
        )
        predictor_id += '+depl'
    social_direct = None
    if os.environ.get('QBENCH_SOCIAL_COST') == '1':
        # B-V1-SOCIAL: lambda frozen at prereg value 1.0, no tuning
        lam = 1.0
        q_prefill = len(view.get('compute_requests') or ())
        social_direct = direct_s * (1.0 + lam * q_prefill)
        predictor_id += '+social'
    return RoutingEstimate(
        context=context, predictor_id=predictor_id, created_at=now,
        direct_seconds=direct_s, fetch_seconds=fetch_s,
        suffix_seconds=suffix_s,
        saved_service_seconds=(k-u)/rp, uncertainty_seconds=0.,
        supported=True, weight=weight,
        balance_fetch_makespan_s=max((view['compute_tokens'] + (n-k))/rp,
                                     (view['read_bytes'] + fetch_bytes)/rs),
        balance_direct_makespan_s=max((view['compute_tokens'] + (n-u))/rp,
                                      view['read_bytes']/rs),
        depletion_fetch_s=depletion_pair[0] if depletion_pair else None,
        depletion_direct_s=depletion_pair[1] if depletion_pair else None,
        social_direct_s=social_direct)
