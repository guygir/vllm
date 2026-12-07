"""Step 1.5 lane speed estimators, all in tokens per second (PLAN_step1p5_speeds.md §4). Pure logic, thread safe, no vLLM imports,
so the same code runs inside the engine (online) and on trace events (offline replay).

One LaneSpeed per lane ("gpu", "storage"). The engine feeds it four kinds of events:
  enter(rid, t, tokens_ahead, own_tokens)  the request joins the lane: GPU = it becomes ready for prefill; storage = its read is decided
  leave(rid, t)                            the request is done on the lane: GPU = prefill done; storage = its KV is in GPU memory
  depart(t, tokens)                        tokens left the lane at t: GPU = prompt tokens a finished step computed; storage = tokens read
  busy(t0, t1)                             the lane was busy over [t0, t1]: GPU = a step's dispatch -> output; storage = reads in flight > 0

Estimators (rate(now) returns (tokens_per_s, samples) or None while there is too little data):
  S1 queue time per token (meeting note 4): per request (tokens_ahead + own) / (t_leave - t_enter); mean over requests that left in the
     last window_s seconds.
  S2 departure counter (note 6): tokens that departed in dt-second bins during which the lane was busy the whole bin, divided by the
     busy time of those bins, over the last window_s seconds.
  S3 S1 corrected for overlap: per request, the tokens the lane actually processed during [t_enter, t_leave] (from the departure log)
     divided by (t_leave - t_enter). Under sharing, later arrivals are processed before an earlier request leaves; S1 does not see them
     and reads slow, S3 does.
"""
import bisect
import threading


class LaneSpeed:
    def __init__(self, window_s=30.0, dt=1.0, min_samples=3, keep_s=600.0):
        self.window_s, self.dt, self.min_samples, self.keep_s = float(window_s), float(dt), int(min_samples), float(keep_s)
        self._lock = threading.Lock()
        self._open = {}            # rid -> (t_enter, all_tokens)
        self._s1 = []              # (t_leave, speed)
        self._s3 = []              # (t_leave, speed)
        self._dep_t = []           # departure times (sorted on insert)
        self._dep_cum = []         # cumulative tokens at each departure
        self._busy = []            # (t0, t1), merged, sorted

    # ---- events ----
    def enter(self, rid, t, tokens_ahead, own_tokens):
        with self._lock:
            self._open[rid] = (float(t), max(0.0, float(tokens_ahead)) + max(0.0, float(own_tokens)))
            if len(self._open) > 4096:                      # requests that never left (failed loads): drop the old ones
                lo = float(t) - self.keep_s
                self._open = {r: v for r, v in self._open.items() if v[0] >= lo}

    def leave(self, rid, t):
        with self._lock:
            rec = self._open.pop(rid, None)
            if rec is None:
                return
            t0, all_tokens = rec
            dur = float(t) - t0
            if dur <= 0 or all_tokens <= 0:
                return
            self._s1.append((float(t), all_tokens / dur))
            done = self._cum_at(float(t)) - self._cum_at(t0)
            if done > 0:
                self._s3.append((float(t), done / dur))
            self._trim(float(t))

    def depart(self, t, tokens):
        if tokens <= 0:
            return
        with self._lock:
            t = float(t)
            i = bisect.bisect_right(self._dep_t, t)
            prev = self._dep_cum[i - 1] if i else 0.0
            self._dep_t.insert(i, t)
            self._dep_cum.insert(i, prev + float(tokens))
            for j in range(i + 1, len(self._dep_cum)):       # out-of-order arrival: shift the later cumulative values
                self._dep_cum[j] += float(tokens)

    def busy(self, t0, t1):
        if t1 <= t0:
            return
        with self._lock:
            self._busy.append((float(t0), float(t1)))
            self._busy.sort()
            merged = []
            for a, b in self._busy:
                if merged and a <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], b))
                else:
                    merged.append((a, b))
            self._busy = merged

    def forget(self, rid):
        with self._lock:
            self._open.pop(rid, None)

    # ---- estimators ----
    def s1(self, now):
        return self._mean_recent(self._s1, now)

    def s3(self, now):
        return self._mean_recent(self._s3, now)

    def s2(self, now):
        with self._lock:
            lo = float(now) - self.window_s
            t, tokens, busy_s, bins = lo, 0.0, 0.0, 0
            while t + self.dt <= now + 1e-9:
                if self._covered(t, t + self.dt):
                    tokens += self._cum_at(t + self.dt) - self._cum_at(t)
                    busy_s += self.dt
                    bins += 1
                t += self.dt
            if bins < self.min_samples or busy_s <= 0:
                return None
            return tokens / busy_s, bins

    def rate(self, kind, now):
        return {"s1": self.s1, "s2": self.s2, "s3": self.s3}[kind](now)

    def open_requests(self):
        with self._lock:
            return len(self._open)

    # ---- helpers (lock held) ----
    def _mean_recent(self, samples, now):
        with self._lock:
            lo = float(now) - self.window_s
            v = [s for t, s in samples if lo <= t <= now]
            if len(v) < self.min_samples:
                return None
            return sum(v) / len(v), len(v)

    def _cum_at(self, t):
        i = bisect.bisect_right(self._dep_t, t)
        return self._dep_cum[i - 1] if i else 0.0

    def _covered(self, a, b):
        i = bisect.bisect_right(self._busy, (a, float("inf"))) - 1
        return i >= 0 and self._busy[i][0] <= a and self._busy[i][1] >= b

    def _trim(self, now):
        lo = now - self.keep_s
        self._s1 = [x for x in self._s1 if x[0] >= lo]
        self._s3 = [x for x in self._s3 if x[0] >= lo]
        k = bisect.bisect_left(self._dep_t, lo)
        if k > 0:
            base = self._dep_cum[k - 1]
            self._dep_t = self._dep_t[k:]
            self._dep_cum = [c - base for c in self._dep_cum[k:]]
        self._busy = [(a, b) for a, b in self._busy if b >= lo]


def storage_aggregate(k, level_tokens_s, shape_fn, k_ref, mode="b"):
    """Total storage speed (tokens/s) with k reads in flight, from a measured lane level.
    mode "a": one total speed whatever k (a capped device): level.
    mode "b" (user's choice): keep the per-k shape (shape_fn(k) = total at k from the per-read table or the curve) scaled so that at
    the concurrency the level was measured at (k_ref, average reads in flight over the window) it equals the level."""
    if mode == "a" or shape_fn is None:
        return float(level_tokens_s)
    ref = float(shape_fn(max(1, int(round(k_ref)))))
    if ref <= 0:
        return float(level_tokens_s)
    return float(level_tokens_s) * float(shape_fn(max(1, int(k)))) / ref


# ---- the engine's storage lane (step 1.5, v7.26). Units: BYTES (bytes per token is known only to the controller). Fed by
# physical_fs (departures = bytes read per slice; busy = reads in flight > 0) and by the controller (enter at a FETCH decision,
# leave when the connector reports the request's KV in GPU memory). Inert unless QBENCH_RS_EST is set.
import os as _os
STORAGE = LaneSpeed(window_s=float(_os.environ.get("QBENCH_RS_EST_WINDOW_S", "30") or 30))


def storage_enabled():
    return _os.environ.get("QBENCH_RS_EST", "") in ("s1", "s2", "s3")
