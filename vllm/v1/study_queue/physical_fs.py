"""Observe the unmodified compiled batch read. v7.18 adds an OPTIONAL aggregate rate limit
(QBENCH_FS_TOTAL_LIMIT_BPS = one budget shared by reads and writes, or separate
QBENCH_FS_READ_LIMIT_BPS / QBENCH_FS_WRITE_LIMIT_BPS; all off by default) for the storage-speed
sweep; with it unset this file behaves exactly as v7.17 (one native call per job, no pacing)."""
import os
import threading
import time as _time
from vllm.v1.study_queue.trace import emit,phase

# --- online read-rate tracker (inert unless QBENCH_ONLINE_READ_RATE=1) ---
_rate_lock = threading.Lock()
_read_rate_ewma = None
_read_rate_samples = 0
_read_rate_last = None
_read_rate_events = []
_RATE_WINDOW_S = float(os.environ.get('QBENCH_RATE_WINDOW_S', '5.0'))
_online_flag = None


def _online_enabled():
    global _online_flag
    if _online_flag is None:
        _online_flag = os.environ.get('QBENCH_ONLINE_READ_RATE') == '1'
    return _online_flag


def _busy_enabled():
    # v7.7 (user 2026-11-26 18:38Z): the busy-time storage form is OFF unless
    # QBENCH_RS_BUSY=1. Storage is a PARALLEL lane: bytes per busy second
    # measures it at the current read concurrency (~1.4 GB/s for one GPFS
    # stream) instead of its aggregate drain capacity (6-8 GB/s), which drove
    # v7.6 to 88 % DIRECT (evidence/v4d2_codepl76_run1_rsbusy_aborted). With
    # it off, r_s is the v7.5 wall-clock completion throughput.
    return os.environ.get('QBENCH_RS_BUSY') == '1'


_busy_read_events = []   # (t_start, t_end, bytes) -- v7.6 busy-time form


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


def _track_read_rate_busy(num_bytes, duration, t):
    """v7.6 (QBENCH_DEPLETION_BUSY=1): storage-queue depletion per BUSY second.

    bytes completed in the window / length of the union of the completed
    reads' [start, end] intervals inside the window. Idle time (no read in
    flight) is excluded, so a lightly used storage lane reads its real drain
    capacity instead of its arrival rate. Out-of-band values are CLAMPED to
    [50 MB/s, 32 GB/s] (v7.5 discarded samples above 8 GB/s)."""
    global _read_rate_ewma, _read_rate_samples, _read_rate_last
    start = t - max(0.0, float(duration or 0.0))
    _busy_read_events.append((start, t, num_bytes))
    cutoff = t - _RATE_WINDOW_S
    while _busy_read_events and _busy_read_events[0][1] < cutoff:
        _busy_read_events.pop(0)
    busy = _union_length([(max(s, cutoff), e) for s, e, _ in _busy_read_events])
    if busy < 0.05:
        return
    rate = sum(b for _, _, b in _busy_read_events) / busy
    _read_rate_ewma = min(max(rate, 50e6), 32e9)
    _read_rate_samples += 1
    _read_rate_last = t


_inflight = [0]                 # reads currently inside native (v7.8)
_sat_events = []                # (t_end, bytes, inflight_at_end) -- saturated mode


def _sat_mode():
    return os.environ.get('QBENCH_RS_MODE') == 'saturated'


def _track_read_rate_saturated(num_bytes, t, inflight):
    """v7.8 (QBENCH_RS_MODE=saturated): record a storage-rate sample only
    from a window in which storage was loaded. Window = last 5 s of read
    completions; rate = bytes / wall span (v7.5 form, aggregate across
    concurrent reads); the sample counts only if every completion in the
    window (v7.9: >= 75 % of them) saw >= QBENCH_RS_SAT_MIN_INFLIGHT reads in flight (default 4).
    Light-load windows are ignored instead of read as a low capacity."""
    global _read_rate_ewma, _read_rate_samples, _read_rate_last
    need = int(os.environ.get('QBENCH_RS_SAT_MIN_INFLIGHT', '4'))
    _sat_events.append((t, num_bytes, inflight))
    cutoff = t - _RATE_WINDOW_S
    while _sat_events and _sat_events[0][0] < cutoff:
        _sat_events.pop(0)
    # v7.9: >= 75 % of the window's completions saw >= need reads in flight
    # (v7.8 required every one, which never happened at 15 clients)
    if len(_sat_events) < 3 or sum(c >= need for _, _, c in _sat_events) < 0.75 * len(_sat_events):
        return
    span = t - _sat_events[0][0]
    if span < 0.25:
        return
    rate = sum(b for _, b, _ in _sat_events) / span
    _read_rate_ewma = min(max(rate, 50e6), 32e9)
    _read_rate_samples += 1
    _read_rate_last = t


# --- v7.12 online bandwidth knee (QBENCH_RS_KNEE=1, user 2026-11-27 ~12:50Z) --
# A read never waits for a thread here (16 threads, <= ~6 in flight), so "storage
# saturated" means: one more read no longer adds aggregate throughput, it only
# slows the others. Per in-flight level k, keep an EWMA of single-read throughput
# (bytes / that read's own duration) from completions that saw k reads in flight.
# Aggregate(k) = k * stream(k). Knee = smallest k whose aggregate reaches
# QBENCH_RS_KNEE_FRAC (0.9) of the best level seen; capacity = that best aggregate.
_KNEE_ALPHA = 0.1
_knee_stream = {}               # k -> (ewma bytes/s per read, samples)


def _knee_enabled():
    return os.environ.get('QBENCH_RS_KNEE') == '1'


def _knee_note(num_bytes, duration, inflight):
    if duration <= 0 or num_bytes <= 0 or inflight is None or inflight < 1:
        return
    k = min(int(inflight), 16)
    rate = num_bytes / duration
    old = _knee_stream.get(k)
    _knee_stream[k] = (rate, 1) if old is None else (old[0] + _KNEE_ALPHA * (rate - old[0]), old[1] + 1)


def stream_rate(k):
    """v7.16: learned per-read bytes/s when k reads are in flight (EWMA over completions
    that saw k reads, >= 5 samples), else None. Needs QBENCH_RS_KNEE=1 (the tracker)."""
    with _rate_lock:
        v = _knee_stream.get(min(max(int(k), 1), 16))
    return float(v[0]) if v is not None and v[1] >= 5 else None


def knee_state():
    """(knee_reads, capacity_bytes_s, levels_used) or None while too few levels
    have >= 5 samples (the caller then uses its static defaults)."""
    with _rate_lock:
        levels = {k: v[0] * k for k, v in _knee_stream.items() if v[1] >= 5}
    if len(levels) < 3:
        return None
    best = max(levels.values())
    frac = float(os.environ.get('QBENCH_RS_KNEE_FRAC', '0.9'))
    knee = min(k for k, agg in levels.items() if agg >= frac * best)
    return knee, best, len(levels)


def track_read_rate(num_bytes, duration, now=None, inflight=None):
    """Device-level completion throughput: aggregate bytes completed per
    wall-second across all concurrent read jobs (sliding window). Drain-rate
    semantics; the previous per-job EWMA under-reported device throughput by
    the concurrency factor. `duration` retained for call compatibility."""
    global _read_rate_ewma, _read_rate_samples, _read_rate_last, _read_rate_events
    if not _online_enabled() or num_bytes <= 0:
        return
    t = now if now is not None else _time.monotonic()
    if _knee_enabled():
        with _rate_lock:
            _knee_note(num_bytes, duration, inflight)
    if _sat_mode():
        with _rate_lock:
            _track_read_rate_saturated(num_bytes, t, inflight if inflight is not None else 1)
        return
    if _busy_enabled():
        with _rate_lock:
            _track_read_rate_busy(num_bytes, duration, t)
        return
    with _rate_lock:
        _read_rate_events.append((t, num_bytes))
        cutoff = t - _RATE_WINDOW_S
        while _read_rate_events and _read_rate_events[0][0] < cutoff:
            _read_rate_events.pop(0)
        if not _read_rate_events:
            return
        span = t - _read_rate_events[0][0]
        if span < 0.25:
            return
        rate = sum(b for _, b in _read_rate_events) / span
        if not 50e6 <= rate <= 8e9:
            return
        _read_rate_ewma = rate
        _read_rate_samples += 1
        _read_rate_last = t


def read_rate_state():
    """(ewma_bytes_per_s, samples, last_sample_monotonic) or None."""
    with _rate_lock:
        if _read_rate_ewma is None:
            return None
        return _read_rate_ewma, _read_rate_samples, _read_rate_last

# --- v7.18 optional aggregate rate limit (storage-speed sweep) -------------------------------
# Real storage, real reads; only the total rate across all pool threads is capped. One job is one
# native call for the whole prompt, so a limited job is issued in slices and every slice first
# takes its bytes from a shared pacer: next_free = max(now, next_free) + bytes / rate; sleep until
# the slot starts. No credit accumulates while idle, so there are no bursts, and concurrent jobs
# interleave slice by slice (fair sharing). Unset or 0 = off.
class _Pacer:
    def __init__(self):
        self.lock = threading.Lock()
        self.next_free = 0.0
        self.granted = 0          # bytes granted since start
        self.slept = 0.0          # seconds slept since start

    def take(self, nbytes, rate, now_fn=_time.monotonic, sleep_fn=_time.sleep):
        with self.lock:
            now = now_fn()
            start = max(now, self.next_free)
            self.next_free = start + nbytes / rate
            self.granted += nbytes
            wait = start - now
            if wait > 0:
                self.slept += wait
        if wait > 0:
            sleep_fn(wait)
        return max(wait, 0.0)


_read_pacer = _Pacer()
_write_pacer = _Pacer()
_total_pacer = _Pacer()           # QBENCH_FS_TOTAL_LIMIT_BPS: ONE budget for reads and writes together


# v7.24 (2026-11-29, user: "storage speed that changes mid-run"): with QBENCH_FS_READ_LIMIT_FILE set,
# the READ limit is read from that file (bytes/s as a number; 0 = unlimited), re-read at most every
# QBENCH_FS_READ_LIMIT_FILE_POLL_S (0.5 s). A missing or unreadable file falls back to
# QBENCH_FS_READ_LIMIT_BPS. Each change is traced (fs_read_limit_changed). The new rate applies from the
# next slice of every paced read; a read that started unlimited stays unlimited until it ends.
# Unset = exactly v7.23 behaviour.
_UNSET = object()
_limit_file_state = {"t": -1e9, "v": None, "last": _UNSET}


def _read_limit_from_file():
    path = os.environ.get('QBENCH_FS_READ_LIMIT_FILE')
    if not path:
        return None
    try:
        poll = float(os.environ.get('QBENCH_FS_READ_LIMIT_FILE_POLL_S', '0.5'))
    except ValueError:
        poll = 0.5
    now = _time.monotonic()
    st = _limit_file_state
    if now - st["t"] < poll:
        return st["v"]
    st["t"] = now
    try:
        with open(path) as fh:
            v = float(fh.read().strip() or 'nan')
        if v != v:            # NaN (empty file) -> unreadable
            raise ValueError
        v = v if v > 0 else 0.0
    except FileNotFoundError:
        v = None              # no file -> the env limit
    except (OSError, ValueError):
        # present but unreadable (e.g. caught mid-rewrite): keep the last good value; with none yet,
        # fall back to the env limit. Writers should replace the file atomically (write + rename).
        v = st["v"]
    if st["last"] is _UNSET or v != st["last"]:
        try:
            emit('fs_read_limit_changed', limit_bps=v, source='file' if v is not None else 'env_fallback')
        except Exception:  # noqa: BLE001 - tracing must never break a read
            pass
        st["last"] = v
    st["v"] = v
    return v


def _read_limit():
    v = _read_limit_from_file()
    return v if v is not None else _limit_bps('QBENCH_FS_READ_LIMIT_BPS')


def _limit_for(kind):
    """(pacer, rate) for 'read' or 'write'. A total limit models one storage device of that
    capacity: reads and writes draw from the same budget, so they slow each other down.
    Otherwise the separate read / write limits apply. rate 0 = unlimited."""
    total = _limit_bps('QBENCH_FS_TOTAL_LIMIT_BPS')
    if total > 0:
        return _total_pacer, total
    if kind == 'read':
        return _read_pacer, _read_limit()
    return _write_pacer, _limit_bps('QBENCH_FS_WRITE_LIMIT_BPS')


def _limit_bps(name):
    try:
        v = float(os.environ.get(name, '0') or 0)
    except ValueError:
        return 0.0
    return v if v > 0 else 0.0


def _slice_blocks():
    try:
        return max(1, int(os.environ.get('QBENCH_FS_LIMIT_SLICE_BLOCKS', '8')))
    except ValueError:
        return 8


def _paced_native(native, pacer, rate, paths, view, offsets, block_size, o_direct, rate_fn=None):
    """Issue one job as rate-limited slices. Returns (last result, seconds waited). On a failing
    slice the exception's num_succeeded is made job-relative (the fs manager keeps that many blocks).
    v7.24: with rate_fn, the rate is re-read before every slice (a schedule change takes effect
    mid-read); a slice whose rate is 0 (unlimited) is issued without pacing."""
    step, done, waited, result = _slice_blocks(), 0, 0.0, None
    while done < len(paths):
        j = min(done + step, len(paths))
        if rate_fn is not None:
            rate = rate_fn()
        if rate > 0:
            waited += pacer.take((j - done) * block_size, rate)
        try:
            result = native(paths[done:j], view, offsets[done:j], block_size, o_direct)
        except BaseException as exc:
            try:
                exc.num_succeeded = done + int(getattr(exc, 'num_succeeded', 0) or 0)
            except Exception:  # noqa: BLE001 - never mask the I/O error
                pass
            raise
        done = j
    return result, waited


def observed_batch_read(native,paths,view,offsets,block_size,o_direct,*,request_id,job_id):
    if 'QBENCH_READ_BPS' in os.environ:
        raise RuntimeError('Simulated storage is prohibited in this runtime')
    if not o_direct:raise RuntimeError('Real-storage study requires O_DIRECT')
    if len(paths)!=len(offsets):raise ValueError('path/offset mismatch')
    phase(request_id,'fs_reading',job_id=job_id)
    emit('physical_fs_read_started',request_id=request_id,job_id=job_id,blocks=len(paths),logical_bytes=len(paths)*block_size)
    _t0 = _time.monotonic()
    with _rate_lock:
        _inflight[0] += 1
    _pacer, _lim = _limit_for('read'); _waited = 0.0
    try:
        if _lim > 0:
            result,_waited=_paced_native(native,_pacer,_lim,paths,view,offsets,block_size,o_direct,
                                         rate_fn=_read_limit if os.environ.get('QBENCH_FS_READ_LIMIT_FILE') and _pacer is _read_pacer else None)
        else:
            result=native(paths,view,offsets,block_size,o_direct)
    except BaseException as exc:
        with _rate_lock:
            _inflight[0] -= 1
        emit('physical_fs_read_failed',request_id=request_id,job_id=job_id,logical_bytes=len(paths)*block_size,blocks_succeeded=getattr(exc,'num_succeeded',0))
        raise
    with _rate_lock:
        _conc = _inflight[0]          # reads in flight at this completion, incl. this one
        _inflight[0] -= 1
    if _lim > 0:
        emit('physical_fs_read_complete',request_id=request_id,job_id=job_id,blocks=len(paths),logical_bytes=len(paths)*block_size,limit_bps=_lim,throttle_wait_s=round(_waited,4),inflight=_conc)
    else:
        emit('physical_fs_read_complete',request_id=request_id,job_id=job_id,blocks=len(paths),logical_bytes=len(paths)*block_size)
    track_read_rate(len(paths)*block_size, _time.monotonic()-_t0, inflight=_conc)
    return result


def observed_batch_write(native,paths,view,offsets,block_size,o_direct,*,job_id):
    """Observe actual native FS writes, not GPU-to-CPU staging; unthrottled unless
    QBENCH_FS_WRITE_LIMIT_BPS is set (v7.18, off by default)."""
    if 'QBENCH_READ_BPS' in os.environ:
        raise RuntimeError('Simulated storage is prohibited in this runtime')
    if not o_direct:raise RuntimeError('Real-storage study requires O_DIRECT')
    if len(paths)!=len(offsets):raise ValueError('path/offset mismatch')
    emit('physical_fs_write_started',job_id=job_id,blocks=len(paths),logical_bytes=len(paths)*block_size)
    _wpacer, _wlim = _limit_for('write'); _wwaited = 0.0
    try:
        if _wlim > 0:
            result,_wwaited=_paced_native(native,_wpacer,_wlim,paths,view,offsets,block_size,o_direct)
        else:
            result=native(paths,view,offsets,block_size,o_direct)
    except BaseException as exc:
        emit('physical_fs_write_failed',job_id=job_id,logical_bytes=len(paths)*block_size,error_type=type(exc).__name__,blocks_succeeded=getattr(exc,'num_succeeded',None))
        raise
    if _wlim > 0:
        emit('physical_fs_write_complete',job_id=job_id,blocks=len(paths),logical_bytes=len(paths)*block_size,limit_bps=_wlim,throttle_wait_s=round(_wwaited,4))
    else:
        emit('physical_fs_write_complete',job_id=job_id,blocks=len(paths),logical_bytes=len(paths)*block_size)
    return result
