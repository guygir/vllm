"""Observe the unmodified compiled batch read. v7.18 adds an OPTIONAL aggregate rate limit
(QBENCH_FS_TOTAL_LIMIT_BPS = one budget shared by reads and writes, or separate
QBENCH_FS_READ_LIMIT_BPS / QBENCH_FS_WRITE_LIMIT_BPS; all off by default) for the storage-speed
sweep; with it unset this file behaves exactly as v7.17 (one native call per job, no pacing).
v7.40: a job may arrive as several parts on several pool threads (upstream PR 58404 batching); all
accounting stays per job -- see the v7.40 block above observed_batch_read."""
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


# --- v7.25 (QBENCH_RS_AVGCONC=1): file each read's rate under its AVERAGE concurrency ------------
# Before v7.25 a read was filed under the reads in flight when it ENDED (_conc). A read that ran alone
# for most of its life and ended in a crowd was filed as a crowded read (and the reverse). The time
# integral of reads-in-flight over the read's life, divided by its duration, is the concurrency the
# read actually experienced. Off = exactly v7.24.
_area = [0.0, None]             # [integral of reads-in-flight dt, time of last update]
_progress = {}                  # request_id -> bytes already read by its in-flight reads (paced reads)


def _avgconc_enabled():
    return os.environ.get('QBENCH_RS_AVGCONC') == '1'


def _area_tick(now):
    """Advance the reads-in-flight integral to `now`. Call with _rate_lock held, BEFORE changing _inflight."""
    last = _area[1]
    if last is not None and now > last:
        _area[0] += _inflight[0] * (now - last)
    _area[1] = now


def read_progress(request_id):
    """v7.25: bytes already read by this request's reads in flight (paced reads only; 0 if unknown)."""
    with _rate_lock:
        return _progress.get(request_id, 0)


def stream_levels():
    """v7.25: {reads_in_flight: (per-read bytes/s, samples)} as learned so far (copy)."""
    with _rate_lock:
        return dict(_knee_stream)



# --- v7.26 step 1.5: feeds for the storage lane estimators (speed_est.STORAGE) -------------------------------------------
_lane_busy_since = [None]
_req_reads = {}                 # request_id -> reads in flight (v7.27, for the cpu end point)
_area_samples = []              # (t, area integral of reads in flight, busy seconds so far) at every start/end of a read
_busy_cum = [0.0]


def _lane_feed_enabled():
    return os.environ.get('QBENCH_RS_EST', '') in ('s1', 's2', 's3')


def _lane():
    from vllm.v1.study_queue import speed_est
    return speed_est.STORAGE


def _lane_tick(now, starting):
    """Call with _rate_lock held, after _area_tick(now) and BEFORE _inflight changes."""
    if not _lane_feed_enabled():
        return
    if starting and _inflight[0] == 0:
        _lane_busy_since[0] = now
    if not starting and _inflight[0] == 1 and _lane_busy_since[0] is not None:
        _busy_cum[0] += now - _lane_busy_since[0]
        try:
            _lane().busy(_lane_busy_since[0], now)
        except Exception:  # noqa: BLE001
            pass
        _lane_busy_since[0] = None
    busy_now = _busy_cum[0] + (now - _lane_busy_since[0] if _lane_busy_since[0] is not None else 0.0)
    _area_samples.append((now, _area[0], busy_now))
    if len(_area_samples) > 20000:
        del _area_samples[:10000]


# v7.29 (PLAN_fetch_pricing.md O1): every read job start, so the controller can forecast the reads that will join a fetch.
_starts = []                     # (t, request_id, bytes), appended under _rate_lock


# v7.30 U1 (PLAN_fetch_pricing.md): an unpaced read (no speed cap) is one native call that reports no progress until it ends,
# so the controller charged its whole size as remaining. Keep its start time and size so the controller can estimate the
# bytes already read as elapsed x the expected per-read rate. No change to how storage is read.
_unp = {}                        # request_id -> {job_id: (t0, bytes)}, under _rate_lock


def unpaced_progress(request_id, now, per_read_bps):
    """Estimated bytes already read of this request's unpaced reads in flight: sum of min(bytes, elapsed x per_read_bps)."""
    if per_read_bps is None or per_read_bps <= 0:
        return 0.0
    with _rate_lock:
        jobs = list(_unp.get(request_id, {}).values())
    return sum(min(float(b), max(0.0, now - t0) * float(per_read_bps)) for t0, b in jobs)


def _unp_drop(request_id, job_id):
    """Call with _rate_lock held."""
    jobs = _unp.get(request_id)
    if jobs is not None:
        jobs.pop(job_id, None)
        if not jobs:
            _unp.pop(request_id, None)


def join_stats(now, window_s, min_requests=3):
    """Read starts over the last window_s seconds: (bytes/s, mean bytes per request, requests). (0, 0, n) when fewer than
    min_requests distinct requests started reads in the window."""
    lo = now - window_s
    with _rate_lock:
        while _starts and _starts[0][0] < now - 4 * window_s:
            _starts.pop(0)
        live = [x for x in _starts if lo <= x[0] <= now]
    per = {}
    for _, rid, b in live:
        per[rid] = per.get(rid, 0.0) + float(b)
    n = len(per)
    if n < min_requests or window_s <= 0:
        return 0.0, 0.0, n
    tot = sum(per.values())
    return tot / window_s, tot / n, n


def inflight_ref(now, window_s):
    """v7.26: average reads in flight while storage was busy over the last window_s seconds (None if it was never busy)."""
    with _rate_lock:
        if not _area_samples:
            return None
        lo = now - window_s
        import bisect as _b
        i = max(0, _b.bisect_left([x[0] for x in _area_samples], lo) - 1)
        t0, a0, b0 = _area_samples[i]
        t1, a1, b1 = _area_samples[-1]
        if _inflight[0] > 0 and _lane_busy_since[0] is not None:
            a1 += _inflight[0] * max(0.0, now - (_area[1] or now)); b1 = _busy_cum[0] + (now - _lane_busy_since[0])
        busy = b1 - b0
        return (a1 - a0) / busy if busy > 0.05 else None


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


def _slice_blocks(block_size=None):
    """Blocks per paced slice. v7.31 P1: with QBENCH_FS_LIMIT_SLICE_BYTES set, the slice is sized in bytes (the cap's
    granularity), so emulated slow storage is equally fine-grained for every model (Llama blocks are 8.4 MB, Qwen's 51 MB:
    8 blocks were 67 MB against 411 MB)."""
    try:
        sb = int(os.environ.get('QBENCH_FS_LIMIT_SLICE_BYTES', '0') or 0)
    except ValueError:
        sb = 0
    if sb > 0 and block_size:
        return max(1, int(round(sb / float(block_size))))
    try:
        return max(1, int(os.environ.get('QBENCH_FS_LIMIT_SLICE_BLOCKS', '8')))
    except ValueError:
        return 8


def _paced_native(native, pacer, rate, paths, view, offsets, block_size, o_direct, rate_fn=None, progress_key=None):
    """Issue one job as rate-limited slices. Returns (last result, seconds waited). On a failing
    slice the exception's num_succeeded is made job-relative (the fs manager keeps that many blocks).
    v7.24: with rate_fn, the rate is re-read before every slice (a schedule change takes effect
    mid-read); a slice whose rate is 0 (unlimited) is issued without pacing."""
    step, done, waited, result = _slice_blocks(block_size), 0, 0.0, None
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
        if progress_key is not None:
            with _rate_lock:
                _progress[progress_key] = _progress.get(progress_key, 0) + (j - done) * block_size
            if _lane_feed_enabled():
                try:
                    _lane().depart(_time.monotonic(), (j - done) * block_size)
                except Exception:  # noqa: BLE001
                    pass
        done = j
    return result, waited


# --- v7.40 (klookup_v740_batch, upstream PR 58404 batching) ------------------------------------------------------
# With the batched thread pool one load job (one request's KV group) is split into up to n_read_threads parts that
# run on different pool threads, each part calling observed_batch_read with its own slice of blocks. Everything
# this module and the controllers measure stays PER JOB, as in v7.39: the job starts when its first part starts
# (physical_fs_read_started, PV/PV3 start hooks, reads-in-flight +1, unpaced-progress registration) and ends when
# its last part finishes (physical_fs_read_complete or _failed, PV/PV3 end hooks, reads-in-flight -1, rate
# trackers fed with the job's bytes over its wall span). So "reads in flight" still counts requests' jobs, not
# threads, and PV3-GK's level k is "k jobs reading at once" -- with batching each of them may use the whole device.
# The read pacer is unchanged and global: every part takes its slices from the same _Pacer, so the cap holds
# across all threads. job_blocks = the whole job's block count (the manager passes it); None = this call is the
# whole job (v7.39 behaviour, and what the unit tests that call this directly get).
_rjobs = {}                      # job_id -> per-job aggregate of an in-flight read job (under _rate_lock)
_wjobs = {}                      # job_id -> per-job aggregate of an in-flight write job (under _rate_lock)


def _parts_trace():
    return os.environ.get('QBENCH_FS_TRACE_PARTS') == '1'


def observed_batch_read(native,paths,view,offsets,block_size,o_direct,*,request_id,job_id,job_blocks=None):
    if 'QBENCH_READ_BPS' in os.environ:
        raise RuntimeError('Simulated storage is prohibited in this runtime')
    if not o_direct:raise RuntimeError('Real-storage study requires O_DIRECT')
    if len(paths)!=len(offsets):raise ValueError('path/offset mismatch')
    nb = len(paths)
    total = int(job_blocks) if job_blocks else nb
    job_bytes = total * block_size
    _pacer, _lim = _limit_for('read')
    with _rate_lock:
        st = _rjobs.get(job_id)
        first = st is None
        if first:
            _t0 = _time.monotonic()
            _area_tick(_t0)
            _lane_tick(_t0, True)
            _inflight[0] += 1
            _req_reads[request_id] = _req_reads.get(request_id, 0) + 1
            _starts.append((_t0, request_id, job_bytes))                     # v7.29
            st = {'t0': _t0, 'a0': _area[0], 'total': total, 'done': 0, 'ok': 0, 'failed': False,
                  'lim': _lim, 'waited': 0.0, 'parts': 0, 'io_s': 0.0}
            if _lim <= 0:
                _unp.setdefault(request_id, {})[job_id] = (_t0, job_bytes)    # v7.30 U1
            _rjobs[job_id] = st
        st['parts'] += 1
        part_idx = st['parts']
    if first:
        phase(request_id,'fs_reading',job_id=job_id)
        emit('physical_fs_read_started',request_id=request_id,job_id=job_id,blocks=total,logical_bytes=job_bytes)
        if os.environ.get('QBENCH_SIM_STORAGE_SERVICE') == 'shared':      # v7.42: read-job record for the shared storage model (fc and PV)
            try:
                from vllm.v1.study_queue import codeplete as _cp
                _cp.shared_note_job(request_id, job_id, _time.monotonic(), job_bytes, True, blocks=total)
            except Exception:  # noqa: BLE001
                pass
        if os.environ.get('QBENCH_PORTABLE') == '1':                     # v7.33 PV2: storage-client read start
            try:
                from vllm.v1.study_queue import codeplete as _cp
                _cp.pv_note_read_job(request_id, _time.monotonic(), job_bytes, True)
                _cp.pv_note_read_job_io(request_id, job_id, _time.monotonic(), job_bytes, True)   # v7.34 PV3
            except Exception:  # noqa: BLE001
                pass
    _p0 = _time.monotonic(); _waited = 0.0; _exc = None; result = None
    try:
        if _lim > 0:
            result,_waited=_paced_native(native,_pacer,_lim,paths,view,offsets,block_size,o_direct,
                                         rate_fn=_read_limit if os.environ.get('QBENCH_FS_READ_LIMIT_FILE') and _pacer is _read_pacer else None,
                                         progress_key=request_id)
        else:
            result=native(paths,view,offsets,block_size,o_direct)
        _ok = nb
    except BaseException as exc:
        _exc = exc
        _ok = min(nb, max(0, int(getattr(exc, 'num_succeeded', 0) or 0)))
    _p1 = _time.monotonic()
    if _lim <= 0 and _exc is None and _lane_feed_enabled():
        try:
            _lane().depart(_p1, nb*block_size)      # unpaced part: no slices, the part's blocks depart at its end
        except Exception:  # noqa: BLE001
            pass
    if _parts_trace():
        emit('physical_fs_read_part',request_id=request_id,job_id=job_id,part=part_idx,blocks=nb,blocks_ok=_ok,
             t_start=round(_p0,6),t_end=round(_p1,6),throttle_wait_s=round(_waited,4))
    with _rate_lock:
        st['done'] += nb
        st['ok'] += _ok
        st['waited'] += _waited
        st['io_s'] += _p1 - _p0
        if _exc is not None:
            st['failed'] = True
        last = st['done'] >= st['total']
        if last:
            _rjobs.pop(job_id, None)
            _t1 = _p1
            _area_tick(_t1)
            _lane_tick(_t1, False)
            _conc = _inflight[0]          # reads in flight at this completion, incl. this one
            _avgk = (_area[0] - st['a0']) / (_t1 - st['t0']) if _t1 > st['t0'] else float(_conc)
            _inflight[0] -= 1
            _unp_drop(request_id, job_id)                                   # v7.30 U1
            if st['failed']:
                _progress.pop(request_id, None)
                _still_f = _req_reads.get(request_id, 1) - 1
                if _still_f > 0: _req_reads[request_id] = _still_f
                else: _req_reads.pop(request_id, None)
            else:
                # this job's bytes leave the request's in-flight progress
                _left = _progress.get(request_id, 0) - job_bytes
                if _left > 0:
                    _progress[request_id] = _left
                else:
                    _progress.pop(request_id, None)
    if last:
        _t0 = st['t0']; _jl = st['lim']
        if st['failed']:
            emit('physical_fs_read_failed',request_id=request_id,job_id=job_id,logical_bytes=job_bytes,blocks_succeeded=st['ok'],parts=st['parts'])
            if os.environ.get('QBENCH_SIM_STORAGE_SERVICE') == 'shared':  # v7.42: a failed job leaves the shared-model record (not a speed sample)
                try:
                    from vllm.v1.study_queue import codeplete as _cp
                    _cp.shared_note_job(request_id, job_id, _time.monotonic(), job_bytes, False, failed=True)
                except Exception:  # noqa: BLE001
                    pass
        else:
            if _jl > 0:
                emit('physical_fs_read_complete',request_id=request_id,job_id=job_id,blocks=total,logical_bytes=job_bytes,limit_bps=_jl,throttle_wait_s=round(st['waited'],4),inflight=_conc,avg_inflight=round(_avgk,3),parts=st['parts'],io_thread_s=round(st['io_s'],4))
            else:
                emit('physical_fs_read_complete',request_id=request_id,job_id=job_id,blocks=total,logical_bytes=job_bytes,parts=st['parts'],io_thread_s=round(st['io_s'],4))
            if os.environ.get('QBENCH_SIM_STORAGE_SERVICE') == 'shared':  # v7.42: read-job record for the shared storage model
                try:
                    from vllm.v1.study_queue import codeplete as _cp
                    _cp.shared_note_job(request_id, job_id, _t1, job_bytes, False)
                except Exception:  # noqa: BLE001
                    pass
            if os.environ.get('QBENCH_PORTABLE') == '1':                     # v7.33 PV2: storage-client read completion
                try:
                    from vllm.v1.study_queue import codeplete as _cp
                    _cp.pv_note_read_job(request_id, _t1, job_bytes, False)
                    _cp.pv_note_read_job_io(request_id, job_id, _t1, job_bytes, False)   # v7.34 PV3
                except Exception:  # noqa: BLE001
                    pass
            # v7.27: with QBENCH_RS_EST_END=cpu the storage lane's per-request time ends when the request's last read in flight completes
            # (KV in CPU memory). Ending at "KV in GPU" (v7.26) also counted the wait for the GPU scheduler, which the decision rule already
            # models on the GPU side: storage looked slow exactly when the GPU was busy, and the rule recomputed even more.
            if _lane_feed_enabled() and os.environ.get('QBENCH_RS_EST_END', 'gpu') == 'cpu':
                with _rate_lock:
                    _still = _req_reads.get(request_id, 1) - 1
                    if _still > 0: _req_reads[request_id] = _still
                    else: _req_reads.pop(request_id, None)
                if _still <= 0:
                    try:
                        _lane().leave(request_id, _t1)
                    except Exception:  # noqa: BLE001
                        pass
            track_read_rate(job_bytes, _t1-_t0,
                            inflight=max(1, int(round(_avgk))) if _avgconc_enabled() else _conc)
    if _exc is not None:
        raise _exc
    return result


def observed_batch_write(native,paths,view,offsets,block_size,o_direct,*,job_id,job_blocks=None):
    """Observe actual native FS writes, not GPU-to-CPU staging; unthrottled unless
    QBENCH_FS_WRITE_LIMIT_BPS is set (v7.18, off by default). v7.40: per JOB (first part starts it, last part ends it)."""
    if 'QBENCH_READ_BPS' in os.environ:
        raise RuntimeError('Simulated storage is prohibited in this runtime')
    if not o_direct:raise RuntimeError('Real-storage study requires O_DIRECT')
    if len(paths)!=len(offsets):raise ValueError('path/offset mismatch')
    nb = len(paths)
    total = int(job_blocks) if job_blocks else nb
    job_bytes = total * block_size
    _wpacer, _wlim = _limit_for('write')
    with _rate_lock:
        st = _wjobs.get(job_id)
        first = st is None
        if first:
            st = {'total': total, 'done': 0, 'ok': 0, 'failed': False, 'lim': _wlim, 'waited': 0.0, 'parts': 0, 'err': None}
            _wjobs[job_id] = st
        st['parts'] += 1
    if first:
        emit('physical_fs_write_started',job_id=job_id,blocks=total,logical_bytes=job_bytes)
        if os.environ.get('QBENCH_SIM_STORAGE_SERVICE') == 'shared':      # v7.45: write jobs in flight hold write threads (derived s)
            try:
                from vllm.v1.study_queue import codeplete as _cp
                _cp.shared_note_write(job_id, total, True)
            except Exception:  # noqa: BLE001
                pass
    _wwaited = 0.0; _exc = None; result = None
    try:
        if _wlim > 0:
            result,_wwaited=_paced_native(native,_wpacer,_wlim,paths,view,offsets,block_size,o_direct)
        else:
            result=native(paths,view,offsets,block_size,o_direct)
        _ok = nb
    except BaseException as exc:
        _exc = exc
        _ok = getattr(exc, 'num_succeeded', None)
    with _rate_lock:
        st['done'] += nb
        st['waited'] += _wwaited
        if _exc is not None:
            st['failed'] = True
            st['err'] = type(_exc).__name__
            st['ok'] = None if (_ok is None or st['ok'] is None) else st['ok'] + int(_ok)
        elif st['ok'] is not None:
            st['ok'] += _ok
        last = st['done'] >= st['total']
        if last:
            _wjobs.pop(job_id, None)
    if last and os.environ.get('QBENCH_SIM_STORAGE_SERVICE') == 'shared':   # v7.45
        try:
            from vllm.v1.study_queue import codeplete as _cp
            _cp.shared_note_write(job_id, total, False)
        except Exception:  # noqa: BLE001
            pass
    if last:
        if st['failed']:
            emit('physical_fs_write_failed',job_id=job_id,logical_bytes=job_bytes,error_type=st['err'],blocks_succeeded=st['ok'],parts=st['parts'])
        elif st['lim'] > 0:
            emit('physical_fs_write_complete',job_id=job_id,blocks=total,logical_bytes=job_bytes,limit_bps=st['lim'],throttle_wait_s=round(st['waited'],4),parts=st['parts'])
        else:
            emit('physical_fs_write_complete',job_id=job_id,blocks=total,logical_bytes=job_bytes,parts=st['parts'])
    if _exc is not None:
        raise _exc
    return result
