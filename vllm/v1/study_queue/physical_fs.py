"""Observe the unmodified compiled batch read; no pacing or split reads."""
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


def track_read_rate(num_bytes, duration, now=None):
    """Device-level completion throughput: aggregate bytes completed per
    wall-second across all concurrent read jobs (sliding window). Drain-rate
    semantics; the previous per-job EWMA under-reported device throughput by
    the concurrency factor. `duration` retained for call compatibility."""
    global _read_rate_ewma, _read_rate_samples, _read_rate_last, _read_rate_events
    if not _online_enabled() or num_bytes <= 0:
        return
    t = now if now is not None else _time.monotonic()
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

def observed_batch_read(native,paths,view,offsets,block_size,o_direct,*,request_id,job_id):
    if 'QBENCH_READ_BPS' in os.environ:
        raise RuntimeError('Simulated storage is prohibited in this runtime')
    if not o_direct:raise RuntimeError('Real-storage study requires O_DIRECT')
    if len(paths)!=len(offsets):raise ValueError('path/offset mismatch')
    phase(request_id,'fs_reading',job_id=job_id)
    emit('physical_fs_read_started',request_id=request_id,job_id=job_id,blocks=len(paths),logical_bytes=len(paths)*block_size)
    _t0 = _time.monotonic()
    try:
        result=native(paths,view,offsets,block_size,o_direct)
    except BaseException as exc:
        emit('physical_fs_read_failed',request_id=request_id,job_id=job_id,logical_bytes=len(paths)*block_size,blocks_succeeded=getattr(exc,'num_succeeded',0))
        raise
    emit('physical_fs_read_complete',request_id=request_id,job_id=job_id,blocks=len(paths),logical_bytes=len(paths)*block_size)
    track_read_rate(len(paths)*block_size, _time.monotonic()-_t0)
    return result


def observed_batch_write(native,paths,view,offsets,block_size,o_direct,*,job_id):
    """Observe actual native FS writes, not GPU-to-CPU staging; no throttling."""
    if 'QBENCH_READ_BPS' in os.environ:
        raise RuntimeError('Simulated storage is prohibited in this runtime')
    if not o_direct:raise RuntimeError('Real-storage study requires O_DIRECT')
    if len(paths)!=len(offsets):raise ValueError('path/offset mismatch')
    emit('physical_fs_write_started',job_id=job_id,blocks=len(paths),logical_bytes=len(paths)*block_size)
    try:
        result=native(paths,view,offsets,block_size,o_direct)
    except BaseException as exc:
        emit('physical_fs_write_failed',job_id=job_id,logical_bytes=len(paths)*block_size,error_type=type(exc).__name__,blocks_succeeded=getattr(exc,'num_succeeded',None))
        raise
    emit('physical_fs_write_complete',job_id=job_id,blocks=len(paths),logical_bytes=len(paths)*block_size)
    return result
