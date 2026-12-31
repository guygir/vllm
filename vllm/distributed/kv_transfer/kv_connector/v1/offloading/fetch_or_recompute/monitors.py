# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speeds of storage and GPU, measured from the engine's own work."""

import math
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.fetch_or_recompute.simulate import (  # noqa: E501
    Read,
    StepTime,
    simulate_reads,
)

# Speeds are fitted on the last FIT_WINDOW_S seconds, at most every REFIT_S.
FIT_WINDOW_S = 120.0
REFIT_S = 5.0
# Rates of arriving and finished requests use the last RATE_WINDOW_S seconds.
RATE_WINDOW_S = 30.0

_MIN_READS = 3
_MIN_READS_PER_LEVEL = 5
_MIN_FIT_READS = 15
_DEFAULT_CONCURRENCY = 2
_MAX_CONCURRENCY = 4
_MIN_PREFILLS = 3
_MIN_COPIES = 5
_MIN_STEPS = 40
_MIN_BUSY_S = 0.05
_LEVEL_SMOOTHING = 0.1
# Longer steps and copies are stalls, not a measure of speed.
_MAX_STEP_S = 5.0
_MAX_COPY_S = 30.0


def _covered_seconds(intervals: Iterable[tuple[float, float]]) -> float:
    """Length of the union of the intervals."""
    covered = 0.0
    last_end = -math.inf
    for start, end in sorted(intervals):
        covered += max(0.0, end - max(start, last_end))
        last_end = max(last_end, end)
    return covered


@dataclass(slots=True)
class _Transfer:
    request_id: str
    num_blocks: int
    is_read: bool
    blocks_left: int
    failed: bool = False
    start: float = 0.0
    # Value of StorageMonitor._reads_time when the transfer started.
    reads_time: float = 0.0


class _FinishedRead(NamedTuple):
    start: float
    end: float
    num_bytes: float


class StorageMonitor:
    """Tracks the reads and writes of the file-system tier.

    The tier's I/O threads report the start and the end of every batch; the
    scheduler thread reads the resulting speeds and queue.
    """

    def __init__(
        self,
        block_bytes: int,
        num_read_threads: int,
        num_write_threads: int,
        initial_bytes_per_second: float,
    ) -> None:
        self._block_bytes = block_bytes
        self._num_read_threads = num_read_threads
        self._num_write_threads = num_write_threads
        self._initial_bytes_per_second = initial_bytes_per_second

        self._lock = threading.Lock()
        self._active: list[_Transfer] = []
        self._finished: deque[_FinishedRead] = deque()
        # Per request: bytes read and end of the last read.
        self._read_by_request: dict[str, tuple[float, float]] = {}
        # Integral over time of the number of reads in flight.
        self._reads_time = 0.0
        self._reads_time_at = 0.0
        # Per number of concurrent reads: smoothed bytes/s of one read, samples.
        self._read_speeds: dict[int, tuple[float, int]] = {}
        # End of the last read of any request.
        self._last_read_end = time.monotonic()
        # The request that reads to measure the speed, its first read start and
        # bytes, and the speed while there are too few other recent reads.
        self._probe_request: str | None = None
        self._probe_start = math.inf
        self._probe_bytes = 0.0
        self._probe_speed: float | None = None

        self._fitted_speed: float | None = None
        self._fitted_concurrency = _DEFAULT_CONCURRENCY
        self._fitted_at = -math.inf

    # Called by the tier; the returned functions run on its I/O threads.

    def observe(
        self,
        request_id: str,
        num_blocks: int,
        is_read: bool,
        make_batch_fn: Callable[[list], Callable[[], None]],
    ) -> Callable[[list], Callable[[], None]]:
        """Wrap the batches of one job to report its start and its end."""
        transfer = _Transfer(request_id, num_blocks, is_read, num_blocks)

        def make_observed_batch_fn(batch: list) -> Callable[[], None]:
            run_batch = make_batch_fn(batch)

            def observed_batch() -> None:
                self._on_batch_start(transfer)
                success = False
                try:
                    run_batch()
                    success = True
                finally:
                    self._on_batch_end(transfer, len(batch), success)

            return observed_batch

        return make_observed_batch_fn

    def _advance_reads_time(self, now: float) -> None:
        num_reads = sum(t.is_read for t in self._active)
        self._reads_time += num_reads * (now - self._reads_time_at)
        self._reads_time_at = now

    def _on_batch_start(self, transfer: _Transfer) -> None:
        with self._lock:
            if transfer.start:
                return
            now = time.monotonic()
            self._advance_reads_time(now)
            transfer.start = now
            transfer.reads_time = self._reads_time
            self._active.append(transfer)

    def _on_batch_end(
        self, transfer: _Transfer, num_blocks: int, success: bool
    ) -> None:
        with self._lock:
            transfer.blocks_left -= num_blocks
            transfer.failed |= not success
            if transfer.blocks_left:
                return
            now = time.monotonic()
            self._advance_reads_time(now)
            self._active.remove(transfer)
            duration = now - transfer.start
            if transfer.failed or not transfer.is_read or duration <= 0:
                return

            num_bytes = float(transfer.num_blocks * self._block_bytes)
            self._finished.append(_FinishedRead(transfer.start, now, num_bytes))
            self._last_read_end = now
            if transfer.request_id == self._probe_request:
                self._probe_start = min(self._probe_start, transfer.start)
                self._probe_bytes += num_bytes
                self._probe_speed = self._probe_bytes / (now - self._probe_start)
                self._fitted_at = -math.inf
            read_bytes, _ = self._read_by_request.get(transfer.request_id, (0.0, 0.0))
            self._read_by_request[transfer.request_id] = (read_bytes + num_bytes, now)

            level = max(1, round((self._reads_time - transfer.reads_time) / duration))
            speed = num_bytes / duration
            old_speed, num_samples = self._read_speeds.get(level, (speed, 0))
            self._read_speeds[level] = (
                old_speed + _LEVEL_SMOOTHING * (speed - old_speed),
                num_samples + 1,
            )

    # Called by the controller.

    def forget(self, request_id: str) -> None:
        with self._lock:
            self._read_by_request.pop(request_id, None)

    def last_read_end(self, request_id: str) -> float | None:
        with self._lock:
            read = self._read_by_request.get(request_id)
        return read[1] if read else None

    def idle_since(self) -> float:
        """End of the last read, or infinity while one is running."""
        with self._lock:
            if any(t.is_read for t in self._active):
                return math.inf
            return self._last_read_end

    def start_probe(self, request_id: str) -> None:
        """Take the speed of this request's reads until there are enough others."""
        with self._lock:
            self._probe_request = request_id
            self._probe_start = math.inf
            self._probe_bytes = 0.0

    def bytes_per_second(self) -> float:
        """Speed of the storage while it is busy."""
        now = time.monotonic()
        with self._lock:
            if now - self._fitted_at >= REFIT_S:
                while self._finished and self._finished[0].end < now - FIT_WINDOW_S:
                    self._finished.popleft()
                self._fitted_speed = self._busy_speed()
                self._fitted_concurrency = self._fit_concurrency()
                self._fitted_at = now
            speed = self._fitted_speed or self._busy_speed()
            if speed is not None:
                self._probe_speed = None
            return speed or self._probe_speed or self._long_term_speed()

    def _fit_concurrency(self) -> int:
        """How many reads the storage served at once, judged by their end times."""
        if self._fitted_speed is None or len(self._finished) < _MIN_FIT_READS:
            return _DEFAULT_CONCURRENCY
        finished = sorted(self._finished)
        reads = [Read(read.start, read.num_bytes) for read in finished]
        errors = {}
        for concurrency in range(1, _MAX_CONCURRENCY + 1):
            ends = simulate_reads(reads, self._fitted_speed, concurrency)
            errors[concurrency] = math.sqrt(
                sum((end - read.end) ** 2 for end, read in zip(ends, finished))
                / len(finished)
            )
        best = min(errors, key=errors.__getitem__)
        default_error = errors[_DEFAULT_CONCURRENCY]
        is_better = errors[best] <= min(0.95 * default_error, default_error - 0.01)
        return best if is_better else _DEFAULT_CONCURRENCY

    def _busy_speed(self) -> float | None:
        if len(self._finished) < _MIN_READS:
            return None
        busy = _covered_seconds((read.start, read.end) for read in self._finished)
        if busy <= _MIN_BUSY_S:
            return None
        return sum(read.num_bytes for read in self._finished) / busy

    def _long_term_speed(self) -> float:
        """Used while there are too few recent reads: the speed seen so far with
        the fewest concurrent reads."""
        levels = [
            level
            for level, (_, num_samples) in self._read_speeds.items()
            if num_samples >= _MIN_READS_PER_LEVEL
        ]
        if not levels:
            return self._initial_bytes_per_second
        level = min(levels)
        speed = level * self._read_speeds[level][0]
        return speed if level == 1 else min(speed, self._initial_bytes_per_second)

    def max_concurrent_reads(self, reads: list[float]) -> int:
        """How many of the reads, in order, the I/O threads serve at once.

        A read is split over the read threads; idle write threads help.
        """
        with self._lock:
            writes = [t.num_blocks for t in self._active if not t.is_read]
        busy_threads = sum(min(self._num_write_threads, n) for n in writes)
        free_threads = self._num_read_threads + max(
            0, self._num_write_threads - busy_threads
        )
        num_reads = 0
        for size in reads:
            if size <= 0:
                continue
            free_threads -= min(
                self._num_read_threads, math.ceil(size / self._block_bytes)
            )
            if free_threads < 0:
                break
            num_reads += 1
        return max(1, num_reads)

    def queue(self, requested: dict[str, float]) -> list[tuple[str, float]]:
        """Bytes left to read per request, in service order.

        `requested` holds the bytes each waiting request reads, in the order of
        the decisions. Requests being read come first, oldest read first.
        """
        now = time.monotonic()
        speed = self.bytes_per_second()
        with self._lock:
            active = [t for t in self._active if t.is_read]
            finished = list(self._finished)
            read_by_request = dict(self._read_by_request)
        active.sort(key=lambda t: t.start)
        in_flight = self._bytes_in_flight_done(active, finished, speed, now)

        queue = []
        for request_id in dict.fromkeys([*in_flight, *requested]):
            if request_id not in requested:
                continue
            size = requested[request_id]
            read_bytes, last_end = read_by_request.get(request_id, (0.0, 0.0))
            if (
                request_id not in in_flight
                and read_bytes
                and (read_bytes >= 0.9 * size or now - last_end > 2.0)
            ):
                continue  # read, waiting for the scheduler to pick it up
            left = size - read_bytes - in_flight.get(request_id, 0.0)
            queue.append((request_id, max(0.0, left)))
        return queue

    def _bytes_in_flight_done(
        self,
        active: list[_Transfer],
        finished: list[_FinishedRead],
        speed: float,
        now: float,
    ) -> dict[str, float]:
        """Estimate, per request, the bytes its unfinished reads have done."""
        if not active:
            return {}
        sizes = [float(t.num_blocks * self._block_bytes) for t in active]
        oldest = active[0].start
        # (start, end, index in active or None)
        reads: list[tuple[float, float, int | None]] = [
            (read.start, read.end, None) for read in finished if read.end > oldest
        ]
        reads += [(t.start, now, i) for i, t in enumerate(active)]
        reads.sort(key=lambda read: read[0])

        done = [0.0] * len(active)
        times = sorted({oldest, now, *(t for r in reads for t in r[:2] if t > oldest)})
        for start, end in zip(times, times[1:]):
            served = [r for r in reads if r[0] <= start and r[1] >= end]
            served = served[: self._fitted_concurrency]
            for _, _, i in served:
                if i is not None:
                    done[i] += speed * (end - start) / len(served)

        result: dict[str, float] = {}
        for transfer, size, num_bytes in zip(active, sizes, done):
            request_id = transfer.request_id
            result[request_id] = result.get(request_id, 0.0) + min(size, num_bytes)
        return result


class _Step(NamedTuple):
    start: float
    end: float
    num_tokens: int
    # Sum over the computed tokens of their position in the prompt.
    token_positions: float


class GpuMonitor:
    """Tracks the engine steps, the finished prefills and the copies to the GPU."""

    def __init__(self) -> None:
        self._steps: deque[_Step] = deque()
        # Finished prefills: ready, end, tokens.
        self._prefills: deque[tuple[float, float, int]] = deque()
        self._copies: deque[tuple[float, float]] = deque()
        self._copy_seconds = 0.0
        self._step_time: StepTime | None = None
        self._fitted_at = -math.inf

    def on_step(
        self, start: float, end: float, num_tokens: int, token_positions: float
    ) -> None:
        self._steps.append(_Step(start, end, num_tokens, token_positions))

    def on_prefill(self, ready: float, end: float, num_tokens: int) -> None:
        self._prefills.append((ready, end, num_tokens))

    def on_copy(self, seconds: float) -> None:
        if 0 <= seconds < _MAX_COPY_S:
            self._copies.append((time.monotonic(), seconds))

    def copy_seconds(self) -> float:
        """Median time from the end of a request's reads to KV in GPU memory."""
        oldest = time.monotonic() - FIT_WINDOW_S
        while self._copies and self._copies[0][0] < oldest:
            self._copies.popleft()
        if len(self._copies) >= _MIN_COPIES:
            seconds = sorted(copy[1] for copy in self._copies)
            self._copy_seconds = seconds[len(seconds) // 2]
        return self._copy_seconds

    def step_time(self) -> StepTime | None:
        """Step time fitted on the recent steps; None until the first fit."""
        now = time.monotonic()
        if self._step_time is None or now - self._fitted_at >= REFIT_S:
            while self._steps and self._steps[0].end < now - FIT_WINDOW_S:
                self._steps.popleft()
            self._step_time = self._fit_step_time() or self._step_time
            self._fitted_at = now
        return self._step_time

    def _fit_step_time(self) -> StepTime | None:
        inputs, durations = [], []
        last_end = -math.inf
        for step in self._steps:
            # With async scheduling a step is dispatched before the last one ends.
            duration = step.end - max(step.start, last_end)
            last_end = step.end
            if 0 < duration < _MAX_STEP_S:
                inputs.append((1.0, step.num_tokens, step.token_positions / 1e6))
                durations.append(duration)
        if len(durations) < _MIN_STEPS:
            return None
        x, y = np.array(inputs), np.array(durations)
        fixed, per_token, per_position = np.linalg.lstsq(x, y, rcond=None)[0]
        if per_token <= 0 or per_position <= 0:
            fixed, per_token = np.linalg.lstsq(x[:, :2], y, rcond=None)[0]
            per_position = 0.0
        if per_token <= 0:
            return None
        return StepTime(
            max(0.0, float(fixed)), 1 / float(per_token), float(per_position) / 1e6
        )

    def tokens_per_second(self, ready_times: Iterable[float]) -> float | None:
        """Prefill speed while any request was ready; None until measured.

        `ready_times` holds the ready times of the requests still in progress.
        """
        now = time.monotonic()
        oldest = now - RATE_WINDOW_S
        while self._prefills and self._prefills[0][1] < oldest:
            self._prefills.popleft()
        if len(self._prefills) < _MIN_PREFILLS:
            return None
        busy = _covered_seconds(
            [(max(ready, oldest), end) for ready, end, _ in self._prefills]
            + [(max(ready, oldest), now) for ready in ready_times]
        )
        if busy <= _MIN_BUSY_S:
            return None
        return sum(num_tokens for _, _, num_tokens in self._prefills) / busy
