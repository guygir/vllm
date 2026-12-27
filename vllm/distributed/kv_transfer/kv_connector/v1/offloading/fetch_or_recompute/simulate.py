# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Forecasts of the storage reads and of the GPU prefills waiting right now."""

from collections import deque
from typing import NamedTuple


class Arrivals(NamedTuple):
    """Expected later work: one item of `size` every `interval` seconds."""

    size: float
    interval: float


class Read(NamedTuple):
    """Bytes to read from storage."""

    start: float
    num_bytes: float


class Prefill(NamedTuple):
    """Prompt tokens to compute on the GPU."""

    num_tokens: int
    # Seconds from now until the KV before these tokens is in GPU memory.
    ready_in: float
    # Position in the prompt of the first token to compute.
    position: int


class StepTime(NamedTuple):
    """Duration of one engine step.

    fixed + tokens / tokens_per_second + per_token_position * (sum over the
    computed tokens of their position in the prompt)
    """

    fixed: float
    tokens_per_second: float
    per_token_position: float


def simulate_reads(
    reads: list[Read],
    bytes_per_second: float,
    max_concurrent: int,
    arrivals: Arrivals | None = None,
) -> list[float]:
    """Return when each read ends.

    `reads` is in service order, sorted by start. The first `max_concurrent` reads
    share the storage speed equally, the rest wait.
    """
    ends = [read.start for read in reads]
    upcoming = deque(
        (read.start, i, read.num_bytes)
        for i, read in enumerate(reads)
        if read.num_bytes > 0
    )
    unfinished = len(upcoming)
    if arrivals:
        upcoming.append((arrivals.interval, -1, arrivals.size))
    waiting: deque[tuple[int, float]] = deque()
    active: list[list] = []  # [index, bytes left]
    now = 0.0
    while unfinished:
        if not active and not waiting:
            now = max(now, upcoming[0][0])
        while upcoming and upcoming[0][0] <= now:
            start, i, num_bytes = upcoming.popleft()
            waiting.append((i, num_bytes))
            if arrivals and i < 0:
                upcoming.append((start + arrivals.interval, -1, arrivals.size))
        while waiting and len(active) < max_concurrent:
            active.append([*waiting.popleft()])

        speed = bytes_per_second / len(active)
        elapsed = min(num_bytes for _, num_bytes in active) / speed
        if upcoming and upcoming[0][0] < now + elapsed:
            elapsed = upcoming[0][0] - now
            now = upcoming[0][0]
        else:
            now += elapsed
        for read in active:
            read[1] -= elapsed * speed
            if read[1] <= 1 and read[0] >= 0:  # under one byte left: rounding
                ends[read[0]] = now
                unfinished -= 1
        active = [read for read in active if read[1] > 1]
    return ends


def simulate_prefills(
    prefills: list[Prefill],
    step_time: StepTime,
    max_step_tokens: int,
    max_request_tokens: int,
    arrivals: Arrivals | None,
    arrival_position: int,
) -> list[float]:
    """Return the seconds until each prefill is complete.

    Runs the scheduler's chunked prefill step by step: ready requests are
    served in order, each with up to `max_request_tokens` per step (0 or a
    single request: no limit), until the step holds `max_step_tokens`.
    """
    finish = [0.0] * len(prefills)
    # [index, tokens left, ready at, position]
    queue: list[list] = [[i, *prefill] for i, prefill in enumerate(prefills)]
    unfinished = len(queue)
    now = 0.0
    next_arrival = arrivals.interval if arrivals else float("inf")
    while unfinished:
        while arrivals and next_arrival <= now:
            queue.append([-1, round(arrivals.size), next_arrival, arrival_position])
            next_arrival += arrivals.interval

        limit = max_request_tokens if len(queue) > 1 else 0
        budget = max_step_tokens
        token_positions = 0.0
        done = []
        for entry in queue:
            if budget == 0:
                break
            _, tokens_left, ready_at, position = entry
            if ready_at > now:
                continue
            num_tokens = min(tokens_left, limit or budget, budget)
            token_positions += num_tokens * (position + num_tokens / 2)
            budget -= num_tokens
            entry[1] -= num_tokens
            entry[3] += num_tokens
            if entry[1] == 0:
                done.append(entry)

        num_step_tokens = max_step_tokens - budget
        if num_step_tokens == 0:
            now = min(next_arrival, min(entry[2] for entry in queue))
            continue
        now += (
            step_time.fixed
            + num_step_tokens / step_time.tokens_per_second
            + step_time.per_token_position * token_positions
        )
        for entry in done:
            queue.remove(entry)
            if entry[0] >= 0:
                finish[entry[0]] = now
                unfinished -= 1
    return finish
