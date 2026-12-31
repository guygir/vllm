# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decides per request: fetch its stored KV from storage, or recompute it.

See README.md in this directory.
"""

import math
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

from vllm.config import SchedulerConfig
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.fetch_or_recompute.monitors import (  # noqa: E501
    RATE_WINDOW_S,
    GpuMonitor,
    StorageMonitor,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.fetch_or_recompute.simulate import (  # noqa: E501
    Arrivals,
    Prefill,
    Read,
    StepTime,
    simulate_prefills,
    simulate_reads,
)
from vllm.logger import init_logger
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_offload.base import (
    LookupResult,
    OffloadingManager,
    OffloadKey,
    ReqContext,
)
from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager
from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        GroupOffloadConfig,
        RequestOffloadState,
    )

logger = init_logger(__name__)

# The first stored prefixes are always fetched, to measure the storage speed.
_NUM_INITIAL_FETCHES = 4
# Arrivals are forecast from at least this many recent decisions.
_MIN_ARRIVALS = 3
# How far to look back for a chunk boundary stored in every KV cache group.
_MAX_BOUNDARY_LOOKBACK_CHUNKS = 64
_MAX_LOOKUPS_PER_STEP = 32
# While the storage has not answered a lookup, checking whether to recompute
# anyway may take this share of the time.
_MAX_EARLY_CHECK_SHARE = 1 / 40
# After this long without a read, a request reads a part of its prefix, to measure
# the storage speed again. Every such probe doubles the wait for the next one.
_PROBE_AFTER_S = 120.0
_MAX_PROBE_BACKOFF = 4
_PROBE_BYTES = 1e9


@dataclass(frozen=True)
class FetchOrRecomputeConfig:
    """Value of `fetch_or_recompute` in kv_connector_extra_config."""

    # Storage speed assumed until the first reads are measured.
    initial_storage_bytes_per_second: float = 1.38e9
    # Prefill speed assumed until the first prefills are measured.
    initial_prefill_tokens_per_second: float = 10_000.0
    # Longest wait for the storage to say how much of a prompt is stored. After
    # that the whole prompt is assumed to be stored.
    lookup_timeout_seconds: float = 2.0

    @classmethod
    def from_extra_config(
        cls, extra_config: Mapping[str, Any]
    ) -> "FetchOrRecomputeConfig | None":
        value = extra_config.get("fetch_or_recompute")
        if not value:
            return None
        return cls() if value is True else cls(**value)


class _StoredPrefix(NamedTuple):
    # Prompt tokens up to here are stored.
    end: int
    # Bytes to read from storage to load them.
    read_bytes: float
    # False if the storage has not answered yet: `end` is the best case.
    is_known: bool = True


@dataclass(slots=True)
class _WaitingRequest:
    """A decided request whose prefill has not finished."""

    num_prompt_tokens: int
    # Tokens to compute on the GPU.
    num_tokens: int
    read_bytes: float
    # When the prefill could start; None while the KV is being read.
    ready_at: float | None


class FetchOrRecomputeController:
    def __init__(
        self,
        config: FetchOrRecomputeConfig,
        manager: OffloadingManager,
        group_configs: tuple["GroupOffloadConfig", ...],
        scheduler_config: SchedulerConfig,
    ) -> None:
        if (
            not isinstance(manager, TieringOffloadingManager)
            or len(manager.secondary_tiers) != 1
            or not isinstance(manager.secondary_tiers[0], FileSystemTierManager)
        ):
            raise ValueError(
                "fetch_or_recompute needs tiered offloading with a file-system "
                "tier as the only secondary tier."
            )
        full_groups = [
            i
            for i, group in enumerate(group_configs)
            if group.sliding_window_size_in_chunks is None
        ]
        if not full_groups or len({g.tokens_per_chunk for g in group_configs}) != 1:
            raise ValueError(
                "fetch_or_recompute needs a full-attention KV cache group and the "
                "same chunk size in all groups."
            )
        self._config = config
        self._primary_tier = manager.primary_tier
        self._storage_tier = manager.secondary_tiers[0]
        self._group_configs = group_configs
        self._prefix_group = full_groups[0]
        # Groups that keep only the latest KV (sliding window, Mamba).
        self._window_groups = [
            i for i in range(len(group_configs)) if i not in full_groups
        ]
        self._tokens_per_chunk = group_configs[0].tokens_per_chunk
        self._max_step_tokens = (
            scheduler_config.max_num_scheduled_tokens
            or scheduler_config.max_num_batched_tokens
        )
        self._max_request_tokens = scheduler_config.long_prefill_token_threshold

        self._storage = StorageMonitor(
            self._storage_tier.block_size_bytes,
            self._storage_tier.n_read_threads,
            self._storage_tier.n_write_threads,
            config.initial_storage_bytes_per_second,
        )
        self._storage_tier.transfer_observer = self._storage
        self._gpu = GpuMonitor()

        # In the order of the decisions.
        self._waiting: dict[str, _WaitingRequest] = {}
        # Recent decisions: time, tokens to compute, bytes to read.
        self._decisions: deque[tuple[float, int, float]] = deque()
        self._num_initial_fetches = 0
        self._probe_backoff = 1
        self._last_probe = -math.inf
        # Per request that waits for the storage to answer: when to check next
        # whether to recompute anyway.
        self._next_early_check: dict[str, float] = {}
        # Steps on the GPU: scheduler output, start.
        self._running_steps: deque[tuple[SchedulerOutput, float]] = deque()
        # Per request: prompt tokens cached or scheduled so far.
        self._scheduled: dict[str, int] = {}
        # Requests looked up by the scheduler in the current step.
        self._looked_up: set[str] = set()

    # Events reported by the connector.

    def on_lookup(
        self, req_status: "RequestOffloadState", num_hit_tokens: int | None
    ) -> None:
        """The scheduler looked up a request. None: its KV is still being read."""
        request_id = req_status.req.request_id
        request = self._waiting.get(request_id)
        if request is None or request.ready_at is not None:
            return
        if num_hit_tokens is None:
            self._looked_up.add(request_id)
        else:
            request.ready_at = time.monotonic()

    def pending_lookups(self) -> list[str]:
        """Fetching requests that the scheduler did not look up in this step."""
        pending = [
            request_id
            for request_id, request in self._waiting.items()
            if request.ready_at is None and request_id not in self._looked_up
        ]
        self._looked_up.clear()
        return pending[:_MAX_LOOKUPS_PER_STEP]

    def on_step_scheduled(self, scheduler_output: SchedulerOutput) -> None:
        now = time.monotonic()
        cached = scheduler_output.scheduled_cached_reqs
        positions = dict(zip(cached.req_ids, cached.num_computed_tokens))
        for new_request in scheduler_output.scheduled_new_reqs:
            request_id = new_request.req_id
            positions[request_id] = new_request.num_computed_tokens
            read_end = self._storage.last_read_end(request_id)
            if read_end is not None and new_request.num_computed_tokens:
                self._gpu.on_copy(now - read_end)

        for request_id, num_tokens in scheduler_output.num_scheduled_tokens.items():
            self._scheduled[request_id] = positions[request_id] + num_tokens
        if scheduler_output.total_num_scheduled_tokens:
            self._running_steps.append((scheduler_output, now))

    def on_step_output(self, scheduler_output: SchedulerOutput) -> None:
        if not scheduler_output.total_num_scheduled_tokens:
            return
        now = time.monotonic()
        step, start = self._running_steps.popleft()
        assert step is scheduler_output

        # With async scheduling, the scheduled tokens include those of the next
        # step, which is already running.
        token_positions = 0.0
        for request_id, num_tokens in scheduler_output.num_scheduled_tokens.items():
            end = self._scheduled.get(request_id, num_tokens)
            token_positions += num_tokens * (end - num_tokens / 2)
            request = self._waiting.get(request_id)
            if request is not None and end >= request.num_prompt_tokens:
                del self._waiting[request_id]
                if request.ready_at is not None:
                    self._gpu.on_prefill(request.ready_at, now, request.num_tokens)
        self._gpu.on_step(
            start, now, scheduler_output.total_num_scheduled_tokens, token_positions
        )

    def on_request_finished(self, request_id: str) -> None:
        self._waiting.pop(request_id, None)
        self._scheduled.pop(request_id, None)
        self._next_early_check.pop(request_id, None)
        self._storage.forget(request_id)

    # Decision.

    def decide(self, req_status: "RequestOffloadState") -> bool:
        """Set how many tokens the request may load: its stored prefix or none.

        Returns False while the storage has not answered yet what is stored.
        """
        request_id = req_status.req.request_id
        num_prompt_tokens = req_status.req.num_prompt_tokens
        num_local_tokens = req_status.num_locally_computed_tokens
        if num_local_tokens >= num_prompt_tokens:
            return True

        prefix = self._find_stored_prefix(req_status)
        if not prefix.is_known and not self._lookup_timed_out(req_status):
            if not self._recompute_early(req_status, prefix):
                return False
            prefix = _StoredPrefix(num_local_tokens, 0.0)
        self._next_early_check.pop(request_id, None)

        fetch = False
        if prefix.end > num_local_tokens:
            if prefix.read_bytes and self._num_initial_fetches < _NUM_INITIAL_FETCHES:
                self._num_initial_fetches += 1
                fetch = True
            elif self._should_fetch(num_prompt_tokens, num_local_tokens, prefix):
                self._probe_backoff = 1
                fetch = True
            elif prefix.is_known and prefix.read_bytes and self._probe_is_due():
                prefix = self._start_probe(request_id, num_local_tokens, prefix)
                fetch = True
        num_tokens = num_prompt_tokens - (prefix.end if fetch else num_local_tokens)
        read_bytes = prefix.read_bytes if fetch else 0.0
        now = time.monotonic()
        self._waiting[request_id] = _WaitingRequest(
            num_prompt_tokens, num_tokens, read_bytes, None if fetch else now
        )
        self._decisions.append((now, num_tokens, read_bytes))

        max_load_tokens = prefix.end - num_local_tokens if fetch else 0
        if fetch and self._window_groups:
            # The connector's lookup drops one token for these groups.
            max_load_tokens += 1
        req_status.max_load_tokens = max_load_tokens
        return True

    def _lookup_timed_out(self, req_status: "RequestOffloadState") -> bool:
        waiting_since = req_status.deferred_lookup_start_time
        return (
            waiting_since is not None
            and time.monotonic() - waiting_since > self._config.lookup_timeout_seconds
        )

    def _recompute_early(
        self, req_status: "RequestOffloadState", best_case: _StoredPrefix
    ) -> bool:
        """Whether recomputing wins even if all that may be stored is stored. Then
        there is no need to wait for the answer of the storage."""
        request_id = req_status.req.request_id
        start = time.monotonic()
        if (
            # The first lookup only asks the storage.
            req_status.deferred_lookup_start_time is None
            or self._num_initial_fetches < _NUM_INITIAL_FETCHES
            or start < self._next_early_check.get(request_id, start)
        ):
            return False
        num_local_tokens = req_status.num_locally_computed_tokens
        if not self._should_fetch(
            req_status.req.num_prompt_tokens, num_local_tokens, best_case
        ):
            return True
        end = time.monotonic()
        self._next_early_check[request_id] = (
            end + (end - start) / _MAX_EARLY_CHECK_SHARE
        )
        return False

    def _probe_is_due(self) -> bool:
        """The storage speed is measured from the controller's own fetches. Without
        them it would keep its last value, even if the storage is faster now."""
        if any(request.ready_at is None for request in self._waiting.values()):
            return False
        idle_since = max(self._storage.idle_since(), self._last_probe)
        wait = _PROBE_AFTER_S * self._probe_backoff
        return time.monotonic() - idle_since >= wait

    def _start_probe(
        self, request_id: str, num_local_tokens: int, prefix: _StoredPrefix
    ) -> _StoredPrefix:
        """Return the part of the prefix to read: about _PROBE_BYTES."""
        self._probe_backoff = min(_MAX_PROBE_BACKOFF, 2 * self._probe_backoff)
        self._last_probe = time.monotonic()
        self._storage.start_probe(request_id)
        if self._window_groups:
            return prefix  # can resume only at its end
        chunk_bytes = len(self._group_configs) * self._storage_tier.block_size_bytes
        num_chunks = math.ceil(_PROBE_BYTES / chunk_bytes)
        start = num_local_tokens // self._tokens_per_chunk
        end = (start + num_chunks) * self._tokens_per_chunk
        if end >= prefix.end:
            return prefix
        return _StoredPrefix(end, float(num_chunks * chunk_bytes))

    def _find_stored_prefix(self, req_status: "RequestOffloadState") -> _StoredPrefix:
        """Find how much of the prompt is stored, without loading anything."""
        num_local_tokens = req_status.num_locally_computed_tokens
        # The last prompt token is always computed, to sample the next one.
        end = (req_status.req.num_prompt_tokens - 1) // self._tokens_per_chunk
        start = num_local_tokens // self._tokens_per_chunk
        context = req_status.req_context
        in_cpu: set[int] = set()

        def prefix(boundary: int, is_known: bool) -> _StoredPrefix:
            tokens = boundary * self._tokens_per_chunk
            if tokens - num_local_tokens < self._tokens_per_chunk:
                return _StoredPrefix(num_local_tokens, 0.0, is_known)
            num_chunks = 0
            for group in self._group_configs:
                window = group.load_window_size_in_chunks(tokens)
                first = start if window is None else max(start, boundary - window)
                num_chunks += len(set(range(first, boundary)) - in_cpu)
            read_bytes = float(num_chunks * self._storage_tier.block_size_bytes)
            return _StoredPrefix(tokens, read_bytes, is_known)

        keys = req_status.group_states[self._prefix_group].offload_keys
        boundary = start
        pending = False
        for i in range(start, end):
            result, is_in_cpu = self._inspect(keys[i], context)
            if result is LookupResult.MISS:
                break
            if is_in_cpu:
                in_cpu.add(i)
            pending |= result is LookupResult.RETRY
            boundary = i + 1

        if pending:
            return prefix(end, is_known=False)
        if self._window_groups:
            boundary = self._last_window_boundary(req_status, start, boundary)
        return prefix(boundary, is_known=True)

    def _last_window_boundary(
        self, req_status: "RequestOffloadState", start: int, end: int
    ) -> int:
        """Return the last chunk boundary stored in all window groups: they can
        resume only there. An unanswered lookup counts as stored: the connector
        waits for the answer before it loads."""
        for boundary in range(end, start, -1)[: _MAX_BOUNDARY_LOOKBACK_CHUNKS + 1]:
            if all(
                self._inspect(
                    req_status.group_states[group].offload_keys[boundary - 1],
                    req_status.req_context,
                )[0]
                is not LookupResult.MISS
                for group in self._window_groups
            ):
                return boundary
        return start

    def _inspect(
        self, key: OffloadKey, context: ReqContext
    ) -> tuple[LookupResult, bool]:
        """Look up a chunk without loading it. Returns HIT, MISS or RETRY, and
        whether the chunk is in CPU memory or on its way there."""
        if self._primary_tier.lookup(key, context) is not LookupResult.MISS:
            return LookupResult.HIT, True
        tier = self._storage_tier
        if not context.load_tier_filter.allows(tier.medium, tier.locality):
            return LookupResult.MISS, False
        return tier.lookup(key, context), False

    def _should_fetch(
        self, num_prompt_tokens: int, num_local_tokens: int, prefix: _StoredPrefix
    ) -> bool:
        """Compare the two futures: this request fetches, or it recomputes."""
        now = time.monotonic()
        while self._decisions and self._decisions[0][0] < now - RATE_WINDOW_S:
            self._decisions.popleft()

        # When does each waiting read complete, with and without this one?
        queue = self._storage.queue(
            {
                request_id: request.read_bytes
                for request_id, request in self._waiting.items()
                if request.ready_at is None
            }
        )
        reads = [Read(0.0, size) for _, size in queue]
        own_read = Read(0.0, prefix.read_bytes)
        speed = self._storage.bytes_per_second()
        max_concurrent = self._storage.max_concurrent_reads(
            [read.num_bytes for read in (*reads, own_read)]
        )
        read_arrivals = self._arrivals([d[2] for d in self._decisions if d[2]])
        *others_if_fetch, own_landing = simulate_reads(
            [*reads, own_read], speed, max_concurrent, read_arrivals
        )
        others_if_recompute = simulate_reads(
            reads, speed, max_concurrent, read_arrivals
        )

        # When does each waiting prefill complete?
        request_ids = [request_id for request_id, _ in queue]
        copy_seconds = self._gpu.copy_seconds()
        fetch_seconds = self._total_prefill_time(
            dict(zip(request_ids, others_if_fetch)),
            Prefill(
                num_prompt_tokens - prefix.end, own_landing + copy_seconds, prefix.end
            ),
        )
        recompute_seconds = self._total_prefill_time(
            dict(zip(request_ids, others_if_recompute)),
            Prefill(num_prompt_tokens - num_local_tokens, 0.0, num_local_tokens),
        )
        logger.debug(
            "Prefix of %d tokens, %d bytes: %.3f s to fetch, %.3f s to recompute",
            prefix.end,
            prefix.read_bytes,
            fetch_seconds,
            recompute_seconds,
        )
        return fetch_seconds <= recompute_seconds

    def _arrivals(self, sizes: list) -> Arrivals | None:
        """Expect the recent rate and mean size to continue."""
        if len(sizes) < _MIN_ARRIVALS or sum(sizes) < len(sizes):
            return None
        return Arrivals(sum(sizes) / len(sizes), RATE_WINDOW_S / len(sizes))

    def _total_prefill_time(self, landings: dict[str, float], own: Prefill) -> float:
        """Sum of the prefill finish times of all waiting requests and this one."""
        now = time.monotonic()
        ready_times = [
            request.ready_at
            for request in self._waiting.values()
            if request.ready_at is not None
        ]
        speed = self._gpu.tokens_per_second(ready_times)
        copy_seconds = self._gpu.copy_seconds()
        prefills = []
        for request_id, request in self._waiting.items():
            num_tokens = request.num_tokens
            ready_in = 0.0
            if request.ready_at is None:
                ready_in = landings.get(request_id, 0.0) + copy_seconds
            elif speed is not None:
                # The ready requests share the GPU.
                progress = speed * (now - request.ready_at) / len(ready_times)
                num_tokens = int(max(0, num_tokens - progress))
            if num_tokens:
                position = request.num_prompt_tokens - num_tokens
                prefills.append(Prefill(num_tokens, ready_in, position))

        positions = sorted(prefill.position for prefill in prefills)
        step_time = self._gpu.step_time() or StepTime(
            0.0, speed or self._config.initial_prefill_tokens_per_second, 0.0
        )
        return sum(
            simulate_prefills(
                [*prefills, own],
                step_time,
                self._max_step_tokens,
                self._max_request_tokens,
                self._arrivals([d[1] for d in self._decisions]),
                positions[len(positions) // 2] if positions else 0,
            )
        )
