# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TieringOffloadingManager: Multi-tier KV cache offloading orchestrator.

This manager coordinates between a CPU primary tier (with direct GPU access)
and zero or more secondary tiers (Storage, Network, etc.) to provide
hierarchical KV cache offloading.

Key Design Principles:
1. Always offload to all tiers — When a chunk is stored to the primary tier,
   it is cascaded to ALL secondary tiers
2. Primary tier is the gateway — Secondary tiers cannot access GPU memory
   directly; all data flows through the CPU primary tier
3. Staged promotion — Chunks in secondary tiers must be promoted to the
   primary tier before GPU can access them
4. Transparent retry mechanism — Return None from lookup() to signal
   "data is being promoted, try later"
5. ref_cnt as eviction protection — primary.prepare_read() increments ref_cnt,
   protecting chunks from eviction until complete_read() is called
"""

import os
import time
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from typing_extensions import override

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
)
from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    LoadStoreSpec,
    LookupResult,
    OffloadingEvent,
    OffloadingManager,
    OffloadKey,
    OffloadPolicy,
    PrepareStoreOutput,
    ReqContext,
    RequestOffloadingContext,
    ScheduleEndContext,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.tiering.base import (
    JobId,
    JobResult,
    ParentManager,
    SecondaryTierManager,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.metrics import TieringMetricsTracker
from vllm.v1.kv_offload.tiering.routing_policy import (
    FixedWeightConfig,
    RoutingAction,
    RoutingContext,
    RoutingDecision,
    RoutingEstimate,
    decide_route,
)

logger = init_logger(__name__)

# study step 6 v3: mirror of the retention-mask flag in cpu/manager.py.
# Under the mask the primary (CPU) tier is write-through staging only.
_ALWAYS_FROM_STORAGE = os.environ.get("TIERING_ALWAYS_FROM_STORAGE", "").lower() in (
    "1",
    "true",
    "yes",
)
# study step 6 v7.19: log a lookup key unresolved for longer than this
_STUDY_STUCK_S = float(os.environ.get("QBENCH_STUCK_LOOKUP_S", "60"))
# take a ready, unread staging chunk from a live owner that is not waiting on
# storage after this many seconds (deadlock breaker)
_STUDY_STEAL_S = float(os.environ.get("QBENCH_FOREIGN_STEAL_S", "5"))
# study step 6 v7.21: a successful store corrects a cached "not there" verdict
_STUDY_STORE_CONFIRMS = os.environ.get("QBENCH_STORE_CONFIRMS_LOOKUP", "1").lower() not in ("0", "false", "no")
# study step 6 v7.22: requests waiting for a chunk while it is read from storage share that read
_STUDY_SHARE = os.environ.get("QBENCH_SHARE_PROMOTION", "1").lower() not in ("0", "false", "no")
_STUDY_HOLD_MAX_S = float(os.environ.get("QBENCH_SHARE_HOLD_MAX_S", "60"))


@dataclass
class PendingPromotion:
    """Accumulator for chunks awaiting submit_load() for one (tier, request)."""

    req_context: ReqContext
    keys: list[OffloadKey] = field(default_factory=list)
    chunk_ids: list[int] = field(default_factory=list)


@dataclass(slots=True)
class RequestState:
    req_context: ReqContext
    pending_primary_stores: int = 0
    is_finished: bool = False
    request_level_tiers: set[int] | None = None
    pending_cascade_keys: list[OffloadKey] = field(default_factory=list)
    routing_attempt_id: int = 0
    routing_context: RoutingContext | None = None
    routing_config: FixedWeightConfig | None = None
    routing_supported: bool | None = None
    routing_decision: RoutingDecision | None = None

    def invalidate_routing(self) -> None:
        self.routing_attempt_id += 1
        self.routing_context = None
        self.routing_config = None
        self.routing_supported = None
        self.routing_decision = None


class JobMetadata(NamedTuple):
    transfer_job: TransferJob
    tier_idx: int
    routing_attempt_id: int = -1


class LookupProbe(NamedTuple):
    """Metadata observation, not permission to load KV into the GPU.

    A secondary HIT is existence evidence only; it may become stale. A None
    tier_idx denotes the primary tier or no matching secondary tier.
    """

    result: LookupResult
    tier_idx: int | None = None


class CPUPrimaryTierOffloadingManager(CPUOffloadingManager):
    """CPUOffloadingManager with a primary/secondary transfer interface.

    The inherited prepare_store/complete_store/prepare_load/complete_load are the
    GPU-facing OffloadingManager interface. These aliases expose the same operations
    from the secondary tier perspective, where read/write refers to secondary
    accessing primary. This avoids confusion when reading TieringOffloadingManager
    code (e.g. calling prepare_load inside a cascade/store path would be misleading).
    """

    def __init__(
        self,
        num_chunks: int,
        mmap_region: SharedOffloadRegion,
        cache_policy: str = "lru",
        cache_policy_module_path: str | None = None,
        enable_events: bool = False,
    ):
        super().__init__(
            num_chunks=num_chunks,
            cache_policy=cache_policy,
            cache_policy_module_path=cache_policy_module_path,
            enable_events=enable_events,
        )
        self._mmap_region = mmap_region
        # read/write is for CPU<->secondary transfers,
        # load/store is for CPU<->GPU transfers.
        # These aliases avoid calling prepare_load inside a store path.
        self.complete_read = self.complete_load
        self.prepare_write = self.prepare_store
        self.complete_write = self.complete_store

        self._kv_memoryview = mmap_region.create_kv_memoryview()

    def prepare_read(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> LoadStoreSpec:
        """Pin chunks for a CPU-to-secondary transfer.

        Cascade reads are implementation details of tiering, not additional
        request accesses, so they must not alter request-scoped recency.
        """
        return self._prepare_load(keys, req_context, record_access=False)

    def get_kv_memoryview(self) -> memoryview:
        """Return the memoryview over the primary tier's KV cache buffer.

        The view has shape (num_chunks, row_stride_bytes) and is backed by the
        SharedOffloadRegion mmap.  Secondary tiers address chunk *c* as
        ``view[c]``.
        """
        return self._kv_memoryview

    @override
    def shutdown(self) -> None:
        super().shutdown()
        self._kv_memoryview.release()
        self._mmap_region.cleanup()


class _SecondaryTierFacingParent(ParentManager):
    """Wrapper that implements ParentManager by delegating to the
    TieringOffloadingManager with exclude_tier_idx set to the origin tier."""

    __slots__ = ("_m", "_origin_idx")

    def __init__(
        self,
        manager: "TieringOffloadingManager",
        tier_idx: int,
    ):
        self._m = manager
        self._origin_idx = tier_idx

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        return self._m.on_new_request(req_context, exclude_tier_idx=self._origin_idx)

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        return self._m.lookup(key, req_context, exclude_tier_idx=self._origin_idx)

    def create_store_job(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> TransferJob:
        return self._m.create_store_job(keys, req_context, self._origin_idx)

    def on_request_finished(self, req_context: ReqContext) -> None:
        return self._m.on_request_finished(
            req_context, exclude_tier_idx=self._origin_idx
        )


class TieringOffloadingManager(OffloadingManager):
    """Orchestrates multi-tier KV cache offloading.

    This manager coordinates between a CPU primary tier (with direct GPU access)
    and zero or more secondary tiers (Storage, Network, etc.) to provide
    hierarchical KV cache offloading.

    Key internal state:
      - Minimal state tracking; relies on secondary tiers to report completion
        via get_finished_jobs()
      - Secondary tiers return JobResult objects containing all necessary
        information
      - job_id_counter: monotonically increasing counter for job IDs
    """

    def __init__(
        self,
        primary_tier: CPUPrimaryTierOffloadingManager,
        secondary_tiers: list[SecondaryTierManager] | None = None,
    ):
        """Initialize the TieringOffloadingManager.

        Args:
            primary_tier: The primary tier manager (CPU-based).
            secondary_tiers: List of secondary tier managers (e.g., Storage,
                            Network). Can be None or empty list.

        """
        self.primary_tier: CPUPrimaryTierOffloadingManager = primary_tier
        self.secondary_tiers = secondary_tiers or []

        self._job_observer: Callable[[str, dict], None] | None = None
        self._job_id_counter: int = 0
        # Job tracking: maps job_id to metadata for all in-flight transfers.
        # TransferJob.is_promotion distinguishes direction:
        #   True:  secondary → primary (promotion)
        #   False: primary → secondary (cascade)
        self._jobs: dict[JobId, JobMetadata] = {}
        primary_view = self.primary_tier.get_kv_memoryview()
        assert primary_view.strides is not None
        self._metrics = TieringMetricsTracker(
            tier_types=[tier.tier_type for tier in self.secondary_tiers],
            num_primary_chunks=self.primary_tier._num_chunks,
            primary_chunk_size=primary_view.strides[0],
        )

        # Pending promotion requests accumulated during lookup() calls; flushed
        # as one batched submit_load() per (tier, request) in on_schedule_end().
        # Outer key: tier index. Inner key: req_context.req_id — the same ReqContext
        # object is reused for all chunk lookups of a given request per engine step.
        self._pending_load_submissions: dict[int, dict[str, PendingPromotion]] = {}

        # Gate for once-per-step execution of _maybe_process_finished_jobs().
        # Reset at the end of each step in on_schedule_end().
        self._processed_jobs_this_step: bool = False

        # Keys that were promoted from secondary tiers and are now ready in
        # primary. Used to distinguish post-promotion hits (expected) from
        # cached hits (unexpected when TIERING_ALWAYS_FROM_STORAGE is set).
        self._promoted_keys: set[OffloadKey] = set()
        # study step 6 v7.10: promoted chunk -> requesting request, and back.
        self._promoted_owner: dict[OffloadKey, str] = {}
        self._promoted_by_req: dict[str, set[OffloadKey]] = {}
        # study step 6 v7.19: key -> [kind, first_seen, last_logged]
        self._study_stuck: dict[OffloadKey, list] = {}
        self._study_orphans_dropped: int = 0
        self._study_taken_from_owner: int = 0
        # study step 6 v7.21
        self._study_verdicts_fixed: int = 0
        self._study_verdicts_reprobed: int = 0
        # study step 6 v7.22 (see codepl_v722_patch.py)
        # key -> requests that asked for it while its storage read is in flight
        self._study_promo_waiters: dict[OffloadKey, set[str]] = {}
        self._study_req_waiting: dict[str, set[OffloadKey]] = {}
        # key -> [members still to load it, time the hold started, a ReqContext for the release]
        self._study_group: dict[OffloadKey, list] = {}
        self._study_req_groups: dict[str, set[OffloadKey]] = {}
        self._study_share_jobs: int = 0
        self._study_share_chunks: int = 0
        self._study_share_extra_loads: int = 0
        self._study_holds_released: int = 0
        self._study_holds_expired: int = 0

        # Per-request state for prepared GPU->primary stores and finalization.
        # Secondary tiers are finalized only after pending primary stores reach
        # complete_store(), since complete_store() can still submit cascades.
        self._req_state: dict[str, RequestState] = {}

        # Cached ParentManager wrappers for each secondary tier.
        self._tier_parents: dict[SecondaryTierManager, _SecondaryTierFacingParent] = {
            tier: _SecondaryTierFacingParent(self, tier_idx)
            for tier_idx, tier in enumerate(self.secondary_tiers)
        }

        self._tier_index: dict[SecondaryTierManager, int] = {
            tier: i for i, tier in enumerate(self.secondary_tiers)
        }

    @property
    def _transfer_jobs(self) -> dict[JobId, JobMetadata]:
        return self._jobs

    def _next_job_id(self) -> JobId:
        """Generate a unique job ID for async transfer tracking."""
        job_id = self._job_id_counter
        self._job_id_counter += 1
        return job_id

    def set_job_observer(self, observer: Callable[[str, dict], None]) -> None:
        """Attach an opt-in scheduler-clock observer before any admissions."""
        if self._req_state or self._jobs or self._job_observer is not None:
            raise ValueError("Attach job observer before admissions, once")
        if not callable(observer):
            raise ValueError("Job observer must be callable")
        self._job_observer = observer

    def _observe_promotion(
        self, event: str, metadata: JobMetadata, result: JobResult | None = None
    ) -> None:
        job = metadata.transfer_job
        if self._job_observer is None or not job.is_promotion:
            return
        payload = {
            "request_id": job.req_context.req_id,
            "attempt_id": metadata.routing_attempt_id,
            "job_id": job.job_id,
            "tier_idx": metadata.tier_idx,
            "keys": [key.hex() for key in job.keys],
            "logical_bytes": len(job.keys)
            * self.primary_tier.get_kv_memoryview().strides[0],
        }
        if result is not None:
            payload.update(
                success=result.success,
                successful_keys=[
                    key.hex()
                    for key in (
                        job.keys if result.success else result.successful_keys or ()
                    )
                ],
                readiness_qualified=False,
            )
        self._job_observer(event, payload)

    def _register_job(self, transfer_job: TransferJob, tier_idx: int) -> None:
        state = self._req_state.get(transfer_job.req_context.req_id)
        attempt = state.routing_attempt_id if state is not None else -1
        job_metadata = JobMetadata(transfer_job, tier_idx, attempt)
        self._jobs[transfer_job.job_id] = job_metadata
        self._metrics.on_job_registered(job_metadata)
        self._observe_promotion("storage_load_registered", job_metadata)

    def _pop_job(self, job_id: JobId) -> JobMetadata | None:
        return self._jobs.pop(job_id, None)

    def _maybe_process_finished_jobs(self):
        """Poll secondary tiers for completed jobs (at most once per step).

        Guarded by _processed_jobs_this_step: the first call in an engine step
        does the actual polling; subsequent calls are no-ops. The flag is reset
        in on_schedule_end() at the end of each step.
        """
        if self._processed_jobs_this_step:
            return
        self._processed_jobs_this_step = True
        self._process_finished_jobs()

    def _complete_promotion(
        self, job_metadata: JobMetadata, completed_job: JobResult
    ) -> None:
        transfer_job = job_metadata.transfer_job
        successful_keys = completed_job.successful_keys
        failed_keys: Collection[OffloadKey]
        if completed_job.success:
            successful_keys = transfer_job.keys
            failed_keys = ()
        elif successful_keys:
            failed_keys_set = set(transfer_job.keys)
            assert failed_keys_set.issuperset(successful_keys), (
                f"Finished promotion job_id {completed_job.job_id} "
                "reported unknown successful keys"
            )
            failed_keys_set.difference_update(successful_keys)
            failed_keys = failed_keys_set
        else:
            successful_keys = ()
            failed_keys = transfer_job.keys

        if successful_keys:
            self.primary_tier.complete_write(
                successful_keys,
                transfer_job.req_context,
                True,
            )
        if failed_keys:
            self.primary_tier.complete_write(
                failed_keys,
                transfer_job.req_context,
                False,
            )

    def _process_finished_jobs(self):
        """Unconditionally poll all secondary tiers for completed jobs.

        This method:
        1. Calls get_finished_jobs() on each secondary tier
        2. For completed stores (primary→secondary): calls primary.complete_read()
           to decrement ref_cnt
        3. For completed loads (secondary→primary): calls primary.complete_write()
           to make chunks available
        """
        for i, tier in enumerate(self.secondary_tiers):
            for completed_job in tier.get_finished_jobs():
                job_id = completed_job.job_id
                job_metadata = self._pop_job(job_id)
                assert job_metadata is not None, (
                    f"Finished job_id {job_id} from tier #{i}"
                    f" ({tier.tier_type}) not in _jobs"
                )
                assert job_metadata.tier_idx == i, (
                    f"Finished job_id {job_id} reported by tier #{i}"
                    f" but belongs to tier #{job_metadata.tier_idx}"
                )
                transfer_job = job_metadata.transfer_job
                self._metrics.on_job_finished(job_metadata, completed_job)

                if transfer_job.is_promotion:
                    # secondary→primary transfer (promotion) completed.
                    # Make chunks available in primary tier.
                    self._complete_promotion(job_metadata, completed_job)
                    # study step 6 v7.22: form the groups (or just clear the waiters)
                    self._study_promotion_done(transfer_job, bool(completed_job.success))
                    if completed_job.success:
                        # fix_manager correction: JobMetadata is a NamedTuple
                        # without .keys; read them off the wrapped transfer job.
                        self._promoted_keys.update(job_metadata.transfer_job.keys)
                        _owner = job_metadata.transfer_job.req_context.req_id
                        # study step 6 v7.22: if the reader ended while its read was in
                        # flight, record no owner (its on_request_finished already ran and
                        # could never clear it; others would wait on a dead owner until
                        # the 5 s breaker). Ownerless chunks go to the first taker or are
                        # removed as orphans.
                        if self._study_alive(_owner):
                            _owned = self._promoted_by_req.setdefault(_owner, set())
                            for _k in job_metadata.transfer_job.keys:
                                self._promoted_owner[_k] = _owner
                                _owned.add(_k)
                    self._observe_promotion(
                        "storage_load_completed", job_metadata, completed_job
                    )
                else:
                    # primary→secondary transfer completed.
                    # Decrement ref_cnt on primary chunks.
                    self.primary_tier.complete_read(
                        transfer_job.keys, transfer_job.req_context
                    )
                    if completed_job.success:
                        self._update_backpressure(tier, job_metadata, completed_job)
                        # study step 6 v7.21: the files exist now
                        self._study_confirm_stored(tier, transfer_job)

    def _should_store_to_tier(
        self, tier: SecondaryTierManager, num_blocks: int
    ) -> bool:
        detector = tier.bp_detector
        if detector is None:
            return True
        return detector.should_store(num_blocks)

    def _update_backpressure(
        self,
        tier: SecondaryTierManager,
        job_metadata: JobMetadata,
        completed_job: JobResult,
    ) -> None:
        detector = tier.bp_detector
        if detector is None:
            return
        was_under_pressure = detector.is_under_pressure()
        tj = job_metadata.transfer_job
        num_bytes = (
            completed_job.transfer_bytes
            if completed_job.transfer_bytes is not None
            else len(tj.keys) * tier.block_size_bytes
        )
        detector.update(tj.submit_time, num_bytes)
        if detector.is_under_pressure() != was_under_pressure:
            tier_idx = self._tier_index[tier]
            logger.info(
                "Tier #%d (%s) back-pressure %s (stats=%s)",
                tier_idx,
                tier.tier_type,
                "activated" if detector.is_under_pressure() else "cleared",
                detector.stats,
            )

    def get_routing_attempt_id(self, req_context: ReqContext) -> int:
        return self._req_state[req_context.req_id].routing_attempt_id

    def decide_request_route(
        self,
        req_context: ReqContext,
        context: RoutingContext,
        estimate: RoutingEstimate | None,
        config: FixedWeightConfig,
        *,
        now: float,
        supported_path: bool,
    ) -> RoutingDecision:
        """Latch a decision without reserving slots or submitting payload I/O.

        Call after candidate discovery. Repeated polls return the same decision;
        changed geometry or configuration requires a new admission attempt.
        Native lookup remains responsible for committing and verifying readiness.
        """
        state = self._req_state[req_context.req_id]
        if (
            state.is_finished
            or context.request_id != req_context.req_id
            or context.attempt_id != state.routing_attempt_id
        ):
            raise ValueError("Routing context does not identify an active attempt")
        if state.routing_decision is not None:
            if (
                context != state.routing_context
                or config != state.routing_config
                or supported_path != state.routing_supported
            ):
                raise ValueError("Routing inputs changed within a latched attempt")
            return state.routing_decision
        decision = decide_route(
            context, estimate, config, now=now, supported_path=supported_path
        )
        state.routing_context = context
        state.routing_config = config
        state.routing_supported = supported_path
        state.routing_decision = decision
        return decision

    def inspect_lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupProbe:
        """Discover a chunk without reserving space or initiating promotion.

        Existing completion polling and metadata queries may progress. The caller
        must keep the observation private until a separate decision and native
        ready-prefix lookup. Native on_schedule_end flushes asynchronous probes.
        """
        self._maybe_process_finished_jobs()
        primary_hit = self.primary_tier.lookup(key, req_context)
        if primary_hit in (LookupResult.HIT, LookupResult.HIT_PENDING):
            return LookupProbe(primary_hit)

        pending = False
        for i, tier in enumerate(self.secondary_tiers):
            if not req_context.load_tier_filter.allows(tier.medium, tier.locality):
                continue
            result = tier.lookup(key, req_context)
            if result is LookupResult.HIT:
                return LookupProbe(result, i)
            pending |= result in (LookupResult.RETRY, LookupResult.HIT_PENDING)
        return LookupProbe(LookupResult.RETRY if pending else LookupResult.MISS)

    @override
    def lookup(
        self,
        key: OffloadKey,
        req_context: ReqContext,
        *,
        exclude_tier_idx: int | None = None,
    ) -> LookupResult:
        """Check whether a single chunk is offloaded and ready.

        Algorithm:
            1. Process any completed async jobs first.
            2. Query primary tier — short-circuit on hit or in-flight.
            3. On primary miss, query secondary tiers — stop on first
               hit and initiate promotion.

        Args:
            key: Chunk hash to look up.
            req_context: Per-request context.
            exclude_tier_idx: Skip this tier index during the lookup.

        Returns:
            HIT       — chunk is ready in the primary tier.
            HIT_PENDING — chunk found but not yet readable (write
                        in-flight on the primary tier).
            RETRY     — promotion started or a secondary tier is busy.
            MISS      — chunk not found in any tier, or primary is full
                        and cannot accept a promotion.

        """
        # Poll first so a promotion that finished since the last call is
        # already reflected as HIT (not stale HIT_PENDING/MISS) below, and
        # so chunks freed by cascade or promotion completions are evictable
        # in time for a promotion this lookup may initiate.
        self._maybe_process_finished_jobs()

        state = self._req_state.get(req_context.req_id)
        if (
            state is not None
            and state.routing_decision is not None
            and state.routing_decision.action is RoutingAction.DIRECT
        ):
            return LookupResult.MISS

        start_time = time.monotonic()
        primary_hit = self.primary_tier.lookup(key, req_context)
        lookup_duration = time.monotonic() - start_time
        self._metrics.on_lookup(
            req_context,
            key,
            self._metrics.primary_tier_label,
            primary_hit,
            lookup_duration,
        )
        if primary_hit is LookupResult.HIT and key in self._study_group:
            # study step 6 v7.22: this copy is held for the requests that waited
            # for its storage read. Members load it; everyone else waits for
            # the release (then reads it from storage again).
            if req_context.req_id in self._study_group[key][0]:
                self._promoted_keys.discard(key)
                self._study_stuck.pop(key, None)
                return LookupResult.HIT
            self._study_note_stuck("foreign", key, req_context)
            return LookupResult.HIT_PENDING
        if primary_hit is LookupResult.HIT:
            if key in self._promoted_keys:
                self._promoted_keys.discard(key)
                # study step 6 v7.19 (B): the taker owns an ownerless chunk
                if key not in self._promoted_owner:
                    self._promoted_owner[key] = req_context.req_id
                    self._promoted_by_req.setdefault(
                        req_context.req_id, set()
                    ).add(key)
                self._study_stuck.pop(key, None)
                return LookupResult.HIT
            if self._promoted_owner.get(key) == req_context.req_id:
                # study step 6 v7.10: the requesting request's OWN promoted
                # chunk stays a HIT on every re-walk. A walk that already saw
                # (and discarded) it can defer on a later key (a second
                # promotion job still in flight, a RETRY); before v7.10 the
                # next walk then read the chunk as foreign -> HIT_PENDING with
                # no holder to release it -> the request hung until FIFO
                # eviction (2026-11-27: ~20 of 25 clients lost per mixed cell,
                # the 1-token fetch cell stalled in 2 min).
                self._study_stuck.pop(key, None)
                return LookupResult.HIT
            if _ALWAYS_FROM_STORAGE:
                # study step 6 v3: CPU staging is never a read source under
                # the mask. A hit on a key outside this manager's promotion
                # bookkeeping is a foreign chunk (a GPU->CPU->storage store
                # cascade in flight, or another request's promotion
                # remnant). Do not serve it: report PENDING and let the
                # caller retry. The mask removes the chunk at ref_cnt 0
                # once its holder releases it, after which this lookup
                # takes the storage path. (Serving these was the
                # v4n_random 2026-11-25 leak: 5,105 P + 57,569 D
                # "TRUE CPU CACHE HIT" warnings in ~4 min of mixed
                # traffic; the midrun gate failed the cell.)
                # study step 6 v7.19 (A): a READY chunk at ref_cnt 0 with no
                # live owner has no holder that will ever release it. Remove
                # it and take the storage path below.
                if not self._study_drop_orphan(key, req_context):
                    self._study_note_stuck("foreign", key, req_context)
                    return LookupResult.HIT_PENDING
                primary_hit = LookupResult.MISS
        if primary_hit is LookupResult.HIT:
            logger.warning(
                "!!! TRUE CPU CACHE HIT (no promotion) key=%s !!!", key
            )
            return LookupResult.HIT
        if primary_hit is LookupResult.HIT_PENDING:
            # study step 6 v7.22: waiting for a storage read in flight -> a member of its group
            _ws = self._study_promo_waiters.get(key)
            if _ws is not None and req_context.req_id not in _ws:
                _ws.add(req_context.req_id)
                self._study_req_waiting.setdefault(req_context.req_id, set()).add(key)
            self._study_note_stuck("write_pending", key, req_context)
            return LookupResult.HIT_PENDING

        any_retry = False
        for i, tier in enumerate(self.secondary_tiers):
            if i == exclude_tier_idx:
                continue
            if not req_context.load_tier_filter.allows(tier.medium, tier.locality):
                continue
            labelvalues = self._metrics.tier_label(i)
            start_time = time.monotonic()
            result = tier.lookup(key, req_context)
            lookup_duration = time.monotonic() - start_time
            if result is LookupResult.HIT:
                self._metrics.on_lookup(
                    req_context,
                    key,
                    labelvalues,
                    result,
                    lookup_duration,
                )
                promoted = self._initiate_promotion(i, key, req_context)
                return LookupResult.MISS if not promoted else LookupResult.HIT_PENDING
            if result is LookupResult.RETRY:
                any_retry = True
            self._metrics.on_lookup(
                req_context,
                key,
                labelvalues,
                result,
                lookup_duration,
            )

        if any_retry:
            self._study_note_stuck("retry", key, req_context)
            return LookupResult.RETRY
        self._study_stuck.pop(key, None)
        return LookupResult.MISS

    # ---- study step 6 v7.22 helpers ---------------------------------------
    def _study_promotion_done(self, transfer_job, success: bool) -> None:
        """A storage read (promotion) of these keys has ended. For each key that other
        requests were waiting for, hold the staged copy for the group."""
        if not self._study_promo_waiters:
            return
        owner = transfer_job.req_context.req_id
        now = time.monotonic()
        grouped = extra = biggest = 0
        for key in transfer_job.keys:
            ws = self._study_promo_waiters.pop(key, None)
            if ws is None:
                continue
            for r in ws:
                s = self._study_req_waiting.get(r)
                if s is not None:
                    s.discard(key)
                    if not s:
                        del self._study_req_waiting[r]
            ws.discard(owner)
            if not success or not ws or key in self._study_group:
                continue  # nobody else waited (or the read failed): the v7.21 path
            chunk = self.primary_tier._policy.get(key)
            if chunk is None or not chunk.is_ready:
                continue
            members = set(ws)
            if self._study_alive(owner):
                members.add(owner)  # a reader that already ended must not hold the group open
            # the group's hold: one reference until every member is done
            self.primary_tier.prepare_read([key], transfer_job.req_context)
            self._study_group[key] = [members, now, transfer_job.req_context]
            for r in members:
                self._study_req_groups.setdefault(r, set()).add(key)
            grouped += 1
            extra += len(ws)
            biggest = max(biggest, len(members))
        if grouped:
            self._study_share_jobs += 1
            self._study_share_chunks += grouped
            self._study_share_extra_loads += extra
            n = self._study_share_jobs
            if n <= 20 or n % 200 == 0:
                logger.warning(
                    "STUDY v7.22 storage read shared: chunks=%d largest_group=%d reader=%s "
                    "total_jobs=%d total_chunks=%d total_extra_loads=%d holds_now=%d "
                    "released=%d expired=%d",
                    grouped, biggest, owner, n, self._study_share_chunks,
                    self._study_share_extra_loads, len(self._study_group),
                    self._study_holds_released, self._study_holds_expired,
                )

    def _study_alive(self, req_id: str) -> bool:
        st = self._req_state.get(req_id)
        return st is not None and not st.is_finished

    def _study_member_done(self, key: OffloadKey, req_id: str, req_context) -> None:
        """``req_id`` has loaded ``key`` (or has ended). Release the hold after the last member."""
        g = self._study_group.get(key)
        if g is None or req_id not in g[0]:
            return
        g[0].discard(req_id)
        s = self._study_req_groups.get(req_id)
        if s is not None:
            s.discard(key)
            if not s:
                del self._study_req_groups[req_id]
        if not g[0]:
            self._study_release_hold(key, expired=False)

    def _study_release_hold(self, key: OffloadKey, expired: bool) -> None:
        g = self._study_group.pop(key, None)
        if g is None:
            return
        for r in g[0]:
            s = self._study_req_groups.get(r)
            if s is not None:
                s.discard(key)
                if not s:
                    del self._study_req_groups[r]
        chunk = self.primary_tier._policy.get(key)
        if chunk is not None and chunk.is_ready and chunk.ref_cnt > 0:
            # drops the group's reference; under the mask the chunk is removed at ref_cnt 0
            self.primary_tier.complete_load([key], g[2])
        if expired:
            self._study_holds_expired += 1
        else:
            self._study_holds_released += 1

    def _study_expire_holds(self) -> None:
        """Safety net: no hold may outlive _STUDY_HOLD_MAX_S."""
        now = time.monotonic()
        old = [k for k, g in self._study_group.items() if now - g[1] > _STUDY_HOLD_MAX_S]
        for key in old:
            g = self._study_group[key]
            n = self._study_holds_expired
            if n < 50 or n % 100 == 0:
                logger.warning(
                    "STUDY v7.22 HOLD EXPIRED (forced release): key=%s age_s=%.0f "
                    "members_left=%s total_expired=%d",
                    key, now - g[1], sorted(g[0])[:5], n + 1,
                )
            self._study_release_hold(key, expired=True)

    # ---- study step 6 v7.21 helper ----------------------------------------
    def _study_confirm_stored(self, tier, transfer_job) -> None:
        """A store of these keys to ``tier`` just succeeded: correct any cached
        'not there' lookup verdict for them (see codepl_v721_patch.py)."""
        if not _STUDY_STORE_CONFIRMS:
            return
        lm = getattr(tier, "_lookup_manager", None)
        states = getattr(lm, "_lookup_state", None)
        if states is None:
            return
        fixed = reprobed = 0
        for key in transfer_job.keys:
            st = states.get(key)
            if st is None or st.result is True:
                continue
            phase = getattr(st.phase, "name", "")
            if phase == "RESOLVED":
                st.result = True
                fixed += 1
            elif phase == "IN_FLIGHT":
                # The probe left before the write finished and may come back
                # False. Supersede it: a new generation makes the old result
                # be ignored, and the key is probed again at the next flush.
                st.generation = lm._next_generation
                lm._next_generation += 1
                st.phase = type(st.phase).PENDING
                st.result = None
                lm._lookup_batch.append((key, transfer_job.req_context, st.generation))
                reprobed += 1
        if fixed or reprobed:
            before = self._study_verdicts_fixed
            self._study_verdicts_fixed += fixed
            self._study_verdicts_reprobed += reprobed
            if before < 20 or before // 100 != self._study_verdicts_fixed // 100 or reprobed:
                logger.warning(
                    "STUDY v7.21 stale lookup verdict corrected after store: "
                    "fixed=%d reprobed=%d request=%s total_fixed=%d total_reprobed=%d",
                    fixed, reprobed, transfer_job.req_context.req_id,
                    self._study_verdicts_fixed, self._study_verdicts_reprobed,
                )

    # ---- study step 6 v7.19 helpers ---------------------------------------
    def _study_drop_orphan(self, key: OffloadKey, req_context: ReqContext) -> bool:
        """Remove a READY, unreferenced, ownerless staging chunk. True if removed."""
        primary = self.primary_tier
        chunk = primary._policy.get(key)
        if chunk is None or not chunk.is_ready or chunk.ref_cnt != 0:
            return False
        owner = self._promoted_owner.get(key)
        if owner is not None:
            # (D) deadlock breaker: the owner is alive but has left this
            # ready chunk unread for _STUDY_STEAL_S while it has no storage
            # read of its own in flight or queued, so it is not waiting on
            # storage. With shared prefixes two requests can each own a
            # chunk the other needs; neither can ever load. Take the chunk
            # away from the owner; both sides re-read from storage.
            entry = self._study_stuck.get(key)
            if (
                entry is None
                or entry[0] != "foreign"
                or time.monotonic() - entry[1] < _STUDY_STEAL_S
                or any(
                    j.transfer_job.is_promotion
                    and j.transfer_job.req_context.req_id == owner
                    for j in self._jobs.values()
                )
                or any(owner in d for d in self._pending_load_submissions.values())
            ):
                return False
            del self._promoted_owner[key]
            owned = self._promoted_by_req.get(owner)
            if owned is not None:
                owned.discard(key)
            self._study_taken_from_owner += 1
            n = self._study_taken_from_owner
            if n <= 20 or n % 100 == 0:
                logger.warning(
                    "STUDY v7.19 staging chunk taken from idle owner: key=%s "
                    "owner=%s request=%s waited_s=%.1f total_taken=%d",
                    key, owner, req_context.req_id,
                    time.monotonic() - entry[1], n,
                )
        primary._policy.remove(key)
        primary._free_chunk(chunk)
        primary._num_evictable_cache_chunks -= 1
        assert primary._num_evictable_cache_chunks >= 0
        self._study_stuck.pop(key, None)
        if owner is not None:
            return True
        self._study_orphans_dropped += 1
        n = self._study_orphans_dropped
        if n <= 20 or n % 100 == 0:
            logger.warning(
                "STUDY v7.19 orphan staging chunk removed: key=%s request=%s "
                "total_removed=%d",
                key, req_context.req_id, n,
            )
        return True

    def _study_note_stuck(self, kind: str, key: OffloadKey, req_context: ReqContext) -> None:
        """Log a key that stays unresolved for longer than _STUDY_STUCK_S."""
        now = time.monotonic()
        entry = self._study_stuck.get(key)
        if entry is None or entry[0] != kind:
            if len(self._study_stuck) < 200_000:
                self._study_stuck[key] = [kind, now, 0.0]
            return
        if now - entry[1] < _STUDY_STUCK_S or now - entry[2] < 60.0:
            return
        entry[2] = now
        chunk = self.primary_tier._policy.get(key)
        owner = self._promoted_owner.get(key)
        logger.warning(
            "STUDY v7.19 stuck lookup: kind=%s key=%s request=%s age_s=%.0f "
            "chunk=%s ready=%s ref_cnt=%s in_promoted_keys=%s owner=%s "
            "owner_alive=%s jobs_in_flight=%d pending_promotions=%d",
            kind, key, req_context.req_id, now - entry[1],
            "present" if chunk is not None else "absent",
            getattr(chunk, "is_ready", None), getattr(chunk, "ref_cnt", None),
            key in self._promoted_keys, owner,
            owner in self._req_state if owner is not None else None,
            len(self._jobs),
            sum(len(v) for v in self._pending_load_submissions.values()),
        )

    def _initiate_promotion(
        self,
        tier_idx: int,
        key: OffloadKey,
        req_context: ReqContext,
    ) -> bool:
        """Queue a chunk for promotion from a secondary tier to the primary tier.

        Allocates space in the primary tier immediately (sets ref_cnt=-1 so
        subsequent lookups within the same step see the slot as in-flight),
        then defers the actual submit_load() call to _flush_pending_promotions()
        so all chunks queued during one engine step are submitted as a single
        batched job.

        Args:
            tier_idx: The secondary tier index to promote from
            key: Chunk to promote
            req_context: Per-request context forwarded to primary.prepare_write().

        Returns:
            True if promotion was initiated, False if primary tier is full.

        """
        # Allocate space in primary tier for promoted chunk.
        # Must happen immediately so primary.lookup() returns None (in-flight)
        # for this key on any subsequent lookup() call within the same step,
        # preventing duplicate promotion attempts.
        primary_write_result = self.primary_tier.prepare_write([key], req_context)

        if primary_write_result is None:
            # Primary tier is full; caller should treat the chunk as unavailable
            # rather than retrying indefinitely.
            self._metrics.on_promotion_allocation_failure()
            primary = self.primary_tier
            logger.warning(
                "CPU staging promotion allocation failed: request=%s "
                "capacity_chunks=%d free_chunks=%d evictable_chunks=%d "
                "write_pending_chunks=%d",
                req_context.req_id, primary._num_chunks,
                primary._get_num_free_chunks(),
                primary._num_evictable_cache_chunks,
                primary._num_write_pending_chunks,
            )
            return False

        store_spec = primary_write_result.store_spec
        assert isinstance(store_spec, CPULoadStoreSpec)
        # Defer submit_load to on_schedule_end(). Group by (tier, request) so
        # each request's chunks are submitted as one batched job per tier.
        tier_pending = self._pending_load_submissions.setdefault(tier_idx, {})
        ctx_id = req_context.req_id
        if ctx_id not in tier_pending:
            tier_pending[ctx_id] = PendingPromotion(
                keys=[], chunk_ids=[], req_context=req_context
            )
        entry = tier_pending[ctx_id]
        entry.keys.extend(primary_write_result.keys_to_store)
        entry.chunk_ids.extend(store_spec.chunk_ids)
        if _ALWAYS_FROM_STORAGE and _STUDY_SHARE:
            # study step 6 v7.22: a storage read of this key is now in flight
            self._study_promo_waiters[key] = set()
        return True

    def _flush_pending_promotions(self) -> None:
        """Submit one batched submit_load() per (tier, request).

        Called from on_schedule_end() at the end of each scheduler step,
        flushing all promotion requests deferred during lookup().
        """
        if not self._pending_load_submissions:
            return

        for tier_idx, pending_by_ctx in self._pending_load_submissions.items():
            tier = self.secondary_tiers[tier_idx]
            for entry in pending_by_ctx.values():
                job_id = self._next_job_id()
                job_metadata = TransferJob(
                    job_id=job_id,
                    keys=entry.keys,
                    chunk_ids=np.array(entry.chunk_ids, dtype=np.int32),
                    is_promotion=True,
                    req_context=entry.req_context,
                )
                self._register_job(job_metadata, tier_idx)
                tier.submit_load(job_metadata)

        self._pending_load_submissions.clear()

    @override
    def prepare_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> LoadStoreSpec:
        """Prepare chunks to be loaded from primary tier to GPU.

        Callers only pass keys already confirmed HIT by lookup() earlier this
        step.

        This increments ref_cnt on the chunks in the primary tier, protecting
        them from eviction during the transfer.

        Args:
            keys: Chunks to prepare for loading.
            req_context: Per-request context.

        Returns:
            LoadStoreSpec for reading from primary tier.

        """
        return self.primary_tier.prepare_load(keys, req_context)

    @override
    def touch(self, keys: Collection[OffloadKey], req_context: ReqContext):
        """Mark chunks as recently used in all tiers.

        Args:
            keys: Chunks to mark as recently used.
            req_context: Per-request context.

        """
        self.primary_tier.touch(keys, req_context)
        for tier in self.secondary_tiers:
            tier.touch(keys, req_context)

    @override
    def complete_load(self, keys: Collection[OffloadKey], req_context: ReqContext):
        """Mark chunks as done loading from primary tier to GPU.

        This decrements ref_cnt on the chunks in the primary tier, allowing
        them to be evicted again.

        Args:
            keys: Chunks that finished loading.
            req_context: Per-request context.

        """
        self.primary_tier.complete_load(keys, req_context)
        if self._study_group:
            # study step 6 v7.22: this request has loaded its shared chunks
            for _k in keys:
                self._study_member_done(_k, req_context.req_id, req_context)

    @override
    def prepare_store(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> PrepareStoreOutput | None:
        """Prepare chunks to be stored from GPU to primary tier.

        CRITICAL: This method calls _maybe_process_finished_jobs() FIRST to ensure
        that any completed async transfers have their ref_cnt decremented
        before the primary tier makes eviction decisions.

        For request-level tiers, chunks already present in the primary tier
        are immediately cascaded via submit_store().

        Args:
            keys: Chunks to prepare for storing.
            req_context: Per-request context.

        Returns:
            PrepareStoreOutput describing where to store chunks and what was
            evicted, or None if store cannot proceed.

        """
        # Step 1: Poll for completed async jobs FIRST
        # _process_finished_jobs() handles two kinds of completions here:
        #  - Cascade completions (store to a secondary tier, either a local
        #    cascade or a store job created for a remote requester via
        #    create_store_job()): decrements ref_cnt on the primary chunks
        #    that were read, making them evictable again once ref_cnt hits 0.
        #  - Promotion completions (secondary->primary loads): sets a
        #    not-yet-ready chunk's ref_cnt from -1 to 0 via complete_write(),
        #    making it evictable for the first time.
        # Both must be accounted for before the eviction decision below.
        self._maybe_process_finished_jobs()

        # Step 2: Store to primary tier (new chunks only).
        # Cascading of these newly-stored chunks to ALL secondary tiers
        # happens later in complete_store(), after the GPU→Primary transfer
        # completes.
        primary_result = self.primary_tier.prepare_store(keys, req_context)

        if primary_result is None:
            return None

        if primary_result.keys_to_store:
            state = self._req_state[req_context.req_id]
            state.pending_primary_stores += 1

        # Step 3: For request-level tiers, cascade chunks already in primary
        request_level_tiers = self._req_state[req_context.req_id].request_level_tiers
        if request_level_tiers:
            keys_to_store_set = set(primary_result.keys_to_store)
            keys_already_in_primary = tuple(
                k for k in keys if k not in keys_to_store_set
            )
            if keys_already_in_primary:
                self._cascade_existing_chunks_to_request_level_tiers(
                    keys_already_in_primary, req_context, request_level_tiers
                )

        return primary_result

    def _cascade_existing_chunks_to_request_level_tiers(
        self,
        keys: Sequence[OffloadKey],
        req_context: ReqContext,
        request_level_tiers: set[int],
    ) -> None:
        """For tiers that requested request-level policy, submit_store() for
        chunks that are already present in the primary tier.

        A key whose primary write is still in flight (HIT_PENDING) cannot be
        dropped: prepare_store already excluded it as present, and the
        scheduler advances past its chunk, so no path offers it again. Park it
        instead. MISS keys are dropped, since nothing is there to read.

        The primary tier resolves every key it holds, so RETRY cannot reach
        here. Parking on it would have no guarantee of ever draining, which is
        what makes parking HIT_PENDING safe, so it is rejected rather than
        guessed at.
        """
        state = self._req_state[req_context.req_id]
        ready_keys = []
        for key in keys:
            result = self.primary_tier.lookup(key, req_context)
            if result is LookupResult.HIT:
                ready_keys.append(key)
            elif result is LookupResult.HIT_PENDING:
                state.pending_cascade_keys.append(key)
            else:
                assert result is LookupResult.MISS, (
                    f"primary tier returned {result} for a cascade key"
                )
        if not ready_keys:
            return

        for tier_idx in request_level_tiers:
            tier = self.secondary_tiers[tier_idx]
            if not self._should_store_to_tier(tier, len(ready_keys)):
                continue
            job_metadata = self.create_store_job(ready_keys, req_context, tier_idx)
            tier.submit_store(job_metadata)

    def _flush_pending_cascades(self) -> None:
        """Retry request-level cascades parked on an in-flight primary write.

        A parked key always resolves, to HIT or to MISS, so the set drains and
        a request cannot be held from finalization forever.
        """
        for req_id, state in list(self._req_state.items()):
            if not state.pending_cascade_keys:
                continue
            assert state.request_level_tiers
            keys, state.pending_cascade_keys = state.pending_cascade_keys, []
            self._cascade_existing_chunks_to_request_level_tiers(
                keys, state.req_context, state.request_level_tiers
            )
            self._maybe_finalize_request(req_id)

    @override
    def complete_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        success: bool = True,
    ) -> None:
        """Mark chunks as done storing from GPU to primary tier.

        This is where secondary tier cascading happens — after chunks are
        confirmed to be in the primary tier, they are cascaded to ALL
        secondary tiers.

        For each secondary tier:
        1. Call primary.prepare_read() to get LoadStoreSpec AND increment
           ref_cnt (protecting chunks during async transfer)
        2. Call tier.submit_store() to start async transfer: primary→secondary
        3. Track the job in _store_jobs dictionary

        Args:
            keys: Chunks that finished storing.
            success: Whether the GPU→primary transfer succeeded.
            req_context: Per-request context forwarded to primary.prepare_read().

        """
        # Step 1: Complete store in primary tier (makes chunks loadable)
        self.primary_tier.complete_store(keys, req_context, success)

        if success:
            # Step 2: Cascade to ALL secondary tiers
            # For each secondary tier, call primary.prepare_read() to get the
            # LoadStoreSpec AND to increment ref_cnt (protecting chunks from
            # eviction during the async transfer). One prepare_read() call per
            # secondary tier.
            for tier_idx, tier in enumerate(self.secondary_tiers):
                if not self._should_store_to_tier(tier, len(keys)):
                    continue
                job_metadata = self.create_store_job(keys, req_context, tier_idx)
                tier.submit_store(job_metadata)

        # Note: The async transfers are now in flight. Their completion is
        # tracked via get_finished_jobs() / _maybe_process_finished_jobs().
        req_id = req_context.req_id
        state = self._req_state[req_id]
        assert state.pending_primary_stores > 0
        state.pending_primary_stores -= 1
        self._maybe_finalize_request(req_id)

    def create_store_job(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        tier_idx: int = 0,
    ) -> TransferJob:
        """Pin chunks in the primary tier and create a tracked store job.

        Calls prepare_read() to increment ref_cnt (protecting chunks
        from eviction during the async transfer), allocates a job ID,
        and registers the job in _jobs.

        The caller is responsible for the actual data transfer and
        reporting completion via get_finished_jobs().
        """
        primary_chunks_spec = self.primary_tier.prepare_read(keys, req_context)
        assert isinstance(primary_chunks_spec, CPULoadStoreSpec)
        job_id = self._next_job_id()
        job_metadata = TransferJob(
            job_id=job_id,
            keys=keys,
            chunk_ids=primary_chunks_spec.chunk_ids,
            is_promotion=False,
            req_context=req_context,
        )
        self._register_job(job_metadata, tier_idx)
        return job_metadata

    @override
    def on_new_request(
        self,
        req_context: ReqContext,
        *,
        exclude_tier_idx: int | None = None,
    ) -> RequestOffloadingContext:
        """Query each secondary tier for its offload policy preference.

        Returns REQUEST_LEVEL if ANY secondary tier wants request-level.
        Only stores REQUEST_LEVEL tier decisions for use in prepare_store.
        """
        state = RequestState(req_context=req_context)
        self._metrics.on_new_request(req_context)
        for tier_idx, tier in enumerate(self.secondary_tiers):
            if tier_idx == exclude_tier_idx:
                continue
            tier_ctx = tier.on_new_request(req_context)
            if tier_ctx.policy == OffloadPolicy.REQUEST_LEVEL:
                if state.request_level_tiers is None:
                    state.request_level_tiers = set()
                state.request_level_tiers.add(tier_idx)
        self._req_state[req_context.req_id] = state

        policy = (
            OffloadPolicy.REQUEST_LEVEL
            if state.request_level_tiers
            else OffloadPolicy.CHUNK_LEVEL
        )
        return RequestOffloadingContext(policy=policy)

    @override
    def on_request_finished(
        self,
        req_context: ReqContext,
        *,
        exclude_tier_idx: int | None = None,
    ) -> None:
        self.primary_tier.on_request_finished(req_context)
        # study step 6 v7.10: release this request's promotion ownership
        for _k in self._promoted_by_req.pop(req_context.req_id, ()):
            if self._promoted_owner.get(_k) == req_context.req_id:
                del self._promoted_owner[_k]
        # study step 6 v7.22: a request that ends leaves every wait list and group
        for _k in self._study_req_waiting.pop(req_context.req_id, ()):
            _ws = self._study_promo_waiters.get(_k)
            if _ws is not None:
                _ws.discard(req_context.req_id)
        for _k in list(self._study_req_groups.get(req_context.req_id, ())):
            self._study_member_done(_k, req_context.req_id, req_context)
        state = self._req_state[req_context.req_id]
        state.is_finished = True
        self._maybe_finalize_request(req_context.req_id, exclude_tier_idx)

    def _maybe_finalize_request(
        self,
        req_id: str,
        exclude_tier_idx: int | None = None,
    ) -> None:
        """Finalize secondary tiers once no more cascades can be submitted.

        Their finalization is delayed until pending GPU->primary stores
        finish, since those callbacks may still submit secondary stores.
        """
        state = self._req_state[req_id]
        if not state.is_finished:
            return
        if state.pending_primary_stores != 0:
            return
        if state.pending_cascade_keys:
            return

        for tier_idx, tier in enumerate(self.secondary_tiers):
            if tier_idx == exclude_tier_idx:
                continue
            tier.on_request_finished(state.req_context)
        self._metrics.on_request_finished(state.req_context)
        del self._req_state[req_id]

    @override
    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        """End-of-schedule hook: process finished jobs, flush deferred
        promotions, and reset the per-step gate.

        Called once per scheduler step from
        OffloadingConnectorScheduler.build_connector_meta().
        """
        for req_id in context.preempted_req_ids:
            state = self._req_state.get(req_id)
            if state is not None:
                state.invalidate_routing()

        # Catch-all poll: guarantees jobs are processed even on steps where
        # lookup()/prepare_store() were never called (e.g. no requests
        # scheduled but a tier still has_pending_work()).
        self._maybe_process_finished_jobs()
        if self._study_group:
            self._study_expire_holds()  # study step 6 v7.22 safety net

        for tier in self.secondary_tiers:
            tier.serve_external_requests(self._tier_parents[tier])

        # Reset the per-step gate AFTER serve_external_requests so that
        # lookup() calls within it skip redundant _process_finished_jobs().
        self._processed_jobs_this_step = False

        self._flush_pending_promotions()
        self._flush_pending_cascades()
        for tier in self.secondary_tiers:
            tier.on_schedule_end(context)

        for req_id in context.new_req_ids:
            state = self._req_state.get(req_id)
            if state is None:
                continue
            self._metrics.on_request_allocated(state.req_context)

    @override
    def has_pending_work(self) -> bool:
        # In-flight primary<->secondary transfers (pending promotions are
        # translated to transfer jobs in on_schedule_end), plus any work the
        # secondary tiers themselves still have outstanding.
        return (
            bool(self._jobs)
            or any(state.pending_cascade_keys for state in self._req_state.values())
            or any(tier.has_pending_work() for tier in self.secondary_tiers)
        )

    @override
    def take_events(self) -> Iterable[OffloadingEvent]:
        """Yield events owned by the primary and secondary tiers.

        Yields:
            New OffloadingEvents collected by each tier since the last call.

        """
        yield from self.primary_tier.take_events()
        for tier in self.secondary_tiers:
            yield from tier.take_events()

    @override
    def reset_cache(self) -> None:
        """Reset transfer bookkeeping and primary-tier cache.

        Called during sleep, weight update, or resume. Each secondary tier
        drains its in-flight transfers via drain_jobs() so no tier I/O is
        touching primary memory before the primary tier is reset. A stuck
        tier will block here visibly — preferable to silent corruption
        from reusing primary slots while a transfer is mid-copy.

        Secondary tiers are intentionally not reset: persistent stores
        (FS, network) keep their data across resets. Active request state is
        retained so those requests can continue after the reset; finished
        requests are finalized and removed.
        """
        for tier in self.secondary_tiers:
            tier.drain_jobs()
        # All tier I/O has stopped; consume their completion notifications
        # so manager bookkeeping is consistent before the primary reset.
        self._process_finished_jobs()
        assert not self._jobs

        # Deferred promotion submissions reserve primary slots that the
        # reset below invalidates; their submit_load() has not yet been
        # called so no tier I/O is touching that memory.
        self._pending_load_submissions.clear()
        self._promoted_keys.clear()
        self._promoted_owner.clear()
        self._promoted_by_req.clear()
        # study step 6 v7.22 (the primary tier is reset right below; holds go with it)
        self._study_promo_waiters.clear()
        self._study_req_waiting.clear()
        self._study_group.clear()
        self._study_req_groups.clear()
        self._metrics.assert_idle()

        finished_req_ids = []
        for req_id, state in self._req_state.items():
            state.invalidate_routing()
            state.pending_primary_stores = 0
            state.pending_cascade_keys.clear()
            if not state.is_finished:
                continue
            for tier in self.secondary_tiers:
                tier.on_request_finished(state.req_context)
            self._metrics.on_request_finished(state.req_context)
            finished_req_ids.append(req_id)

        self.primary_tier.reset_cache()

        for req_id in finished_req_ids:
            del self._req_state[req_id]
        self._processed_jobs_this_step = False

        for tier in self.secondary_tiers:
            if tier.bp_detector is not None:
                tier.bp_detector.reset()

    @override
    def get_stats(self) -> OffloadingConnectorStats | None:
        stats = self.primary_tier.get_stats()

        if stats is not None and stats.is_empty():
            stats = None

        self._metrics.record_backpressure(self.secondary_tiers)
        metrics_stats = self._metrics.take_stats()
        if metrics_stats is not None:
            if stats is None:
                stats = metrics_stats
            else:
                stats.aggregate(metrics_stats)

        for tier in self.secondary_tiers:
            tier_stats = tier.get_stats()
            if tier_stats is None or tier_stats.is_empty():
                continue
            if stats is None:
                stats = tier_stats
            else:
                stats.aggregate(tier_stats)

        return stats

    @override
    def shutdown(self) -> None:
        """Shut down secondary tiers before releasing primary resources.

        Every secondary tier is given a shutdown attempt. If any shutdown
        fails, preserve the primary mmap because a failed tier may still use it.
        """
        shutdown_error: Exception | None = None
        for tier_idx, tier in enumerate(self.secondary_tiers):
            try:
                tier.shutdown()
            except Exception as exc:
                shutdown_error = exc
                logger.exception(
                    "Failed to shut down secondary tier #%d "
                    "(tier_type=%s, impl_class=%s)",
                    tier_idx,
                    tier.tier_type,
                    type(tier).__name__,
                )

        if shutdown_error is not None:
            raise shutdown_error

        self.primary_tier.shutdown()
