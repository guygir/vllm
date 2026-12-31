# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
from types import SimpleNamespace

import pytest

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    generate_store_output,
)
from tests.v1.kv_connector.unit.utils import EOS_TOKEN_ID
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.fetch_or_recompute import (  # noqa: E501
    controller as controller_module,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.fetch_or_recompute import (  # noqa: E501
    monitors as monitors_module,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.fetch_or_recompute.controller import (  # noqa: E501
    FetchOrRecomputeConfig,
    FetchOrRecomputeController,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.fetch_or_recompute.monitors import (  # noqa: E501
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
from vllm.v1.kv_offload.base import LookupResult, TierFilter
from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager
from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager

HIT, MISS, RETRY = LookupResult.HIT, LookupResult.MISS, LookupResult.RETRY
BLOCK_BYTES = 100
CHUNK = 10


class Clock:
    def __init__(self):
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(controller_module, "time", clock)
    monkeypatch.setattr(monitors_module, "time", clock)
    return clock


# Simulations.


@pytest.mark.parametrize(
    "reads, max_concurrent, arrivals, expected",
    [
        ([Read(0, 100), Read(0, 100)], 1, None, [1, 2]),
        ([Read(0, 100), Read(0, 100)], 2, None, [2, 2]),
        ([Read(0, 100), Read(0, 300)], 2, None, [2, 4]),
        # The storage is idle until the second read.
        ([Read(0, 100), Read(5, 100)], 2, None, [1, 6]),
        # An empty read ends at once.
        ([Read(0, 0), Read(0, 100)], 1, None, [0, 1]),
        # From t=1, an arriving read takes half of the speed.
        ([Read(0, 200)], 2, Arrivals(100, 1.0), [3]),
    ],
)
def test_simulate_reads(reads, max_concurrent, arrivals, expected):
    assert simulate_reads(reads, 100, max_concurrent, arrivals) == pytest.approx(
        expected
    )


@pytest.mark.parametrize(
    "prefills, step_time, arrivals, expected",
    [
        # A single request may fill the step.
        ([Prefill(100, 0, 0)], StepTime(1, 100, 0), None, [2]),
        # Two requests get 50 tokens each per step.
        ([Prefill(100, 0, 0), Prefill(100, 0, 0)], StepTime(1, 100, 0), None, [4, 4]),
        # The GPU idles until the KV of the request has landed.
        ([Prefill(100, 5, 0)], StepTime(1, 100, 0), None, [7]),
        # Tokens later in the prompt take longer: 100 tokens around position 250.
        ([Prefill(100, 0, 200)], StepTime(0, 100, 1e-4), None, [3.5]),
        # A request arriving at t=2 slows down the second half.
        ([Prefill(200, 0, 0)], StepTime(1, 100, 0), Arrivals(50, 2.0), [6]),
    ],
)
def test_simulate_prefills(prefills, step_time, arrivals, expected):
    finish = simulate_prefills(prefills, step_time, 100, 50, arrivals, 0)
    assert finish == pytest.approx(expected)


# Monitors.


def make_storage_monitor() -> StorageMonitor:
    return StorageMonitor(BLOCK_BYTES, 16, 16, initial_bytes_per_second=5000.0)


def transfer(monitor, request_id, num_blocks, run, is_read=True):
    """Run a job of one batch that calls `run`."""
    make_batch_fn = monitor.observe(request_id, num_blocks, is_read, lambda _: run)
    make_batch_fn(list(range(num_blocks)))()


def read(monitor, clock, request_id, num_blocks, seconds):
    transfer(monitor, request_id, num_blocks, lambda: clock.advance(seconds))


def test_storage_speed(clock):
    monitor = make_storage_monitor()
    assert monitor.bytes_per_second() == 5000.0

    # Idle time between the reads does not count.
    for i in range(3):
        read(monitor, clock, f"r{i}", num_blocks=10, seconds=0.5)
        clock.now += 10
    assert monitor.bytes_per_second() == pytest.approx(2000)
    assert monitor.last_read_end("r2") == clock.now - 10


def test_storage_speed_after_idle_window(clock):
    monitor = make_storage_monitor()
    for i in range(5):
        read(monitor, clock, f"r{i}", num_blocks=10, seconds=0.5)
    clock.now += monitors_module.FIT_WINDOW_S + 1
    # No recent reads: the long-term speed is used.
    assert monitor.bytes_per_second() == pytest.approx(2000)


def test_probe_speed_lasts_until_there_are_enough_reads(clock):
    monitor = make_storage_monitor()
    assert monitor.idle_since() == clock.now
    monitor.start_probe("probe")

    def run():
        assert monitor.idle_since() == math.inf  # a read is running
        clock.advance(0.1)

    transfer(monitor, "probe", 10, run)
    assert monitor.idle_since() == clock.now
    assert monitor.bytes_per_second() == pytest.approx(10_000)
    for i in range(3):
        read(monitor, clock, f"r{i}", num_blocks=10, seconds=0.5)
    clock.now += monitors_module.REFIT_S
    assert monitor.bytes_per_second() == pytest.approx(2500)
    assert monitor._probe_speed is None


def test_failed_reads_and_writes_do_not_count(clock):
    monitor = make_storage_monitor()

    def fail():
        clock.advance(1)
        raise OSError

    for i in range(3):
        transfer(monitor, f"w{i}", 10, lambda: clock.advance(1), is_read=False)
        with pytest.raises(OSError):
            transfer(monitor, f"r{i}", 10, fail)
    assert monitor.bytes_per_second() == 5000.0
    assert monitor.last_read_end("r0") is None


def test_storage_queue(clock):
    monitor = make_storage_monitor()
    for i in range(3):
        read(monitor, clock, f"r{i}", num_blocks=10, seconds=0.5)

    def check():
        clock.advance(0.2)
        # Reads in flight come first, minus the bytes already read. "r2" is done.
        requested = {"r2": 1000.0, "waiting": 700.0, "active": 1000.0}
        queue = monitor.queue(requested)
        assert [request_id for request_id, _ in queue] == ["active", "waiting"]
        assert [size for _, size in queue] == pytest.approx([600, 700])

    transfer(monitor, "active", 10, check)


def test_max_concurrent_reads():
    monitor = make_storage_monitor()
    large, small = 100.0 * BLOCK_BYTES, 4.0 * BLOCK_BYTES
    # 16 read threads, and 16 idle write threads that help.
    assert monitor.max_concurrent_reads([large] * 5) == 2
    assert monitor.max_concurrent_reads([small] * 20) == 8
    assert monitor.max_concurrent_reads([]) == 1

    def check():
        assert monitor.max_concurrent_reads([large] * 5) == 1

    transfer(monitor, "w", 100, check, is_read=False)


def test_gpu_step_time(clock):
    monitor = GpuMonitor()
    expected = StepTime(0.01, 20_000.0, 1e-9)
    for i in range(60):
        num_tokens = 500 + 37 * (i * 7 % 60)
        token_positions = num_tokens * (100.0 + 911 * (i * 13 % 60))
        start = clock.now
        clock.now += (
            expected.fixed
            + num_tokens / expected.tokens_per_second
            + expected.per_token_position * token_positions
        )
        monitor.on_step(start, clock.now, num_tokens, token_positions)
        if i == 10:
            assert monitor.step_time() is None
    clock.now += monitors_module.REFIT_S
    assert monitor.step_time() == pytest.approx(expected, rel=1e-3)


def test_gpu_prefill_speed_and_copies(clock):
    monitor = GpuMonitor()
    assert monitor.tokens_per_second([]) is None
    assert monitor.copy_seconds() == 0.0
    now = clock.now
    # Busy from now-4 to now-1: 3 seconds for 3,000 tokens.
    for ready, end in ((4, 3), (3, 2), (2.5, 1)):
        monitor.on_prefill(now - ready, now - end, 1000)
    assert monitor.tokens_per_second([]) == pytest.approx(1000)
    # A request ready since now-1 has kept the GPU busy, too.
    assert monitor.tokens_per_second([now - 1]) == pytest.approx(750)

    for seconds in (0.1, 0.2, 0.3, 0.4, 0.5, 1000.0):
        monitor.on_copy(seconds)
    assert monitor.copy_seconds() == 0.3


# Controller.


class FakeTier(FileSystemTierManager):
    """Answers lookups from a dict."""

    def __init__(self, answers):
        self.answers = answers
        self._block_size_bytes = BLOCK_BYTES
        self.n_read_threads = self.n_write_threads = 16
        self.locality = None

    def lookup(self, key, req_context):
        return self.answers.get(key, MISS)


class Group:
    tokens_per_chunk = CHUNK

    def __init__(self, window=None):
        self.sliding_window_size_in_chunks = window

    def load_window_size_in_chunks(self, num_tokens):
        return self.sliding_window_size_in_chunks


SCHEDULER_CONFIG = SimpleNamespace(
    max_num_scheduled_tokens=None,
    max_num_batched_tokens=100,
    long_prefill_token_threshold=50,
)


def make_controller(in_storage, in_cpu=(), groups=None, **config):
    manager = object.__new__(TieringOffloadingManager)
    manager.secondary_tiers = [FakeTier(in_storage)]
    manager.primary_tier = SimpleNamespace(
        lookup=lambda key, _: HIT if key in in_cpu else MISS
    )
    return FetchOrRecomputeController(
        FetchOrRecomputeConfig(**config),
        manager,
        groups or (Group(),),
        SCHEDULER_CONFIG,
    )


def make_request(num_prompt_tokens, request_id="r", num_local_tokens=0, num_groups=1):
    num_chunks = num_prompt_tokens // CHUNK
    return SimpleNamespace(
        req=SimpleNamespace(request_id=request_id, num_prompt_tokens=num_prompt_tokens),
        req_context=SimpleNamespace(load_tier_filter=TierFilter.ALL),
        num_locally_computed_tokens=num_local_tokens,
        deferred_lookup_start_time=None,
        max_load_tokens=None,
        group_states=[
            SimpleNamespace(offload_keys=[(group, i) for i in range(num_chunks)])
            for group in range(num_groups)
        ],
    )


def stored(num_chunks, group=0, answer=HIT):
    return {(group, i): answer for i in range(num_chunks)}


@pytest.mark.parametrize(
    "num_prompt_tokens, num_local_tokens, in_storage, in_cpu, end, num_blocks",
    [
        (55, 0, stored(3), (), 30, 3),
        (55, 0, stored(5), (), 50, 5),
        # The last prompt token is always computed.
        (50, 0, stored(5), (), 40, 4),
        # Only what is missing in GPU memory is read.
        (55, 20, stored(5), (), 50, 3),
        (55, 30, stored(3), (), 30, 0),
        (55, 0, {}, (), 0, 0),
        # Chunks in CPU memory are not read from storage.
        (55, 0, stored(5), {(0, 0), (0, 1)}, 50, 3),
        (55, 0, {}, {(0, 0), (0, 1)}, 20, 0),
    ],
)
def test_stored_prefix(
    num_prompt_tokens, num_local_tokens, in_storage, in_cpu, end, num_blocks
):
    controller = make_controller(in_storage, in_cpu)
    request = make_request(num_prompt_tokens, num_local_tokens=num_local_tokens)
    prefix = controller._find_stored_prefix(request)
    assert prefix == (end, num_blocks * BLOCK_BYTES, True)


def test_stored_prefix_ends_where_window_groups_can_resume():
    in_storage = {**stored(5), (1, 1): HIT, (1, 2): HIT}
    controller = make_controller(in_storage, groups=(Group(), Group(window=1)))
    prefix = controller._find_stored_prefix(make_request(55, num_groups=2))
    # Three chunks of the first group, the latest one of the second.
    assert prefix == (30, 4 * BLOCK_BYTES, True)

    controller = make_controller(stored(5), groups=(Group(), Group(window=1)))
    prefix = controller._find_stored_prefix(make_request(55, num_groups=2))
    assert prefix == (0, 0, True)


def test_decision_waits_for_lookup(clock):
    in_storage = stored(3, answer=RETRY)
    controller = make_controller(in_storage, lookup_timeout_seconds=2.0)
    request = make_request(55)
    assert not controller.decide(request)
    assert request.max_load_tokens is None

    request.deferred_lookup_start_time = clock.now
    clock.now += 1
    assert not controller.decide(request)
    in_storage.update(stored(3))
    assert controller.decide(request)
    assert request.max_load_tokens == 30


def test_lookup_timeout(clock):
    controller = make_controller(stored(3, answer=RETRY), lookup_timeout_seconds=2.0)
    request = make_request(55)
    request.deferred_lookup_start_time = clock.now
    clock.now += 2.5
    # The whole prompt is assumed to be stored.
    assert controller.decide(request)
    assert request.max_load_tokens == 50


def decide(controller, *args, **kwargs) -> int:
    request = make_request(*args, **kwargs)
    assert controller.decide(request)
    return request.max_load_tokens


@pytest.mark.parametrize(
    "bytes_per_second, expected", [(1e6, 1000), (1.0, 0)], ids=["fast", "slow"]
)
def test_decision_follows_storage_speed(clock, bytes_per_second, expected):
    controller = make_controller(
        stored(100),
        initial_storage_bytes_per_second=bytes_per_second,
        initial_prefill_tokens_per_second=1000.0,
    )
    # The first stored prefixes are fetched in any case, to measure the storage.
    for i in range(controller_module._NUM_INITIAL_FETCHES):
        assert decide(controller, 1005, f"first{i}") == 1000
        controller.on_request_finished(f"first{i}")
    assert decide(controller, 1005) == expected
    # Nothing is stored for this request.
    controller._storage_tier.answers = {}
    assert decide(controller, 1005, "new") == 0


def make_slow_storage_controller(answers, groups=None):
    """Recomputing 1,000 tokens takes 1 s, reading 100 chunks 10,000 s."""
    controller = make_controller(
        answers,
        groups=groups,
        initial_storage_bytes_per_second=1.0,
        initial_prefill_tokens_per_second=1000.0,
    )
    controller._num_initial_fetches = controller_module._NUM_INITIAL_FETCHES
    return controller


def test_recompute_without_waiting_for_lookup(clock):
    controller = make_slow_storage_controller(stored(100, answer=RETRY))
    request = make_request(1005)
    # The first lookup only asks the storage.
    assert not controller.decide(request)
    request.deferred_lookup_start_time = clock.now
    # Recomputing wins even if the whole prompt is stored.
    assert controller.decide(request)
    assert request.max_load_tokens == 0


def test_early_checks_are_spaced(clock, monkeypatch):
    controller = make_slow_storage_controller(stored(100, answer=RETRY))
    checks = []

    def should_fetch(*_):
        checks.append(clock.now)
        clock.advance(0.001)
        return True

    monkeypatch.setattr(controller, "_should_fetch", should_fetch)
    request = make_request(1005)
    request.deferred_lookup_start_time = start = clock.now
    while clock.now < start + 0.1:
        assert not controller.decide(request)
        clock.advance(0.001)
    # Each check took 1 ms, so the next one comes 40 ms later.
    assert len(checks) == 3
    controller.on_request_finished("r")
    assert not controller._next_early_check


def test_probe_measures_an_idle_storage_again(clock, monkeypatch):
    monkeypatch.setattr(controller_module, "_PROBE_BYTES", 10.0 * BLOCK_BYTES)
    controller = make_slow_storage_controller(stored(100))
    storage = controller._storage
    after = controller_module._PROBE_AFTER_S

    def probes(request_id) -> bool:
        num_tokens = decide(controller, 1005, request_id)
        controller.on_request_finished(request_id)
        assert num_tokens in (0, 100)  # a probe reads only ten chunks
        return num_tokens > 0

    # Each probe doubles the wait, up to four times.
    for i, backoff in enumerate((1, 2, 4, 4)):
        clock.now += after * backoff - 1
        assert not probes(f"early{i}")
        clock.now += 1
        assert probes(f"probe{i}")
        assert not probes(f"late{i}")

    # The read of the probe is fast, so the next request fetches everything.
    read(storage, clock, "probe3", num_blocks=10, seconds=0.001)
    assert storage.bytes_per_second() == pytest.approx(1e6)
    assert decide(controller, 1005) == 1000
    assert controller._probe_backoff == 1


def test_no_probe_while_a_read_waits(clock):
    controller = make_slow_storage_controller(stored(100))
    decide(controller, 1005, "fetching")
    controller._waiting["fetching"].ready_at = None
    clock.now += controller_module._PROBE_AFTER_S
    assert decide(controller, 1005) == 0


def test_probe_reads_all_for_window_groups(clock, monkeypatch):
    monkeypatch.setattr(controller_module, "_PROBE_BYTES", 10.0 * BLOCK_BYTES)
    controller = make_slow_storage_controller(
        {**stored(100), **stored(100, group=1)}, (Group(), Group(window=1))
    )
    clock.now += controller_module._PROBE_AFTER_S
    # They can resume only at the end of the stored part.
    assert decide(controller, 1005, num_groups=2) == 1001


def test_decision_counts_the_other_waiting_requests(clock):
    """A fetch that is slower for its own request can still win, because it leaves
    the GPU to the others."""

    def make():
        controller = make_controller(
            stored(100),
            initial_storage_bytes_per_second=5000.0,  # 2 s for 100 chunks
            initial_prefill_tokens_per_second=1000.0,  # 1 s for 1,000 tokens
        )
        controller._num_initial_fetches = controller_module._NUM_INITIAL_FETCHES
        return controller

    assert decide(make(), 1005) == 0

    controller = make()
    controller._storage_tier.answers = {}
    for i in range(4):
        assert decide(controller, 1005, f"other{i}") == 0
    controller._decisions.clear()
    controller._storage_tier.answers = stored(100)
    assert decide(controller, 1005) == 1000


def test_total_prefill_time(clock):
    controller = make_controller({}, initial_prefill_tokens_per_second=1000.0)
    decide(controller, 100, "ready")
    decide(controller, 100, "fetching")
    controller._waiting["fetching"].ready_at = None
    # Both ready requests get 50 of the 100 tokens per step, and end after 0.2 s.
    # The KV of the third one lands at 1 s; it computes its tokens in 0.1 s.
    total = controller._total_prefill_time({"fetching": 1.0}, Prefill(100, 0.0, 0))
    assert total == pytest.approx(0.2 + 0.2 + 1.1)


def test_window_groups_load_one_more_token(clock):
    in_storage = {**stored(5), **stored(5, group=1)}
    controller = make_controller(in_storage, groups=(Group(), Group(window=1)))
    assert decide(controller, 55, num_groups=2) == 51


def test_pending_lookups():
    controller = make_controller(stored(5))
    requests = [make_request(55, f"r{i}") for i in range(3)]
    for request in requests:
        controller.decide(request)
    controller.on_lookup(requests[0], None)
    controller.on_lookup(requests[1], 50)
    # "r0" was looked up in this step and "r1" has its KV.
    assert controller.pending_lookups() == ["r2"]
    assert controller.pending_lookups() == ["r0", "r2"]


def test_config():
    from_extra_config = FetchOrRecomputeConfig.from_extra_config
    assert from_extra_config({}) is None
    assert from_extra_config({"fetch_or_recompute": False}) is None
    assert from_extra_config({"fetch_or_recompute": True}) == FetchOrRecomputeConfig()
    config = from_extra_config({"fetch_or_recompute": {"lookup_timeout_seconds": 1.0}})
    assert config == FetchOrRecomputeConfig(lookup_timeout_seconds=1.0)
    with pytest.raises(TypeError):
        from_extra_config({"fetch_or_recompute": {"unknown": 1}})


def test_unsupported_setups(request_runner):
    with pytest.raises(ValueError, match="file-system tier"):
        request_runner(
            block_size=4,
            num_gpu_blocks=100,
            async_scheduling=True,
            extra_config_overrides={"fetch_or_recompute": True},
        )
    with pytest.raises(ValueError, match="full-attention"):
        make_controller({}, groups=(Group(window=1),))


# In the scheduler.


@pytest.mark.parametrize("async_scheduling", [True, False])
@pytest.mark.parametrize("fetch", [True, False])
def test_scheduler_applies_decision(
    request_runner, monkeypatch, async_scheduling: bool, fetch: bool
):
    runner = request_runner(
        block_size=CHUNK, num_gpu_blocks=100, async_scheduling=async_scheduling
    )
    assert runner.connector_scheduler._controller is None
    runner.manager.prepare_store.side_effect = lambda keys, req_context: (
        generate_store_output(keys)
    )
    runner.new_request(token_ids=[0] * 45)
    runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_stored=(0, 1, 2, 3))
    runner.scheduler.reset_prefix_cache()

    controller = make_controller({})
    controller._storage_tier.lookup = lambda key, req_context: HIT
    controller._num_initial_fetches = controller_module._NUM_INITIAL_FETCHES
    monkeypatch.setattr(controller, "_should_fetch", lambda *_: fetch)
    runner.connector_scheduler._controller = controller
    runner.manager.lookup.return_value = HIT
    runner.manager.prepare_store.side_effect = lambda keys, req_context: (
        generate_store_output([])
    )
    runner.new_request(token_ids=[0] * 45)
    runner.run(
        decoded_tokens=[0, 0, EOS_TOKEN_ID],
        expected_loaded=(0, 1, 2, 3) if fetch else (),
    )

    # The controller saw the steps and the end of the prefill, and kept nothing.
    steps = controller._gpu._steps
    assert steps[0].num_tokens == (5 if fetch else 45)
    assert [num_tokens for *_, num_tokens in controller._gpu._prefills] == [
        5 if fetch else 45
    ]
    assert not controller._waiting
    assert not controller._running_steps
    assert not controller._scheduled
