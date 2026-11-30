# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline, bounded validation of pilot observation logs; no calibration fitting."""

import json
import math
import os
from pathlib import Path


class DurableCapture:
    """Exclusive bounded pilot journal; write failures abort the instrumented run.

    Fsync per event is deliberate for qualification, and adds observer overhead.
    This sink is not enabled by default or suitable as a free performance probe.
    """

    def __init__(self, path: Path, *, max_bytes: int = 1024 * 1024 * 1024):
        if type(max_bytes) is not int or not 0 < max_bytes <= 1024 * 1024 * 1024:
            raise ValueError("Invalid capture byte bound")
        self._stream = path.open("xb")
        self._max_bytes = max_bytes
        self._bytes = 0
        self._sequence = 0

    def write(self, record: dict) -> None:
        if self._stream.closed or self._sequence >= 300000:
            raise ValueError("Capture is closed or record bound exceeded")
        if record.get("sequence") != self._sequence or (
            self._sequence == 0 and record.get("event") != "capture_start"
        ):
            raise ValueError("Capture sequence/start mismatch")
        data = (json.dumps(record, allow_nan=False, sort_keys=True) + "\n").encode()
        if self._bytes + len(data) > self._max_bytes:
            raise ValueError("Capture byte bound exceeded")
        self._stream.write(data)
        self._stream.flush()
        os.fsync(self._stream.fileno())
        self._bytes += len(data)
        self._sequence += 1
        if record.get("event") == "capture_end":
            self._stream.close()

    def close(self) -> None:
        """Close a failed/incomplete capture without manufacturing an end marker."""
        self._stream.close()


def validate_capture(records: list[dict], expected_request_ids: list[str]) -> dict:
    """Reject incomplete transport evidence, without qualifying readiness/time."""
    if (
        not isinstance(expected_request_ids, list)
        or not 0 < len(expected_request_ids) <= 20
        or any(not isinstance(x, str) or not x for x in expected_request_ids)
        or len(set(expected_request_ids)) != len(expected_request_ids)
    ):
        raise ValueError("Expected request IDs must be 1..20 unique nonempty strings")
    if not 2 <= len(records) <= 300000:
        raise ValueError("Capture record bound violated")
    if (
        records[0].get("event") != "capture_start"
        or records[-1].get("event") != "capture_end"
    ):
        raise ValueError("Capture requires start and drained end markers")
    domain = (records[0].get("run_id"), records[0].get("clock_domain"))
    if any(not isinstance(x, str) or not x for x in domain):
        raise ValueError("Missing run/clock identity")
    requests = set()
    jobs = {}
    completed = set()
    spans = []
    storage_jobs = {}
    storage_completed = set()
    storage_spans = []
    lookup_starts = {}
    request_spans = []
    acknowledged = {}
    ready_spans = []
    previous = -math.inf
    for index, record in enumerate(records):
        if (
            record.get("schema") != 2
            or type(record.get("sequence")) is not int
            or record["sequence"] != index
        ):
            raise ValueError("Schema mismatch, missing, duplicate or reordered record")
        if (record.get("run_id"), record.get("clock_domain")) != domain:
            raise ValueError("Mixed run/clock domains")
        timestamp = record.get("monotonic")
        if (
            type(timestamp) not in (int, float)
            or not math.isfinite(timestamp)
            or timestamp < previous
        ):
            raise ValueError("Invalid or reversed monotonic timestamp")
        previous = timestamp
        event = record.get("event")
        if event in ("capture_start", "capture_end"):
            if (event == "capture_start" and index != 0) or (
                event == "capture_end" and index != len(records) - 1
            ):
                raise ValueError("Misplaced capture marker")
            continue
        if event not in (
            "routing_decision",
            "gpu_load_prepared",
            "gpu_load_acknowledged",
            "request_lookup_started",
            "storage_load_registered",
            "storage_load_completed",
            "scheduler_kv_ready",
            "scheduler_kv_rejected",
        ):
            raise ValueError("Unknown observation event")
        request_id = record.get("request_id")
        if request_id not in expected_request_ids:
            raise ValueError("Unexpected request")
        requests.add(request_id)
        if event == "routing_decision":
            continue
        attempt_id = record.get("attempt_id")
        if event == "request_lookup_started":
            identity = (request_id, attempt_id)
            if (
                type(attempt_id) is not int
                or attempt_id < 0
                or identity in lookup_starts
            ):
                raise ValueError("Invalid or duplicate lookup start")
            lookup_starts[identity] = timestamp
            continue
        job_id = record.get("job_id")
        if type(job_id) is not int or job_id < 0 or type(attempt_id) is not int:
            raise ValueError("Invalid job/attempt identity")
        identity = (request_id, attempt_id)
        if event in ("scheduler_kv_ready", "scheduler_kv_rejected"):
            if (
                event != "scheduler_kv_ready"
                or acknowledged.get(job_id) != identity
                or identity not in lookup_starts
                or record.get("readiness_qualified") is not True
                or record.get("core_load_failed") is not False
                or type(record.get("accepted_prefix_tokens")) is not int
                or record["accepted_prefix_tokens"] <= 0
                or record["accepted_prefix_tokens"]
                != record.get("expected_prefix_tokens")
                or any(binding[0][0] == identity for binding in storage_jobs.values())
            ):
                raise ValueError("Unqualified or unmatched scheduler KV acceptance")
            ready_spans.append(
                {
                    "request_id": request_id,
                    "attempt_id": attempt_id,
                    "job_id": job_id,
                    "lookup_to_scheduler_ready_seconds": timestamp
                    - lookup_starts[identity],
                    "accepted_prefix_tokens": record["accepted_prefix_tokens"],
                }
            )
            del acknowledged[job_id]
            continue
        if event.startswith("storage_load_"):
            keys = record.get("keys")
            size = record.get("logical_bytes")
            tier = record.get("tier_idx")
            if (
                attempt_id < 0
                or type(tier) is not int
                or tier < 0
                or type(size) is not int
                or size <= 0
                or not isinstance(keys, list)
                or not keys
                or any(not isinstance(k, str) or not k for k in keys)
                or len(set(keys)) != len(keys)
            ):
                raise ValueError("Invalid storage job geometry")
            binding = (identity, tier, tuple(keys), size)
            if event == "storage_load_registered":
                if job_id in storage_jobs or job_id in storage_completed:
                    raise ValueError("Duplicate storage job")
                storage_jobs[job_id] = (binding, timestamp)
            else:
                if job_id not in storage_jobs or storage_jobs[job_id][0] != binding:
                    raise ValueError("Unmatched or changed storage completion")
                successful = record.get("successful_keys")
                if (
                    record.get("success") is not True
                    or not isinstance(successful, list)
                    or len(successful) != len(keys)
                    or set(successful) != set(keys)
                    or record.get("readiness_qualified") is not False
                ):
                    raise ValueError(
                        "Failed/partial storage job or unsupported readiness"
                    )
                storage_spans.append(
                    {
                        "job_id": job_id,
                        "request_id": request_id,
                        "attempt_id": attempt_id,
                        "logical_bytes": size,
                        "registered_to_completed_seconds": timestamp
                        - storage_jobs.pop(job_id)[1],
                    }
                )
                storage_completed.add(job_id)
            continue
        if event == "gpu_load_prepared":
            if job_id in jobs or job_id in completed:
                raise ValueError("Duplicate job preparation")
            jobs[job_id] = (identity, timestamp)
        else:
            if job_id not in jobs or jobs[job_id][0] != identity:
                raise ValueError("Unmatched or misattributed acknowledgement")
            if (
                record.get("invalid_block_ids") != []
                or record.get("readiness_qualified") is not False
            ):
                raise ValueError("Invalid blocks or unsupported readiness claim")
            spans.append(
                {
                    "job_id": job_id,
                    "request_id": request_id,
                    "prepared_to_acknowledged_seconds": timestamp - jobs.pop(job_id)[1],
                }
            )
            completed.add(job_id)
            acknowledged[job_id] = identity
            if identity in lookup_starts:
                request_spans.append(
                    {
                        "request_id": request_id,
                        "attempt_id": attempt_id,
                        "job_id": job_id,
                        "lookup_to_acknowledged_seconds": timestamp
                        - lookup_starts[identity],
                        "readiness_qualified": False,
                    }
                )
    if jobs or storage_jobs or requests != set(expected_request_ids):
        raise ValueError("Pending jobs or missing expected requests")
    return {
        "transport_complete": True,
        "calibration_qualified": False,
        "run_id": domain[0],
        "clock_domain": domain[1],
        "records": len(records),
        "requests": len(requests),
        "scheduler_observation_spans": spans,
        "storage_job_observation_spans": storage_spans,
        "request_observation_spans": request_spans,
        "scheduler_ready_spans": ready_spans,
    }


def read_capture(path: Path, max_bytes: int = 128 * 1024 * 1024) -> list[dict]:
    with path.open("rb") as stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("Capture exceeds byte bound")
    records = []
    for line in data.decode("utf-8").splitlines():
        marker = "adaptive_routing "
        if marker in line or line.startswith("{"):
            record = json.loads(line.split(marker, 1)[1] if marker in line else line)
            if not isinstance(record, dict):
                raise ValueError("Observation must be an object")
            records.append(record)
            if len(records) > 100000:
                raise ValueError("Capture exceeds record bound")
    return records


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument(
        "expected_ids", type=Path, help="JSON array of expected request IDs"
    )
    args = parser.parse_args()
    with args.expected_ids.open("rb") as stream:
        ids_data = stream.read(65537)
    if len(ids_data) > 65536:
        raise ValueError("Expected-ID manifest too large")
    print(
        json.dumps(
            validate_capture(read_capture(args.log), json.loads(ids_data)), indent=2
        )
    )
