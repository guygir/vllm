"""Write-through FIFO eviction for the CPU primary tier.

Recency is insertion order only: an access never refreshes a chunk's position.
A chunk that has been stored to the secondary tier therefore ages out in the
order it arrived instead of being retained for reuse, so reuse must come from
the secondary tier. Refcount pinning still protects staging in flight - the
manager only ever offers ref_cnt == 0 chunks and we re-check it here.
"""
from collections import deque

from typing_extensions import override

from vllm.v1.kv_offload.base import OffloadKey, ReqContext
from vllm.v1.kv_offload.cpu.policies.base import CachePolicy, ChunkStatus


class WriteThroughFIFO(CachePolicy):
    def __init__(self, cache_capacity: int) -> None:
        super().__init__(cache_capacity)
        self.chunks: dict[OffloadKey, ChunkStatus] = {}
        self._order: deque[OffloadKey] = deque()
        self._evictable: set[OffloadKey] = set()

    @override
    def get(self, key: OffloadKey) -> ChunkStatus | None:
        return self.chunks.get(key)

    @override
    def insert(self, key: OffloadKey, chunk: ChunkStatus) -> None:
        if key in self.chunks:
            return
        self.chunks[key] = chunk
        self._order.append(key)

    @override
    def remove(self, key: OffloadKey) -> None:
        if self.chunks.pop(key, None) is not None:
            self._evictable.discard(key)
            if len(self._order) > 2 * len(self.chunks) + 64:
                self._order = deque(k for k in self._order if k in self.chunks)

    @override
    def touch(self, keys, req_context: ReqContext) -> None:
        del keys, req_context

    @override
    def evict(self, n: int, protected: set[OffloadKey]):
        if n == 0:
            return []
        chosen: list[OffloadKey] = []
        seen: set[OffloadKey] = set()
        for key in list(self._order):
            if len(chosen) >= n:
                break
            if key in seen:
                continue
            seen.add(key)
            chunk = self.chunks.get(key)
            if chunk is None or key in protected or key not in self._evictable:
                continue
            if chunk.ref_cnt != 0:
                continue
            chosen.append(key)
        if len(chosen) < n:
            return None
        out = []
        for key in chosen:
            chunk = self.chunks.pop(key, None)
            if chunk is None:
                # a key vanished between selection and commit: make no changes
                for k, c in out:
                    self.chunks[k] = c
                    self._evictable.add(k)
                return None
            self._evictable.discard(key)
            out.append((key, chunk))
        if len(self._order) > 2 * len(self.chunks) + 64:
            self._order = deque(k for k in self._order if k in self.chunks)
        return out

    @override
    def clear(self) -> None:
        self.chunks.clear()
        self._evictable.clear()
        self._order.clear()

    @override
    def mark_evictable(self, key: OffloadKey) -> None:
        if key in self.chunks:
            self._evictable.add(key)

    @override
    def mark_non_evictable(self, key: OffloadKey) -> None:
        self._evictable.discard(key)
