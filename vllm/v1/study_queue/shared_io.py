"""Opt-in same-host shared-storage receipts. Observation only; no routing policy.

Publishers own append-only files. Consumers never infer remaining I/O progress.
Missing producer coverage and lack of a heartbeat remain explicit limitations.
"""
import json
import math
import os
import threading
import time
from collections import deque
from pathlib import Path


class Publisher:
    def __init__(self, root, run, owner, producer, clock=time.monotonic):
        if owner not in ('p0', 'p1') or not run or not str(producer).isdigit():
            raise ValueError('publisher identity')
        self.run, self.owner, self.producer = run, owner, str(producer)
        self.clock, self.sequence, self.bytes = clock, 0, 0
        self.lock = threading.Lock()
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        self.file = (root / f'{owner}-{producer}.jsonl').open('x', buffering=1)

    def publish(self, op, phase, job, logical_bytes, observed_at):
        with self.lock:
            if op not in ('read', 'write') or phase not in ('queued', 'started', 'complete', 'failed'):
                raise ValueError('event schema')
            if type(logical_bytes) is not int or logical_bytes < 0 or not math.isfinite(observed_at):
                raise ValueError('event bytes/clock')
            available = self.clock()
            if available < observed_at:
                raise ValueError('publisher clock')
            self.sequence += 1
            row = dict(schema=1, run=self.run, owner=self.owner, producer=self.producer,
                       sequence=self.sequence, op=op, phase=phase, job=job,
                       logical_bytes=logical_bytes, observed_at=observed_at,
                       publisher_at=available)
            raw = json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n'
            self.bytes += len(raw.encode())
            if self.sequence > int(os.environ.get('QBENCH_PUBLISH_MAX_SEQ','1500000')) or self.bytes > int(os.environ.get('QBENCH_PUBLISH_MAX_BYTES',str(1024**3))):
                raise RuntimeError('shared I/O publisher bound')
            self.file.write(raw)
            self.file.flush()
            return row


class Consumer:
    def __init__(self, root, run, clock=time.monotonic, max_poll_bytes=4*1024**2,
                 max_files=16, max_jobs=100000):
        self.root, self.run, self.clock = Path(root), run, clock
        self.max_poll_bytes, self.max_files, self.max_jobs = max_poll_bytes, max_files, max_jobs
        self.files, self.jobs, self.receipts = {}, {}, []
        self.failed = False
        self.pending = deque()
        self.last_decision = -math.inf
        self.counts = {(o,p): [0,0] for o in ('read','write') for p in ('queued','started','complete','failed')}
        self.owners = set()
        self.latest_received = None
        self.last_received = -math.inf

    def poll(self):
        if self.failed:
            raise RuntimeError('shared I/O consumer poisoned')
        try:
            return self._poll()
        except BaseException:
            self.failed = True
            raise

    def _poll(self):
        paths = sorted(self.root.glob('*.jsonl'))
        if len(paths) > self.max_files:
            raise RuntimeError('shared I/O producer bound')
        if set(self.files) - set(paths):
            raise ValueError('producer file disappeared')
        budget = self.max_poll_bytes
        delivered = []
        for path in paths:
            stat = path.stat()
            identity = (stat.st_dev, stat.st_ino)
            if path not in self.files:
                self.files[path] = dict(identity=identity, offset=0, sequence=0)
            state = self.files[path]
            if state['identity'] != identity or stat.st_size < state['offset']:
                raise ValueError('producer replacement/truncation')
            with path.open('rb') as f:
                if (os.fstat(f.fileno()).st_dev, os.fstat(f.fileno()).st_ino) != identity:
                    raise ValueError('producer raced replacement')
                f.seek(state['offset'])
                # Reading only the observed extent prevents endless polling of a writer.
                n = stat.st_size - state['offset']
                if n > budget:
                    raise RuntimeError('shared I/O poll bound')
                raw = f.read(n)
            budget -= len(raw)
            end = raw.rfind(b'\n') + 1
            for line in raw[:end].splitlines():
                e = json.loads(line)
                if e['schema'] != 1 or e['run'] != self.run or e['owner'] not in ('p0', 'p1'):
                    raise ValueError('receipt identity/schema')
                if path.name != f"{e['owner']}-{e['producer']}.jsonl" or e['sequence'] != state['sequence'] + 1:
                    raise ValueError('receipt source/sequence')
                received = self.clock()
                if received < self.last_received:
                    raise ValueError('consumer clock reversed')
                self.last_received = received
                if not all(math.isfinite(t) for t in (e['observed_at'], e['publisher_at'], received)) or not e['observed_at'] <= e['publisher_at'] <= received:
                    raise ValueError('receipt clock')
                if e['op'] not in ('read', 'write') or e['phase'] not in ('queued', 'started', 'complete', 'failed') or type(e['logical_bytes']) is not int or e['logical_bytes'] < 0:
                    raise ValueError('receipt event')
                e['consumer_at'] = received
                key = (e['owner'], e['producer'], e['op'], e['job'])
                old = self.jobs.get(key)
                if old is None:
                    if e['phase'] != 'queued' or len(self.jobs) >= self.max_jobs:
                        raise ValueError('missing queue/job bound')
                elif e['phase'] not in {'queued': ('started', 'failed'), 'started': ('complete', 'failed')}.get(old['phase'], ()) or e['logical_bytes'] != old['logical_bytes'] or e['observed_at'] < old['observed_at']:
                    raise ValueError('job lifecycle/bytes/order')
                # Keep one preceding state for equal-clock boundary exclusion.
                e['_previous'] = old
                self.jobs[key] = e
                self.pending.append(e)
                state['sequence'] = e['sequence']
                delivered.append({k:v for k,v in e.items() if k != '_previous'})
            state['offset'] += end
        self.receipts = delivered
        return delivered

    def snapshot(self, decision_at):
        if self.failed or not math.isfinite(decision_at):
            raise ValueError('invalid shadow state')
        if decision_at < self.last_decision:
            raise ValueError('shadow decision clock reversed')
        self.last_decision = decision_at
        while self.pending and self.pending[0]['consumer_at'] < decision_at:
            row = self.pending.popleft()
            old = row['_previous']
            if old is not None:
                v = self.counts[(old['op'],old['phase'])]
                v[0] -= 1; v[1] -= old['logical_bytes']
            v = self.counts[(row['op'],row['phase'])]
            v[0] += 1; v[1] += row['logical_bytes']
            self.owners.add(row['owner'])
            self.latest_received = row['consumer_at']
        result = dict(decision_at=decision_at, observed_owners=sorted(self.owners),
                      both_owners_observed=self.owners == {'p0','p1'},
                      producer_liveness_verified=False,
                      inflight_remaining_bytes_known=False,
                      feature_scope='received events only; not a future queue forecast')
        for (op, phase), (count, logical_bytes) in self.counts.items():
            result[f'{op}_{phase}_jobs'] = count
            result[f'{op}_{phase}_logical_bytes'] = logical_bytes
        result['latest_received_at'] = self.latest_received
        return result


_publisher = None
_publisher_lock = threading.Lock()
def publish_native(event, data, observed_at):
    """Called from the existing trace lock; separate sequence excludes unrelated logs."""
    global _publisher
    root = os.environ.get('QBENCH_SHARED_IO_DIR')
    if not root or not event.startswith(('physical_fs_read_', 'physical_fs_write_')):
        return
    op, phase = event.removeprefix('physical_fs_').split('_', 1)
    with _publisher_lock:
        if _publisher is None:
            _publisher = Publisher(root, os.environ['QBENCH_SHARED_IO_RUN'],
                                   os.environ['QBENCH_SHARED_IO_OWNER'], os.getpid())
        if _publisher.producer != str(os.getpid()):
            raise RuntimeError('inherited publisher identity')
        _publisher.publish(op, phase, data['job_id'], data['logical_bytes'], observed_at)
