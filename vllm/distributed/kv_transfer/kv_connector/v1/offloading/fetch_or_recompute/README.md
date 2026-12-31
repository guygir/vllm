# Fetch or recompute

An optional controller in the KV offloading connector. For each request whose prompt is partly stored, it decides between two ways to get that part onto the GPU:

- **Fetch**: read the stored KV cache from storage. This costs storage time.
- **Recompute**: ignore what is stored and run prefill on the whole prompt. This costs GPU time.

The goal is a lower time to first token (TTFT), averaged over all requests. The controller measures the speeds of the storage and of the GPU while the engine runs. It is off by default.

**Contents:** [Problem](#the-problem) · [Level 1: the idea](#level-1-the-idea) · [Level 2: one decision](#level-2-one-decision) · [Level 3: the calculation](#level-3-the-calculation) · [Hooks](#where-it-sits-in-vllm) · [Settings](#settings) · [How to run it](#how-to-run-it) · [Limits](#limits)

## The problem

In a chat or an agent session, every turn sends the whole conversation again. Most of the prompt was already computed in earlier turns, and its KV cache can be kept in storage. vLLM always loads what is stored. That is not always the fastest choice: the KV cache of a prompt with 28,000 tokens is about 3 GB for a 3B model, which takes 3 s to read at 1 GB/s. The GPU may need less time than that to compute it again.

For one request on an idle server, a fixed rule works well: fetch long prompts, recompute short ones. Under load it is not enough, because requests wait for each other. The storage and the GPU are two queues that work side by side, and the best choice depends on how full each of them is.

## Level 1: the idea

Imagine both futures, and keep the one in which all requests together wait less.

```mermaid
flowchart LR
    R["New request<br/>something is stored"] --> A["Future A: fetch it<br/>play both queues forward"]
    R --> B["Future B: recompute it<br/>play both queues forward"]
    A --> C{"In which future do all<br/>requests together wait less?"}
    B --> C
    C --> D["Do that for this request"]
    classDef fetch fill:#DDE9F8,stroke:#1F66C1,color:#14213D
    classDef rec fill:#FBE6DA,stroke:#C2521B,color:#14213D
    classDef ctl fill:#D9EFEA,stroke:#0B7A67,color:#14213D
    class A fetch
    class B rec
    class C ctl
```

Example (calculated): A and B are being computed on the GPU, and C is new. Each prompt has 28,000 tokens, and the storage reads 1.5 GB/s.

| | A done | B done | C done | Sum |
| --- | --- | --- | --- | --- |
| Fetch C | 1.2 s | 1.2 s | 2.3 s | **4.7 s** |
| Recompute C | 1.7 s | 1.7 s | 1.7 s | 5.1 s |

Fetching wins. C itself ends 0.6 s later, but A and B each end 0.5 s earlier. The right choice for one request is not always the right choice for everyone in the queue.

## Level 2: one decision

In a setup with separate prefill and decode engines, such as llm-d, the controller runs in the prefill engine. The decode engine does not change.

```mermaid
sequenceDiagram
    participant R as Router
    participant S as vLLM scheduler
    participant C as Connector + controller
    participant T as Storage
    participant G as GPU
    R->>S: prompt, n tokens
    S->>C: how much can you load?
    C->>T: which chunks do you have?
    T-->>C: the first k tokens
    Note over C: fetch or recompute?
    alt fetch
        C->>T: read k tokens
        T->>G: KV, via CPU memory
        S->>G: prefill the other n - k tokens
    else recompute
        S->>G: prefill all n tokens
    end
```

The decision is made once per request and does not change later. It is all or nothing: load everything that is stored, or nothing. The only exception is a probe, which reads a part to measure the storage speed (see [below](#storage-a-few-reads-share-the-speed)).

```mermaid
flowchart LR
    Q["Request<br/>n tokens"] --> S{"Anything stored?"}
    S -- no --> R["Recompute<br/>all n tokens on the GPU"]
    S -- yes --> F{"One of the first 4<br/>that could be fetched?"}
    F -- yes --> L["Fetch<br/>read k, compute n - k"]
    F -- no --> M["Simulate fetch<br/>and recompute"]
    M --> C{"Compare the sums<br/>of finish times"}
    C -- "recompute is lower" --> P{"No read for<br/>2 minutes?"}
    P -- no --> R
    P -- yes --> B["Probe<br/>read about 1 GB, compute the rest"]
    C -- "fetch is lower, or a tie" --> L
    classDef fetch fill:#DDE9F8,stroke:#1F66C1,color:#14213D
    classDef rec fill:#FBE6DA,stroke:#C2521B,color:#14213D
    classDef ctl fill:#D9EFEA,stroke:#0B7A67,color:#14213D
    class L,B fetch
    class R rec
    class M,C,P ctl
```

```python
def decide(request):
    k = storage.lookup(request.prompt)      # stored tokens from the start
    if k == 0:
        return RECOMPUTE                    # nothing to load
    if fetches_so_far < 4:
        return FETCH                        # to measure the storage speed

    reads, prefills = queues()              # what is still open now
    speeds = measured_speeds()              # storage, GPU, copy to the GPU

    # Future A: fetch. The read joins the storage queue, the rest waits for it.
    read_done = simulate_reads(reads + [first k tokens], speeds)
    fetch = simulate_prefills(prefills + [other n - k tokens], read_done, speeds)

    # Future B: recompute. The whole prompt joins the GPU queue at once.
    read_done = simulate_reads(reads, speeds)
    recompute = simulate_prefills(prefills + [all n tokens], read_done, speeds)

    if sum(fetch) <= sum(recompute):
        return FETCH
    if storage.idle_for(2 minutes):         # is the measured speed still right?
        return FETCH the first 1 GB
    return RECOMPUTE
```

`fetch` and `recompute` hold one finish time for every request that waits for its prefill, plus the new one. The storage comes first, because a fetched request can use the GPU only after its read.

### What it needs to know

| Input | How the controller gets it | Reported by | Looks back |
| --- | --- | --- | --- |
| Storage queue | reads it decided on, minus the bytes already read | controller, file-system tier | now |
| Storage speed | bytes read ÷ time the storage was busy | file-system tier | 2 minutes |
| Reads at once | open reads and free I/O threads | file-system tier | now |
| GPU queue | prompts it decided on, minus the tokens already computed | controller, connector, scheduler | now |
| GPU speed | a formula fitted to the engine steps | scheduler | 2 minutes |
| Copy delay | median time from the end of a read to the first engine step of its request | file-system tier, scheduler | 2 minutes |
| Work still to come | bytes and tokens that recent decisions added per second | controller | 30 seconds |

The others report only times, bytes and tokens. The controller does the math.

## Level 3: the calculation

```mermaid
flowchart LR
    E1["A read or write starts or ends"] --> P1["Storage speed,<br/>bytes left, free threads"]
    E2["KV is in CPU memory"] --> P2["GPU queue:<br/>who is ready"]
    E3["An engine step starts"] --> P3["Copy delay"]
    E1 --> P3
    E3 --> P4["Step time formula"]
    E4["An engine step ends"] --> P4
    E4 --> P2
    E5["The controller decides"] --> P5["Both queues and<br/>the forecast of new work"]
    P1 --> SS["Simulate the storage<br/>when does each read end?"]
    P5 --> SS
    SS --> SG["Simulate the GPU step by step<br/>when does each request finish?"]
    P2 --> SG
    P3 --> SG
    P4 --> SG
    P5 --> SG
    SG --> D{"Compare the sums:<br/>fetch against recompute"}
    D --> E5
```

### Finding what is stored

The controller asks for each chunk of the prompt, up to the first missing one. Nothing is loaded yet. The last prompt token is always computed, because it gives the first output token. Chunks that are already in CPU memory count as stored, but not as bytes to read.

Some models also have sliding-window or Mamba layers, which can resume only at certain chunk boundaries. For them, the stored part ends at the last boundary that is stored for all layers (looking back at most 64 chunks).

The lookup runs in the background, so the request waits in the queue until the storage has answered. After 2 s without an answer, the controller assumes that the whole prompt is stored.

A slow storage is also slow to answer, and then the wait can be for nothing. So while there is no answer, the controller already compares the two futures for the best case, in which the whole prompt is stored. If recomputing wins even then, the request is recomputed at once. The check is repeated until the answer is there, and may take 1/40 of the waiting time.

### Storage: a few reads share the speed

The file-system tier splits a read over its I/O threads. Reads start in order while threads are free, and the active ones share the speed equally. With 16 read and 16 write threads, usually two large reads run at once. Threads that are busy with writes are subtracted.

```python
def simulate_reads(reads, speed, max_concurrent):
    reads += expected_new_reads()                  # not counted in the sum
    active, t = [], 0
    while reads or active:
        while reads and len(active) < max_concurrent:
            active.append(reads.pop_first())
        share = speed / len(active)
        dt = time_to_next_event()                  # a read ends or arrives
        for read in active:
            read.bytes_left -= share * dt
        t += dt
        mark_finished(active, t)
    return finish_times
```

Example: two reads share 4 GB/s. R1 (4 GB) and R2 (6 GB) start, R3 (4 GB) and R4 (3 GB) wait. R1 ends at 2 s, R2 at 3 s, R3 at 4 s and R4 at 4.25 s.

The speed counts only the time in which at least one read was running. If fewer than three reads ended in the last 2 minutes, a slowly moving average over all earlier reads is used.

**Probes.** The speed comes from the controller's own reads. If the storage was slow for a moment, the controller stops fetching, and then nothing would tell it that the storage is fast again. So after 2 minutes without a read, one request that would be recomputed reads about 1 GB of its stored part and computes the rest. The speed of this read counts until there are three other recent reads. Each probe doubles the wait for the next one, up to 8 minutes; a normal fetch sets it back to 2 minutes. Models with sliding-window or Mamba layers can resume only at the end of the stored part, so their probe reads all of it.

### GPU: replay the engine step by step

The simulation follows the rules of the vLLM scheduler: at most `max_num_batched_tokens` in a step and `long_prefill_token_threshold` from one prompt, in order. A prompt that is alone may fill the step. Both limits are read from vLLM.

```python
def simulate_prefills(prefills, ready, step_time):
    prefills += expected_new_prefills()            # not counted in the sum
    t = 0
    while a listed prefill is open:
        room = max_num_batched_tokens
        for p in prefills if ready[p] <= t:
            take = min(p.tokens_left, long_prefill_token_threshold, room)
            p.tokens_left -= take
            p.position += take
            room -= take
        t += step_time(this step)
        for p in prefills if p.tokens_left == 0:
            finish[p] = t
    return finish

# ready = 0                       for a recomputed request
#       = read done + copy delay  for a fetched request
```

The time of one step is

```text
step time = fixed + tokens ÷ speed + c × tokens × position
```

- **fixed**: the cost of starting a step at all
- **tokens**: the same base work for each token
- **position**: a token deep in a long prompt looks back at more tokens

All three numbers are fitted by least squares to the prefill steps of the last 2 minutes, at most every 5 s. If the fitted position cost is not positive, that term is dropped. Until 40 steps were seen, one average prefill speed is used.

## Where it sits in vLLM

| Hook | File | What it does |
| --- | --- | --- |
| `get_num_new_matched_tokens()` | `offloading/scheduler.py` | Before the lookup: asks the controller. After it: notes that the KV is in CPU memory. |
| `build_connector_meta()` | `offloading/scheduler.py` | Notes the start and the tokens of each step. Repeats the lookups of fetching requests that the scheduler did not reach in this step, so that their reads go on. |
| `on_step_output()` | `kv_connector/v1/base.py`, called in `core/sched/scheduler.py` | Notes the end of each step and which prompts are complete. New connector method; does nothing by default. |
| `request_finished()` | `offloading/scheduler.py` | Forgets the request. |
| `submit_load()`, `submit_store()` | `kv_offload/tiering/fs/manager.py` | Note when the I/O threads start and end each job. |

Only the first hook changes what vLLM does. It sets `max_load_tokens`, an existing field of the connector's request state: 0 means that nothing is loaded, so the prompt is recomputed. If a request already brings its own limit (`max_load_tokens` in its `kv_transfer_params`), the controller leaves it alone.

| File in this directory | Content |
| --- | --- |
| `controller.py` | the settings, the two queues, the lookup and the decision |
| `monitors.py` | measured speeds of the storage and the GPU |
| `simulate.py` | the two simulations, plain functions without state |

The simulation of a read assumes that one job is split over many I/O threads. The first commit of this branch adds that to the file-system tier; it is a port of [vLLM PR 58404](https://github.com/vllm-project/vllm/pull/58404).

## Settings

Set `fetch_or_recompute` in `kv_connector_extra_config`. `true` uses the defaults; an object changes them:

| Key | Default | Meaning |
| --- | --- | --- |
| `initial_storage_bytes_per_second` | `1.38e9` | Storage speed assumed until the first reads are measured. |
| `initial_prefill_tokens_per_second` | `10000` | Prefill speed assumed until the first prefills are measured. |
| `lookup_timeout_seconds` | `2.0` | Longest wait for the storage to say what is stored. |

The two speeds matter only for the first seconds after a start. The time windows and minimum numbers of samples are constants in the code. They are fixed choices, not measured optima.

## How to run it

It needs the tiered offloading connector with the file system as the only secondary tier:

```bash
vllm serve <model> \
  --max-num-batched-tokens 8192 \
  --long-prefill-token-threshold 2048 \
  --kv-transfer-config '{
    "kv_connector": "OffloadingConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "spec_name": "TieringOffloadingSpec",
      "cpu_bytes_to_use": 10737418240,
      "secondary_tiers": [
        {
          "type": "fs",
          "root_dir": "/mnt/kv_cache",
          "n_read_threads": 16,
          "n_write_threads": 16
        }
      ],
      "fetch_or_recompute": true
    }
  }'
```

With separate prefill and decode engines, put this connector next to the one that sends the KV to the decode engine, in a `MultiConnector` on the prefill engine.

To see the decisions, set `VLLM_LOGGING_LEVEL=DEBUG`. Each one logs the stored tokens, the bytes to read and both sums. To run the tests:

```bash
pytest tests/v1/kv_connector/unit/offloading_connector/test_fetch_or_recompute.py
```

Setups that it does not support stop at startup with an error: no file-system tier, more than one secondary tier, no layers with full attention, or layers with different chunk sizes.

## Limits

- **It needs a queue to win.** When few requests overlap, a good fixed length limit is just as fast.
- **It learns with a delay.** It looks back 2 minutes. After a sudden change of the storage speed, its first decisions use old numbers. If it has stopped fetching, it notices a faster storage only with the next probe, after 2 to 8 minutes.
- **It sees only prefill.** It lowers the time to first token. The time to write the answer is not in the sum.
- **It sees only its own engine.** If several engines share the storage, each one notices the others only through a lower storage speed.
- **The GPU simulation is a simplification.** It assumes that prompts are cut exactly at the two token limits. Models whose prompts vLLM cuts at other places are predicted less well, and so is `long_prefill_token_threshold_adaptive`, which it does not model.
