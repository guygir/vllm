"""Opt-in bounded native queue traces. Host completion is NOT CUDA kernel timing."""
import os,json,time,threading,functools
from pathlib import Path
_lock=threading.RLock();_file=None;_seq=0;_bytes=0;_phase={};_last={};_admitted=set()

def enabled():return bool(os.environ.get('QBENCH_TRACE_DIR'))
def emit(event,**data):
    global _file,_seq,_bytes
    if not enabled():return
    with _lock:
        if _file is None:
            d=Path(os.environ['QBENCH_TRACE_DIR']);d.mkdir(parents=True,exist_ok=True)
            # v3 restart-safety: the trace dir lives on a shared PVC that
            # survives pod restarts, and fresh pods can reuse EngineCore
            # pids; 'x' then dies on the previous incarnation's file and
            # kills the engine on its first request. Append instead.
            _file=(d/f'queue-{os.getpid()}.jsonl').open('a',buffering=1)
        if event=='scheduler_admit':
            if data['request_id'] in _admitted:raise ValueError('duplicate scheduler admission')
            _admitted.add(data['request_id'])
        _seq+=1;now=time.monotonic()
        row=dict(data);row.update(schema=1,producer_pid=os.getpid(),trace_sequence=_seq,observed_at=now,event=event)
        raw=json.dumps(row,separators=(',',':'),allow_nan=False)+'\n';_bytes+=len(raw.encode())
        if _seq>int(os.environ.get('QBENCH_TRACE_MAX_SEQ','600000')) or _bytes>int(os.environ.get('QBENCH_TRACE_MAX_BYTES',str(768*1024**2))):raise RuntimeError('queue trace bound exceeded')
        _file.write(raw)
        from vllm.v1.study_queue.shared_io import publish_native
        publish_native(event, data, now)

def phase(rid,state,**extra):
    if not enabled():return
    with _lock:
        _phase[rid]=state
        if _last.get(rid)!=(state,extra):
            _last[rid]=(state,extra);emit('resource_phase',request_id=rid,phase=state,**extra)

def snapshot(s,where):
    if not enabled():return
    running={r.request_id for r in s.running};waiting={r.request_id for r in s.waiting};holding={r.request_id for r in s.kv_holding_waiting};deferred={r.request_id for r in s.deferred_waiting}
    records=[]
    for rid,r in s.requests.items():
        n=r.num_prompt_tokens;credit=r.num_computed_tokens;flight=r.num_in_flight_tokens;stale=getattr(r,'num_stale_output_tokens',0)
        if min(n,credit,flight,stale)<0 or stale>flight:raise ValueError('native snapshot accounting')
        accepted=min(n,max(0,credit-(flight-stale)))
        state=r.status.name;resource=_phase.get(rid,'unknown')
        blocked=(state=='WAITING_FOR_REMOTE_KVS' or rid in deferred or resource in {'metadata_pending','fs_queued','fs_reading','cpu_staging','gpu_transfer_pending'})
        # Raw credit can include accepted external prefix. Never call it compute.
        known=state=='RUNNING' or credit>0 and state in {'WAITING','PREEMPTED'}
        remaining=max(0,n-credit) if known and not blocked else None
        records.append(dict(request_id=rid,status=state,queue='running' if rid in running else 'holding' if rid in holding else 'waiting' if rid in waiting else 'other',deferred=rid in deferred,resource_phase=resource,prompt_tokens=n,raw_credit_tokens=credit,raw_inflight_tokens=flight,stale_tokens=stale,accepted_or_completed_boundary=accepted,undispatched_ready_tokens=remaining,remaining_unknown=remaining is None))
    previous=getattr(s,'_qbench_snapshot',{});current={r['request_id']:r for r in records}
    changed=[r for rid,r in current.items() if previous.get(rid)!=r]
    removed=sorted(set(previous)-set(current));s._qbench_snapshot=current
    emit('scheduler_snapshot',boundary=where,changed_requests=changed,removed_requests=removed,request_count=len(current),active_limit=s.max_num_active_reqs,token_budget=s.max_num_scheduled_tokens)

def install_scheduler(cls):
    if getattr(cls,'_qbench_installed',False):raise RuntimeError('double instrumentation')
    cls._qbench_installed=True
    original_add=cls.add_request;original_schedule=cls.schedule;original_output=cls.update_from_output
    @functools.wraps(original_add)
    def add(self,request,*a,**kw):
        emit('scheduler_admit',request_id=request.request_id,prompt_tokens=request.num_prompt_tokens)
        return original_add(self,request,*a,**kw)
    @functools.wraps(original_schedule)
    def schedule(self,*a,**kw):
        snapshot(self,'before_schedule');o=original_schedule(self,*a,**kw)
        # v7.25: hand the engine's prefill limits to the controller once (budget per step, per-request cap)
        try:
            from vllm.v1.study_queue import lane_costs as _lc
            if not _lc._engine_limits:
                _sc=getattr(self,'scheduler_config',None)
                _lc.note_engine_limits(getattr(self,'max_num_scheduled_tokens',None),
                                       getattr(_sc,'long_prefill_token_threshold',0),
                                       getattr(_sc,'long_prefill_token_threshold_adaptive',False))
        except Exception:
            pass
        if enabled():
            seq=getattr(self,'_qbench_batch',0)+1;self._qbench_batch=seq
            if not hasattr(self,'_qbench_outputs'):self._qbench_outputs={}
            if o.total_num_scheduled_tokens>0:self._qbench_outputs[id(o)]=(seq,time.monotonic())
            emit('batch_dispatched',batch_id=seq,scheduled_tokens=dict(o.num_scheduled_tokens),total_tokens=o.total_num_scheduled_tokens)
            # r_g depletion-speed feed (2026-11-25): the per-step scheduled-token
            # count IS the GPU lane's service rate; lane_costs.gpu_rate_state
            # prefers this window over first-output events, which never fire on
            # prefill-only protocols (max_tokens=1 requests retire first).
            # Inert unless QBENCH_EMPIRICAL_LANES=1; requires QBENCH_TRACE_DIR
            # (set in every study cell; asserted by env_gate.py).
            if o.total_num_scheduled_tokens>0:
                from vllm.v1.study_queue import lane_costs as _lane_costs
                _lane_costs.note_gpu_work(time.monotonic(), o.total_num_scheduled_tokens)
        snapshot(self,'after_schedule');return o
    @functools.wraps(original_output)
    def output(self,scheduler_output,model_runner_output,*a,**kw):
        if enabled() and scheduler_output.total_num_scheduled_tokens>0:
            b,t=self._qbench_outputs.pop(id(scheduler_output))
            _t_out=time.monotonic()
            emit('batch_output_available',batch_id=b,scheduled_tokens=dict(scheduler_output.num_scheduled_tokens),host_dispatch_to_output_s=_t_out-t,pure_gpu_time=False)
            # v7.6 busy-time r_g feed (inert unless QBENCH_DEPLETION_BUSY=1)
            from vllm.v1.study_queue import lane_costs as _lane_costs
            _lane_costs.note_gpu_batch(t, _t_out, scheduler_output.total_num_scheduled_tokens)
        result=original_output(self,scheduler_output,model_runner_output,*a,**kw);snapshot(self,'after_output')
        try:                                                     # v7.32 PV: prefill done per request (first token out)
            from vllm.v1.study_queue import codeplete as _cp
            if _cp.pv_enabled() and scheduler_output.total_num_scheduled_tokens>0:
                _tn=time.monotonic()
                for _rid in scheduler_output.num_scheduled_tokens:
                    _r=self.requests.get(_rid)
                    if _r is None or _r.num_output_tokens>0 or _r.num_computed_tokens>=_r.num_prompt_tokens:
                        _cp.pv_note_prefill_done(_rid,_tn)
        except Exception:
            pass
        return result
    cls.add_request=add;cls.schedule=schedule;cls.update_from_output=output

def install_connector(cls):
    original_lookup=cls.get_num_new_matched_tokens;original_alloc=cls.update_state_after_alloc;original_ack=cls.observe_remote_kv_result
    @functools.wraps(original_lookup)
    def lookup(self,request,*a,**kw):
        rid=request.request_id
        if _phase.get(rid) not in {'fs_queued','fs_reading','cpu_staging','gpu_transfer_pending'}:phase(rid,'metadata_pending')
        result=original_lookup(self,request,*a,**kw)
        n,asynchronous=result
        if n is not None:phase(rid,'cpu_ready' if n>0 else 'direct_ready',matched_tokens=n,asynchronous=asynchronous)
        if n is not None and n>0:
            try:
                from vllm.v1.study_queue import codeplete as _cp
                _cp.note_handoff_start(rid)                               # v7.31 G2: KV in CPU, step count now
                if _cp.pv_enabled(): _cp.pv_note_read_done(rid, time.monotonic())   # v7.32 PV: read done
            except Exception:
                pass
        return result
    @functools.wraps(original_alloc)
    def alloc(self,request,*a,**kw):
        result=original_alloc(self,request,*a,**kw)
        if _phase.get(request.request_id)=='cpu_ready':phase(request.request_id,'gpu_transfer_pending')
        return result
    @functools.wraps(original_ack)
    def ack(self,request,*,failed):
        result=original_ack(self,request,failed=failed)
        phase(request.request_id,'transfer_failed' if failed else 'gpu_ready',accepted_prefix_credit=request.num_computed_tokens)
        if not failed:
            try:
                from vllm.v1.study_queue import codeplete as _cp
                _cp.note_storage_done(request.request_id, time.monotonic())   # v7.26: KV in GPU memory (storage lane leave)
                _cp.note_handoff_end(request.request_id, time.monotonic())    # v7.31 G2: steps from KV in CPU to KV in GPU
            except Exception:
                pass
        # avgk realized-k harvest feed (2026-11-26 ~00:30Z): the ack is the
        # authoritative measurement point -- the snapshot view structurally
        # misses realized k (P-leg requests leave the view between two
        # decisions). Inert unless the request was registered by an avgk
        # FETCH decision; never blocks the platform call.
        try:
            from vllm.v1.study_queue import codeplete as _codeplete
            _codeplete.note_realized_k(request.request_id,
                                       int(request.num_computed_tokens or 0))
        except Exception:
            pass
        return result
    cls.get_num_new_matched_tokens=lookup;cls.update_state_after_alloc=alloc;cls.observe_remote_kv_result=ack

def forward_category(tokens):
    """Bind work to actual scheduler admission, not synthetic ID spelling."""
    with _lock:
        matched=set(tokens)&_admitted
        if matched and matched!=set(tokens):raise ValueError('mixed admitted/unadmitted forward')
        return 'model_forward' if matched else 'model_internal_forward'
