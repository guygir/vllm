"""Local bridge candidate; not installed in the native scheduler.

A synchronous begin/commit pair surrounds native choice. Receipts are consumed
before begin. Any inconsistent lifecycle fails closed and poisons the bridge.
Native fallback is not assumed to be a successful fetch: commit requires the
actual resolved route explicitly. Retries/reused native IDs are unsupported.
"""
from vllm.v1.kv_offload.tiering.mixed_adapter import LocalRouter
from vllm.v1.kv_offload.tiering.online_completion_feed import CompletionFeed
class RoutingBridge:
 def __init__(self,path,run_id,model_id,clock,*,abstention_seconds,weight=0,service_a=0,service_b=0):
  self.feed=CompletionFeed(path,run_id);self.router=LocalRouter(abstention_seconds=abstention_seconds,weight=weight,service_a=service_a,service_b=service_b)
  import os
  from vllm.v1.study_queue.shared_io import Consumer
  root=os.environ.get('QBENCH_SHARED_IO_DIR')
  self.shared_io=Consumer(root,os.environ['QBENCH_SHARED_IO_RUN'],clock) if root else None
  self.model_id=model_id;self.clock=clock;self.identities={};self.pending=None;self.failed=False;self.native_bypasses={}
 def _guard(self,fn,*args):
  if self.failed:raise RuntimeError('bridge failed; no retry')
  try:return fn(*args)
  except BaseException:self.failed=True;raise
 def register_native_bypass(self,rid,reason,at):
  return self._guard(self._register_native_bypass,rid,reason,at)
 def _register_native_bypass(self,rid,reason,at):
  from math import isfinite
  if rid in self.identities or rid in self.native_bypasses or not isinstance(rid,str) or not rid or not isinstance(reason,str) or not reason or not isfinite(at):raise ValueError('unique native bypass identity/reason/time required')
  self.native_bypasses[rid]={'reason':reason,'native_finished_at':at,'consumed':False}
 def resolve_fetch_unavailable(self,rid,attempt,t):
  return self._guard(self._resolve_fetch_unavailable,rid,attempt,t)
 def _resolve_fetch_unavailable(self,rid,attempt,t):
  if self.pending is not None or self.identities.get(rid)!=(rid,attempt):raise ValueError('native resolution identity/boundary')
  self.router.resolve_fetch_unavailable(rid,attempt,t)
 def begin(self,context):return self._guard(self._begin,context)
 def _begin(self,c):
  if self.pending is not None:raise ValueError('uncommitted decision')
  if c['model_id']!=self.model_id:raise ValueError('model identity')
  rid=c['request_id'];attempt=c['attempt_id']
  if rid in self.identities or rid in self.native_bypasses:raise ValueError('duplicate native ID; scheduler must use its latch')
  rows=[]
  def accept(r):
   if r['endpoint']!='validated_P_response_with_handoff' or r['decode_completion_required'] is not False:raise ValueError('preparation endpoint')
   if r['request_id'] in self.native_bypasses:
    b=self.native_bypasses[r['request_id']]
    if b['consumed'] or not r['submitted_at']<=b['native_finished_at']<=r['p_finished_at']<=r['publisher_available_at']<=r['observation_available_at']:raise ValueError('native bypass completion order')
    b['consumed']=True;rows.append({**r,'model_admission':'native_bypass_unmodelled','native_bypass':dict(b)});return
   key=self.identities[r['request_id']]
   state=self.router.attempts[key]
   if not r['submitted_at']<=state['prediction']['at']<=r['p_finished_at']<=r['publisher_available_at']<=r['observation_available_at']:raise ValueError('receipt clock order')
   self.router.prepared(*key,r['p_finished_at'],r['observation_available_at'],endpoint=r['endpoint']);rows.append({**r,'model_admission':'native_direct_unmodelled'} if state['path']=='native_direct_unmodelled' else r)
  io_receipts=self.shared_io.poll() if self.shared_io is not None else []
  status=self.feed.poll(self.clock,accept)
  if status.get('read_budget_exhausted'):raise ValueError('receipt backlog exceeds bounded poll')
  t=self.clock();geometry=(c['prompt_tokens'],c['local_tokens'],c['candidate_tokens'])
  p=self.router.decision(rid,attempt,geometry,t)
  self.identities[rid]=(rid,attempt);self.pending=(rid,attempt,t)
  result={'prediction':p,'consumed':rows,'feed':status}
  if self.shared_io is not None:result['shared_io_shadow']={'state':self.shared_io.snapshot(t),'consumed':io_receipts}
  return result
 def commit(self,actual_path):return self._guard(self._commit,actual_path)
 def _commit(self,path):
  if self.pending is None:raise ValueError('no pending decision')
  rid,attempt,t=self.pending;self.router.commit(rid,attempt,path,t);self.pending=None
 def ready(self,event):return self._guard(self._ready,event)
 def _ready(self,e):
  if self.pending is not None:raise ValueError('readiness before commit')
  rid=e['request_id'];key=self.identities[rid]
  if e['event']!='scheduler_kv_ready' or e['attempt_id']!=key[1] or e['readiness_qualified'] is not True or e['core_load_failed'] is not False:raise ValueError('unqualified readiness')
  self.router.ready(*key,e['accepted_prefix_tokens'],e['monotonic'])
