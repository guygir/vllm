"""Local pre-choice integration candidate; caller supplies native latch callback."""
from dataclasses import asdict,replace
from vllm.v1.kv_offload.tiering.mixed_bridge import RoutingBridge
from vllm.v1.kv_offload.tiering.mixed_initialization import Initialization
from vllm.v1.kv_offload.tiering.routing_policy import RoutingAction,RoutingEstimate
class NativeCandidate:
 def __init__(self,*args,**kwargs):
  self.bridge=RoutingBridge(*args,**kwargs);self.initialization=Initialization();self.failed=False
 def route(self,context,config,latch):
  if self.failed:raise RuntimeError('native candidate failed; no retry')
  try:return self._route(context,config,latch)
  except BaseException:self.failed=True;raise
 def _route(self,c,config,latch):
  if config.weight!=self.bridge.router.weight or self.bridge.router.margin!=0:raise ValueError('configured weight mismatch or unsupported tolerance')
  if (c.prompt_tokens,c.local_tokens,c.candidate_tokens)!=(4096,0,2048):raise ValueError('outside coverage geometry')
  record=self.bridge.begin(asdict(c));p=record['prediction'];selection=self.initialization.select(p)
  estimate=None;decision_config=config
  if selection['mode']=='explicit_initialization_fallback':
   decision_config=replace(config,fallback=RoutingAction.DIRECT if selection['action']=='direct' else RoutingAction.NATIVE)
  else:
   ready=268435456*p['fetch_observation']['seconds_per_work']
   tail=2048*p['tail_observation']['seconds_per_work']
   estimate=RoutingEstimate(c,'elapsed-mixed-local-v1' if config.weight==0 else 'elapsed-weighted-prototype-v1',p['at'],p['direct_seconds'],ready,tail,p.get('saved_service_seconds',0),0,True,config.weight)
  # Native manager owns latching; caller supplies its exact context-bound call.
  decision=latch(c,estimate,decision_config,p['at'])
  actual=decision.action.value
  if actual=='native':
   if selection!={'action':'fetch','mode':'explicit_initialization_fallback'} or decision.reason!='missing_estimate':raise ValueError('unexpected native fallback')
   actual='fetch'
  if actual!=selection['action']:raise ValueError('native choice differs from candidate')
  self.bridge.commit(actual);self.initialization.commit(actual)
  return {**record,'selection':selection,'decision':asdict(decision),'estimate':None if estimate is None else asdict(estimate)}
