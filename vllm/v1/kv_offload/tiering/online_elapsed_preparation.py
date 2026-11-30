from .elapsed_path_cost import ObservedPathCost
class FetchElapsedCost:
 def __init__(self):self.fetch=ObservedPathCost();self.tail=ObservedPathCost();self.tails={}
 def decision(self,rid,prefix_bytes,tail_tokens,t):
  if isinstance(tail_tokens,bool) or not isinstance(tail_tokens,int) or tail_tokens<=0:raise ValueError('tail work')
  a=self.fetch.estimate(t);b=self.tail.estimate(t)
  self.fetch.admit(rid,prefix_bytes,t);self.tails[rid]=tail_tokens
  ready=None if a['seconds_per_work'] is None else prefix_bytes*a['seconds_per_work']
  suffix=None if b['seconds_per_work'] is None else tail_tokens*b['seconds_per_work']
  return {'predicted_ready_s':ready,'predicted_preparation_s':None if ready is None or suffix is None else ready+suffix,'fetch_cost':a,'tail_cost':b,'unavailable':ready is None or suffix is None}
 def ready(self,rid,t):self.fetch.complete(rid,t,t);self.tail.admit(rid,self.tails[rid],t)
 def prepared(self,r):
  if r['endpoint']!='validated_P_response_with_handoff' or r['decode_completion_required']:raise ValueError('endpoint')
  if not r['submitted_at']<=r['p_finished_at']<=r['observation_available_at']:raise ValueError('clock')
  self.tail.complete(r['request_id'],r['p_finished_at'],r['observation_available_at'])

class OnlinePreparation(FetchElapsedCost):
 def __init__(self,window=30):
  if window!=30:raise ValueError('frozen30s window')
  super().__init__();self.requests=self.fetch.jobs
