"""Causal per-request elapsed cost; deliberately not aggregate capacity."""
from math import isfinite
class ObservedPathCost:
 def __init__(self,window=30.,minimum=8):
  if not isfinite(window) or window<=0 or isinstance(minimum,bool) or not isinstance(minimum,int) or minimum<1:raise ValueError('configuration')
  self.window=window;self.minimum=minimum;self.jobs={};self.origin=None;self.last=None
 def advance(self,t):
  if not isfinite(t) or self.last is not None and t<self.last:raise ValueError('observation order')
  if self.origin is None:self.origin=t
  self.last=t
 def admit(self,rid,work,t):
  if rid in self.jobs or isinstance(work,bool) or not isinstance(work,int) or work<=0:raise ValueError('identity/work')
  self.advance(t);self.jobs[rid]={'work':work,'start':t,'end':None,'available':None}
 def complete(self,rid,end,available):
  j=self.jobs[rid]
  if j.get('retired_at') is not None or j['end'] is not None or not isfinite(end) or not j['start']<end<=available:raise ValueError('completion')
  self.advance(available);j.update(end=end,available=available)
 def retire(self,rid,t,reason):
  j=self.jobs[rid]
  if j['end'] is not None or j.get('retired_at') is not None or not isinstance(reason,str) or not reason or t<j['start']:raise ValueError('retirement')
  self.advance(t);j.update(retired_at=t,retirement_reason=reason)
 def estimate(self,t):
  self.advance(t)
  rows=[j for j in self.jobs.values() if j.get('retired_at') is None and j['available'] is not None and j['available']<t and t-self.window<=j['end']<t]
  seconds=sum(j['end']-j['start'] for j in rows);work=sum(j['work'] for j in rows)
  reason='warmup' if t-self.origin<self.window else 'insufficient_completed_paths' if len(rows)<self.minimum else None
  return {'seconds_per_work':None if reason else seconds/work,'reason':reason,'completed_paths':len(rows),'elapsed_seconds_sum':seconds,'completed_work':work,'window_seconds':self.window,'pending_work':sum(j['work'] for j in self.jobs.values() if j.get('retired_at') is None and j['start']<t and (j['available'] is None or j['available']>=t))}
