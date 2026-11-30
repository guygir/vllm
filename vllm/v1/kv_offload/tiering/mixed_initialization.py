"""Explicit committed fallback alternation; local coverage-canary candidate."""
class Initialization:
 def __init__(self):self.committed_fallbacks=0;self.pending=None
 def select(self,prediction):
  if self.pending is not None:raise ValueError('uncommitted initialization choice')
  if prediction['action'] in ('direct','fetch'):
   choice={'action':prediction['action'],'mode':('estimated_weighted' if prediction.get('weight',0)>0 else 'estimated_w0')}
  elif prediction['reason']=='missing_path_observation':
   choice={'action':('direct' if self.committed_fallbacks%2==0 else 'fetch'),'mode':'explicit_initialization_fallback'}
  else:raise ValueError('unsupported or invalid prediction cannot initialize')
  self.pending=dict(choice);return dict(choice)
 def commit(self,actual_path):
  if self.pending is None or actual_path!=self.pending['action']:raise ValueError('initialization commitment mismatch')
  if self.pending['mode']=='explicit_initialization_fallback':self.committed_fallbacks+=1
  self.pending=None
