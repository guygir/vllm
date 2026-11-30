"""Physical completion rate with strictly causal observation availability.

Local candidate only. Unknown completion remains pending until observed.
No GPU-capacity claim: work completes at validated P HTTP response.
"""
from math import isfinite

class ObservedCompletionRate:
    def __init__(self, window=30.0):
        if not isfinite(window) or window <= 0: raise ValueError('window')
        self.window=window; self.jobs={}; self.origin=None; self.last=None

    def advance(self,t):
        if not isfinite(t) or (self.last is not None and t<self.last):
            raise ValueError('observation order')
        if self.origin is None:self.origin=t
        self.last=t

    def admit(self,rid,work,t):
        if rid in self.jobs or isinstance(work,bool) or not isinstance(work,int) or work<=0:
            raise ValueError('unique id and positive integer work required')
        self.advance(t)
        self.jobs[rid]={'work':work,'start':t,'end':None,'available':None}

    def complete(self,rid,completed_at,available_at):
        j=self.jobs[rid]
        if j['end'] is not None:raise ValueError('duplicate completion')
        if not isfinite(completed_at) or not j['start']<=completed_at<=available_at:
            raise ValueError('completion clock order')
        self.advance(available_at)
        j['end']=completed_at;j['available']=available_at

    def estimate(self,t):
        self.advance(t);cutoff=t-self.window
        intervals=[];work=0;pending=0
        for j in self.jobs.values():
            if j['start']>=t:continue
            known=j['available'] is not None and j['available']<t
            end=j['end'] if known else t
            a=max(cutoff,j['start']);b=min(t,end)
            if b>a:intervals.append((a,b))
            if known:
                if cutoff<=end<t:work+=j['work']
            else:pending+=j['work']
        busy=0;last=None
        for a,b in sorted(intervals):
            if last is None or a>last:busy+=b-a
            elif b>last:busy+=b-last
            last=b if last is None else max(last,b)
        reason=('warmup' if t-self.origin<self.window else
                'idle' if busy<=0 else 'no_completed_work' if work<=0 else None)
        return {'rate':None if reason else work/busy,'reason':reason,
                'busy_seconds':busy,'completed_work':work,'pending_work':pending,
                'window_seconds':self.window}
