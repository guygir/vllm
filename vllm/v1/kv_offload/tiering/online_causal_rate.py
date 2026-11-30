"""Local prototype: completion bytes / observed busy time; not deployed."""
from collections import deque
from math import isfinite

class CausalRate:
    def __init__(self, window=30.0):
        if not isfinite(window) or window<=0: raise ValueError('window')
        self.window=window; self.pending={}; self.seen=set()
        self.intervals=deque(); self.completions=deque()
        self.origin=None; self.last=None
        self.same_time_admitted=0;self.same_time_completed=0

    def advance(self,t):
        if not isfinite(t) or (self.last is not None and t<self.last):
            raise ValueError('time must be finite and nondecreasing')
        if self.last is None or t>self.last:
            self.same_time_admitted=0;self.same_time_completed=0
        if self.origin is None:self.origin=t
        if self.last is not None and self.pending and t>self.last:
            if self.intervals and self.intervals[-1][1]==self.last:
                self.intervals[-1]=(self.intervals[-1][0],t)
            else:self.intervals.append((self.last,t))
        self.last=t
        cutoff=t-self.window
        while self.intervals and self.intervals[0][1]<=cutoff:self.intervals.popleft()
        while self.completions and self.completions[0][0]<cutoff:self.completions.popleft()

    def admit(self,rid,work,t):
        if rid in self.seen or not isinstance(work,int) or isinstance(work,bool) or work<=0:
            raise ValueError('unique id and positive integer work required')
        self.advance(t);self.pending[rid]=work;self.seen.add(rid);self.same_time_admitted+=work

    def complete(self,rid,t):
        if rid not in self.pending:raise ValueError('orphan or duplicate completion')
        self.advance(t);work=self.pending.pop(rid);self.completions.append((t,work));self.same_time_completed+=work

    def estimate(self,t):
        self.advance(t);cutoff=t-self.window
        busy=sum(max(0,b-max(a,cutoff)) for a,b in self.intervals)
        # Equal-time completions are excluded regardless of ingestion tie order.
        work=sum(w for end,w in self.completions if cutoff<=end<t)
        reason=('warmup' if t-self.origin<self.window else
                'idle' if busy<=0 else 'no_completed_work' if work<=0 else None)
        return {'rate':None if reason else work/busy,'reason':reason,
                'busy_seconds':busy,'completed_work':work,
                'pending_work':sum(self.pending.values())-self.same_time_admitted+self.same_time_completed,'window_seconds':self.window}
