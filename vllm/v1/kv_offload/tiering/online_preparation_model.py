"""Prospective shadow model; rates use observation availability, not future D results.

This is not a deployed scheduler estimator. Preparation-tail work measures the
ready-to-validated-P-response pipeline with separately gated availability, not isolated GPU execution.
"""
from .online_causal_rate import CausalRate
from .observed_completion_rate import ObservedCompletionRate

class OnlinePreparation:
    def __init__(self,window=30):
        self.storage=CausalRate(window);self.preparation=ObservedCompletionRate(window)
        self.requests={};self.last=None

    def _time(self,t):
        if self.last is not None and t<self.last:raise ValueError('observation order reversed')
        self.last=t

    def decision(self,rid,storage_bytes,tail_tokens,t):
        self._time(t)
        if rid in self.requests or not isinstance(tail_tokens,int) or tail_tokens<=0:
            raise ValueError('duplicate request or invalid tail')
        sr=self.storage.estimate(t);pr=self.preparation.estimate(t)
        ready=None if sr['rate'] is None else (sr['pending_work']+storage_bytes)/sr['rate']
        prep=None if ready is None or pr['rate'] is None else ready+tail_tokens/pr['rate']
        self.storage.admit(rid,storage_bytes,t)
        self.requests[rid]={'tail_tokens':tail_tokens,'phase':'fetch'}
        return {'predicted_ready_s':ready,'predicted_preparation_s':prep,
                'storage':sr,'preparation_tail':pr,
                'unavailable':ready is None or prep is None}

    def ready(self,rid,t):
        self._time(t)
        if self.requests[rid]['phase']!='fetch':raise ValueError('duplicate ready')
        self.storage.complete(rid,t)
        self.preparation.admit(rid,self.requests[rid]['tail_tokens'],t)
        self.requests[rid]['phase']='prepared_tail_pending'

    def prepared(self,receipt):
        t=receipt['observation_available_at'];self._time(t);rid=receipt['request_id']
        if receipt['endpoint']!='validated_P_response_with_handoff' or receipt['decode_completion_required']:
            raise ValueError('wrong completion endpoint')
        if not receipt['submitted_at']<=receipt['p_finished_at']<=t:raise ValueError('receipt clock order')
        if self.requests[rid]['phase']!='prepared_tail_pending':raise ValueError('completion before ready or duplicate')
        self.preparation.complete(rid,receipt["p_finished_at"],t);self.requests[rid]['phase']='complete'
