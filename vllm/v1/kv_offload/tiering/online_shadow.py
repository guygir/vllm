"""Shadow only: observes native routes; never returns a RoutingEstimate."""
from .online_elapsed_preparation import OnlinePreparation
from .online_completion_feed import CompletionFeed

class LiveShadow:
    def __init__(self,path,run_id,clock):
        self.model=OnlinePreparation(30);self.feed=CompletionFeed(path,run_id)
        self.clock=clock;self.consumed=[];self.unsupported=set()

    def consume(self):
        rows=[]
        def accept(r):
            rid=r['request_id']
            if rid in self.unsupported:
                rows.append({**r,'model_used':False,'reason':'unsupported_request'})
            else:
                self.model.prepared(r);rows.append({**r,'model_used':True})
        status=self.feed.poll(self.clock,accept)
        self.consumed.extend(rows)
        return rows,status

    def observe(self,event):
        kind=event['event'];rid=event['request_id'];t=event['monotonic']
        if kind=='routing_decision':
            c=event['context']
            supported=(c['prompt_tokens'],c['candidate_tokens'],c['local_tokens'])==(4096,2048,0) and event['effective_action']=='native'
            if not supported:
                self.unsupported.add(rid);return {'supported':False,'reason':'outside_qualified_fetch_scope','policy_changed':False}
            prediction=self.model.decision(rid,2048*131072,2048,t)
            return {'supported':True,'policy_changed':False,**prediction}
        if kind=='scheduler_kv_ready' and rid in self.model.requests:
            if event['accepted_prefix_tokens']!=2048:raise ValueError('unexpected accepted prefix')
            self.model.ready(rid,t)
        return None
