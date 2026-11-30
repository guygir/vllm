"""Local w=0 integration prototype. Not deployed or mixed-policy qualified.

abstention_seconds is an explicit operational tolerance, not an error bound.
No production tolerance or initialization protocol is chosen by this module.
"""
from copy import deepcopy
from math import isfinite
from vllm.v1.kv_offload.tiering.mixed_direct_rate import ObservedCompletionRate
from vllm.v1.kv_offload.tiering.mixed_fetch_cost import ObservedPathCost

def choose(direct, fetch, abstention_seconds):
    if not isfinite(abstention_seconds) or abstention_seconds < 0:
        raise ValueError('explicit nonnegative operational tolerance required')
    if direct is None or fetch is None:
        return 'native', 'missing_path_observation'
    if not all(isfinite(v) and v >= 0 for v in (direct, fetch)):
        return 'native', 'invalid_prediction'
    delta = fetch - direct
    if abstention_seconds > 0 and abs(delta) <= abstention_seconds:
        return 'native', 'ambiguous_margin'
    return ('fetch', 'predicted_faster') if delta < 0 else ('direct', 'tie_or_direct_faster')

def validate_weight(weight, a, b):
    if any(not isfinite(v) or v < 0 for v in (weight,a,b)):
        raise ValueError('finite nonnegative weight and service coefficients required')
    if weight > 0 and a == b == 0:
        raise ValueError('positive weight requires an explicit service proxy')

def choose_weighted(direct, fetch, tolerance, weight, saving):
    validate_weight(weight,saving,0)
    if weight == 0:
        return choose(direct,fetch,tolerance)
    base=choose(direct,fetch,tolerance)
    if direct is None or fetch is None or not all(isfinite(v) and v >= 0 for v in (direct,fetch)):
        return base
    margin=weight*saving-(fetch-direct)
    if not isfinite(margin):raise ValueError('weighted margin overflow')
    if tolerance > 0 and abs(margin) <= tolerance:
        return 'native','ambiguous_margin'
    return ('fetch','weighted_cost') if margin > 0 else ('direct','weighted_cost')

class LocalRouter:
    def __init__(self, *, abstention_seconds, weight=0, service_a=0, service_b=0):
        choose(None, None, abstention_seconds)
        validate_weight(weight, service_a, service_b)
        self.weight, self.service_a, self.service_b = weight, service_a, service_b
        self.margin = abstention_seconds
        self.direct = ObservedPathCost(30, 8)
        self.fetch = ObservedPathCost(30, 8)
        self.tail = ObservedPathCost(30, 8)
        self.attempts = {}
        self.last = None

    def advance(self, t):
        if not isfinite(t) or self.last is not None and t < self.last:
            raise ValueError('observation order')
        self.last = t

    def decision(self, rid, attempt, geometry, t):
        if not isinstance(rid, str) or not rid or type(attempt) is not int or attempt < 0:
            raise ValueError('request/attempt identity')
        self.advance(t);key = (rid, attempt);geometry = tuple(geometry)
        if key in self.attempts:
            old = self.attempts[key]
            if old['geometry'] != geometry:
                raise ValueError('changed latched geometry')
            return deepcopy(old['prediction'])
        if (len(geometry) != 3 or any(type(v) is not int for v in geometry)
                or not 0 <= geometry[1] <= geometry[2] < geometry[0]):
            pred = {'action':'native','reason':'unsupported_geometry','at':t,
                    'direct_seconds':None,'fetch_seconds':None}
        else:
            # Peek advances time but does not admit counterfactual work.
            a=self.direct.estimate(t);b=self.fetch.estimate(t);c=self.tail.estimate(t)
            direct=None if a['seconds_per_work'] is None else (geometry[0]-geometry[1])*a['seconds_per_work']
            fetch=None if b['seconds_per_work'] is None or c['seconds_per_work'] is None else (geometry[2]-geometry[1])*131072*b['seconds_per_work']+(geometry[0]-geometry[2])*c['seconds_per_work']
            saving = self.service_a * (geometry[2]-geometry[1]) + self.service_b * (geometry[2]*(geometry[2]+1)-geometry[1]*(geometry[1]+1)) / 2
            action,reason = ('direct','no_additional_hit') if geometry[2] == geometry[1] else choose_weighted(direct,fetch,self.margin,self.weight,saving)
            pred={'action':action,'reason':reason,'at':t,'direct_seconds':direct,
                  'fetch_seconds':fetch,'direct_observation':a,'fetch_observation':b,
                  'tail_observation':c,'operational_tolerance_seconds':self.margin}
        if self.weight > 0 and pred['reason'] != 'unsupported_geometry':
            pred.update(weight=self.weight,saved_service_seconds=saving,service_a=self.service_a,service_b=self.service_b)
        self.attempts[key]={'geometry':geometry,'prediction':pred,'path':None,
                            'ready':False,'completed':False}
        return deepcopy(pred)

    def commit(self, rid, attempt, actual_path, t):
        self.advance(t);key=(rid,attempt);s=self.attempts[key]
        if t != s['prediction']['at']:
            raise ValueError('commit must share the decision boundary')
        if s['path'] is not None or actual_path not in ('direct','fetch'):
            raise ValueError('single actual path required')
        if s['prediction']['reason'] == 'unsupported_geometry':
            raise ValueError('unsupported observations must not train models')
        if s['prediction']['action'] not in ('native',actual_path):
            raise ValueError('actual route differs from latched choice')
        if actual_path=='direct':self.direct.admit(key,s['geometry'][0]-s['geometry'][1],t)
        else:self.fetch.admit(key,(s['geometry'][2]-s['geometry'][1])*131072,t)
        s['path']=actual_path

    def ready(self, rid, attempt, accepted_prefix, t):
        self.advance(t);key=(rid,attempt);s=self.attempts[key]
        if s['path']!='fetch' or s['ready'] or accepted_prefix!=s['geometry'][2]:
            raise ValueError('unexpected accepted prefix/readiness')
        self.fetch.complete(key,t,t);self.tail.admit(key,s['geometry'][0]-s['geometry'][2],t);s['ready']=True

    def resolve_fetch_unavailable(self, rid, attempt, t):
        self.advance(t);key=(rid,attempt);s=self.attempts[key]
        if s['path']!='fetch' or s['ready'] or s['completed']:
            raise ValueError('unexpected native fetch resolution')
        self.fetch.retire(key,t,'native_lookup_returned_zero')
        s.update(path='native_direct_unmodelled',resolved_at=t)

    def prepared(self, rid, attempt, physical_end, available_at, *, endpoint):
        if endpoint!='validated_P_response_with_handoff':
            raise ValueError('preparation endpoint required')
        self.advance(available_at);key=(rid,attempt);s=self.attempts[key]
        if s['completed'] or s['path'] is None:
            raise ValueError('unadmitted or duplicate completion')
        if s['path']=='native_direct_unmodelled':
            if not s['resolved_at']<=physical_end<=available_at:raise ValueError('native resolution completion order')
        elif s['path']=='direct':self.direct.complete(key,physical_end,available_at)
        else:
            if not s['ready']:raise ValueError('fetch preparation before readiness')
            self.tail.complete(key,physical_end,available_at)
        s['completed']=True
