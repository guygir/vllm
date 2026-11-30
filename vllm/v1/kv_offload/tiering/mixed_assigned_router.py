"""Local integration against the corrected router; not installed in vLLM."""
from vllm.v1.kv_offload.tiering.mixed_adapter import LocalRouter
from vllm.v1.kv_offload.tiering.mixed_assignment import AssignmentPolicy

class AssignedRouter(LocalRouter):
    def __init__(self, *, assignment_seed, assignment_mode, epsilon, max_requests,
                 init_mode='alternating', **kwargs):
        super().__init__(**kwargs)
        self.assignment = AssignmentPolicy(seed=assignment_seed, mode=assignment_mode,
                                           epsilon=epsilon, max_requests=max_requests,
                                           init_mode=init_mode)
        self.plans = {}

    def decision(self, rid, attempt, geometry, t):
        key = (rid, attempt)
        if len(self.plans) >= self.assignment.limit:
            raise ValueError('total candidate admission budget exhausted')
        if key in self.plans:
            raise ValueError('duplicate decision must use native latch')
        prediction = super().decision(rid, attempt, geometry, t)
        if prediction['reason'] == 'unsupported_geometry':
            raise ValueError('unsupported native geometry')
        if prediction['reason'] == 'no_additional_hit':
            plan = dict(request_id=rid,selected='direct',mode='deterministic_no_hit',selected_probability=1.0,probability_fetch=0.0)
        else:
            plan = self.assignment.plan(rid, prediction)
        self.plans[key] = plan
        # The unmodified prediction is retained; assignment never becomes a
        # fabricated estimate. 'arm' is the analysis key, because a forced fetch
        # resolves through native fallback and its decision.action is 'native'.
        return {'prediction': prediction, 'assignment': dict(plan), 'arm': plan['selected']}

    def abort(self, rid, attempt, reason):
        key = (rid, attempt)
        if key not in self.plans:
            raise ValueError('no prospective assignment to abort')
        row = dict(self.plans[key],aborted=True,abort_reason=reason) if self.plans[key]['mode']=='deterministic_no_hit' else self.assignment.abort(rid, reason)
        self.attempts.pop(key, None)
        self.plans.pop(key, None)
        return row

    def commit(self, rid, attempt, actual_path, t):
        self.advance(t)
        key = (rid, attempt)
        state = self.attempts[key]
        if t != state['prediction']['at'] or state['path'] is not None:
            raise ValueError('single actual-path commit at decision boundary required')
        if actual_path != self.plans[key]['selected']:
            raise ValueError('native latch disagrees with assignment')
        if self.plans[key]['mode'] != 'deterministic_no_hit':
            self.assignment.commit(rid, actual_path)
        if actual_path == 'direct':
            self.direct.admit(key, state['geometry'][0]-state['geometry'][1], t)
        else:
            self.fetch.admit(key, (state['geometry'][2]-state['geometry'][1])*131072, t)
        state['path'] = actual_path
