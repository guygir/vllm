"""Local source-bound assignment/latch bridge; no installed-runtime mutation."""
from dataclasses import asdict, replace
from vllm.v1.kv_offload.tiering.mixed_assigned_router import AssignedRouter
from vllm.v1.kv_offload.tiering.mixed_bridge import RoutingBridge
from vllm.v1.kv_offload.tiering.routing_policy import RoutingAction, RoutingEstimate


class AssignedBridge(RoutingBridge):
    def __init__(self, *args, assignment_seed, assignment_mode, epsilon, max_requests,
                 init_mode='alternating', **kwargs):
        super().__init__(*args, **kwargs)
        self.router = AssignedRouter(assignment_seed=assignment_seed,
                                     assignment_mode=assignment_mode,
                                     epsilon=epsilon, max_requests=max_requests,
                                     init_mode=init_mode, **kwargs)

    def _begin(self, context):
        record = super()._begin(context)
        nested = record['prediction']
        return {**record, 'prediction': nested['prediction'],
                'assignment': nested['assignment'], 'arm': nested['arm']}


class NativeAssignedCandidate:
    def __init__(self, *args, **kwargs):
        self.bridge = AssignedBridge(*args, **kwargs)
        self.failed = False

    def route(self, context, config, latch):
        if self.failed:
            raise RuntimeError('failed assignment candidate; no retry')
        try:
            return self._route(context, config, latch)
        except BaseException:
            self.failed = True
            self._abort_best_effort(context)
            raise

    def _abort_best_effort(self, context):
        """Release a prospective assignment after a failed route. Best effort;
        the candidate stays poisoned, so this only keeps bookkeeping honest."""
        rid, attempt = context.request_id, context.attempt_id
        try:
            if (rid, attempt) in self.bridge.router.plans:
                self.bridge.router.abort(rid, attempt, 'route_failure')
            if self.bridge.pending is not None and self.bridge.pending[0] == rid:
                self.bridge.pending = None
        except BaseException:
            pass

    def _route(self, context, config, latch):
        if config.weight != self.bridge.router.weight or self.bridge.router.margin != 0:
            raise ValueError('weight mismatch or unsupported tolerance')
        record = self.bridge.begin(asdict(context))
        p, assignment = record['prediction'], record['assignment']
        selected = assignment['selected']
        estimate = None
        intervention = assignment['mode'] != 'estimated_policy'
        if intervention:
            # Explicit override via the existing native latch. A forced fetch
            # resolves through native fallback, so decision.action is 'native';
            # the analysis arm is assignment.selected, never decision.action.
            decision_config = replace(config, fallback=RoutingAction.DIRECT if selected == 'direct' else RoutingAction.NATIVE)
        else:
            decision_config = config
            estimate = RoutingEstimate(context, 'variable-geometry-exploration-v1', p['at'],
                                       p['direct_seconds'], (context.candidate_tokens-context.local_tokens)*131072 * p['fetch_observation']['seconds_per_work'],
                                       (context.prompt_tokens-context.candidate_tokens) * p['tail_observation']['seconds_per_work'],
                                       p.get('saved_service_seconds', 0), 0, True, config.weight)
        decision = latch(context, estimate, decision_config, p['at'])
        actual = decision.action.value
        if actual == 'native':
            if not intervention or selected != 'fetch' or decision.reason != 'missing_estimate':
                raise ValueError('unexpected native fallback')
            actual = 'fetch'
        if actual != selected:
            raise ValueError('native latch disagrees with assignment')
        self.bridge.commit(actual)
        return {**record,
                'selection': {'action': selected, 'mode': assignment['mode'], 'arm': selected},
                'assignment_override': intervention,
                'decision': asdict(decision),
                'estimate': None if estimate is None else asdict(estimate)}
