"""Prospective reproducible route assignments. No fitted exploration default.

v2 corrections over v1 (local only; v1 and its installed runtime are untouched):
  1. Draws are keyed on a monotone admission index consumed by plan(), not by
     the commit count. A planned-but-uncommitted request therefore consumes its
     own draw and cannot shift the draws of later admissions.
  2. An explicit abort() path exists for a planned request that never commits.
     Aborts consume the prospective admission budget (conservative and
     reproducible), but never restore or reuse a draw.
  3. Zero exploration in exploration mode reproduces the corrected deterministic
     alternating initialization fallback. Randomized missing-estimate
     initialization must be requested explicitly via init_mode='randomized'.
"""
from hashlib import sha256
from math import isfinite


class AssignmentPolicy:
    def __init__(self, *, seed, mode, epsilon, max_requests, init_mode='alternating'):
        if not isinstance(seed, str) or not seed or mode not in ('diagnostic', 'exploration'):
            raise ValueError('explicit seed and mode required')
        if init_mode not in ('alternating', 'randomized'):
            raise ValueError('init_mode must be alternating or randomized')
        if type(epsilon) not in (int, float) or not isfinite(epsilon) or not 0 <= epsilon <= .5:
            raise ValueError('explicit exploration probability in [0,.5] required')
        if mode == 'diagnostic' and epsilon != 0:
            raise ValueError('diagnostic uses fixed independent 1:1 assignment')
        if mode == 'exploration' and epsilon == 0 and init_mode != 'alternating':
            raise ValueError('zero exploration requires deterministic alternating initialization')
        if type(max_requests) is not int or max_requests <= 0:
            raise ValueError('finite request bound required')
        self.seed, self.mode, self.epsilon, self.limit = seed, mode, epsilon, max_requests
        self.init_mode = init_mode
        # planned is the admission ordinal and is consumed by plan(), never by
        # commit(). committed is reporting only and never gates the sequence.
        self.planned = 0
        self.committed = 0
        self.committed_fallbacks = 0
        self.used = set()
        self.pending = None
        self.aborted = []

    def _draw(self, index):
        key = f'{self.seed}\0{index}'.encode()
        return int.from_bytes(sha256(key).digest()[:8], 'big')

    def plan(self, rid, prediction):
        if self.pending is not None:
            raise ValueError('uncommitted assignment; abort or commit first')
        if rid in self.used:
            raise ValueError('duplicate committed request identity')
        if self.planned >= self.limit:
            raise ValueError('prospective admission budget exhausted')
        if not isinstance(rid, str) or not rid:
            raise ValueError('request identity required')
        action = prediction['action']
        missing = action == 'native' and prediction['reason'] == 'missing_path_observation'
        if action not in ('direct', 'fetch') and not missing:
            raise ValueError('invalid or unsupported prediction cannot be explored')

        # The admission ordinal is consumed before any outcome is known. Neither
        # outcomes nor model scores seed draws.
        index = self.planned
        self.planned += 1
        self.used.add(rid)  # Admission identity stays consumed even after abort.
        draw_integer = self._draw(index)
        draw = draw_integer / 2**64

        if self.mode == 'diagnostic':
            p_fetch, label = .5, 'randomized_diagnostic'
        elif missing and self.init_mode == 'alternating':
            # Mirror the corrected Initialization: first committed fallback is
            # direct, then fetch, then direct, ...
            p_fetch = 1.0 if self.committed_fallbacks % 2 else 0.0
            label = 'alternating_initialization_fallback'
        elif missing:
            p_fetch, label = .5, 'randomized_missing_observation_fallback'
        else:
            p_fetch = self.epsilon if action == 'direct' else 1 - self.epsilon
            label = 'estimated_policy'
        selected = 'fetch' if draw < p_fetch else 'direct'
        if self.mode == 'exploration' and not missing and selected != action:
            label = 'explicit_exploration'
        result = dict(index=index, request_id=rid, mode=label, selected=selected,
                      predicted_action=action, probability_fetch=p_fetch,
                      selected_probability=p_fetch if selected == 'fetch' else 1 - p_fetch,
                      draw_uint64=draw_integer, seed=self.seed, init_mode=self.init_mode)
        self.pending = result
        return dict(result)

    def commit(self, rid, actual):
        if self.pending is None or (rid, actual) != (self.pending['request_id'], self.pending['selected']):
            raise ValueError('actual route differs from prospective assignment')
        if self.pending['mode'].endswith('initialization_fallback'):
            self.committed_fallbacks += 1
        self.used.add(rid)
        self.committed += 1
        self.pending = None

    def abort(self, rid, reason):
        """Record a planned request that will not commit. Consumes the draw."""
        if self.pending is None or self.pending['request_id'] != rid:
            raise ValueError('no pending assignment for abort')
        row = dict(self.pending)
        row.update(aborted=True, abort_reason=reason)
        self.pending = None
        self.aborted.append(row)
        return dict(row)
