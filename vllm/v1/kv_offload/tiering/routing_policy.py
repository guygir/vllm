# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure fetch/recompute decisions from externally calibrated estimates.

This module does not perform lookup, enqueue transfers or modify scheduler state.
Timing estimates include queue waits; service savings exclude those waits.
"""

import math
from dataclasses import dataclass
from enum import Enum


class RoutingAction(str, Enum):
    DIRECT = "direct"
    FETCH = "fetch"
    NATIVE = "native"


@dataclass(frozen=True)
class RoutingContext:
    """Identity and prefix geometry of one admission attempt."""

    request_id: str
    attempt_id: int
    model_id: str
    prompt_tokens: int
    local_tokens: int
    candidate_tokens: int

    def __post_init__(self) -> None:
        counts = (
            self.attempt_id,
            self.prompt_tokens,
            self.local_tokens,
            self.candidate_tokens,
        )
        if any(type(value) is not int or value < 0 for value in counts):
            raise ValueError("Token counts and attempt_id must be nonnegative integers")
        if not 0 <= self.local_tokens <= self.candidate_tokens <= self.prompt_tokens:
            raise ValueError("Expected 0 <= local_tokens <= candidate_tokens <= prompt")
        if not self.request_id or not self.model_id:
            raise ValueError("Request and model identities are required")


@dataclass(frozen=True)
class RoutingEstimate:
    """Prospective durations, bound to one exact request context.

    fetch_seconds ends at GPU readiness; suffix_seconds starts there and includes
    later prefill waiting. uncertainty_seconds bounds the decision margin error,
    including any weighted service-estimate error, for the selected weight.
    """

    context: RoutingContext
    predictor_id: str
    created_at: float
    direct_seconds: float
    fetch_seconds: float
    suffix_seconds: float
    saved_service_seconds: float
    uncertainty_seconds: float
    supported: bool
    weight: float
    balance_fetch_makespan_s: float | None = None
    balance_direct_makespan_s: float | None = None
    depletion_fetch_s: float | None = None
    depletion_direct_s: float | None = None
    social_direct_s: float | None = None


@dataclass(frozen=True)
class FixedWeightConfig:
    weight: float
    min_length: int
    max_estimate_age_seconds: float
    fallback: RoutingAction

    def __post_init__(self) -> None:
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError("weight must be finite and nonnegative")
        if type(self.min_length) is not int or self.min_length < 0:
            raise ValueError("min_length must be a nonnegative integer")
        if (
            not math.isfinite(self.max_estimate_age_seconds)
            or self.max_estimate_age_seconds <= 0
        ):
            raise ValueError("max_estimate_age_seconds must be finite and positive")
        if not isinstance(self.fallback, RoutingAction) or self.fallback not in (
            RoutingAction.DIRECT,
            RoutingAction.NATIVE,
        ):
            raise ValueError("fallback must explicitly select direct or native")


@dataclass(frozen=True)
class RoutingDecision:
    action: RoutingAction
    reason: str
    bypass_external_store: bool = False
    margin_seconds: float | None = None


def saved_service_seconds(context: RoutingContext, a: float, b: float) -> float:
    """Estimate saved fixed-worker service under the full-attention model."""
    if any(not math.isfinite(value) or value < 0 for value in (a, b)):
        raise ValueError("Service coefficients must be finite and nonnegative")
    u, k = context.local_tokens, context.candidate_tokens
    saving = a * (k - u) + b * (k * (k + 1) - u * (u + 1)) / 2
    if not math.isfinite(saving):
        raise ValueError("Service estimate overflow")
    return saving


_QUEUE_BALANCE_FLAG = None


def _queue_balance_enabled() -> bool:
    global _QUEUE_BALANCE_FLAG
    if _QUEUE_BALANCE_FLAG is None:
        import os
        _QUEUE_BALANCE_FLAG = os.environ.get("QBENCH_QUEUE_BALANCE") == "1"
    return _QUEUE_BALANCE_FLAG

_DEPLETION_FLAG = None


def _depletion_enabled() -> bool:
    global _DEPLETION_FLAG
    if _DEPLETION_FLAG is None:
        import os
        _DEPLETION_FLAG = os.environ.get("QBENCH_DEPLETION") == "1"
    return _DEPLETION_FLAG

_SOCIAL_FLAG = None


def _social_enabled() -> bool:
    # B-V1-SOCIAL: marginal social cost gate (policy2p prereg arm B)
    global _SOCIAL_FLAG
    if _SOCIAL_FLAG is None:
        import os
        _SOCIAL_FLAG = os.environ.get("QBENCH_SOCIAL_COST") == "1"
    return _SOCIAL_FLAG


def decide_route(
    context: RoutingContext,
    estimate: RoutingEstimate | None,
    config: FixedWeightConfig,
    *,
    now: float,
    supported_path: bool,
) -> RoutingDecision:
    """Decide without side effects; the caller owns readiness and commitment.

    Unknown metadata must not be represented as candidate_tokens=local_tokens.
    Call only after discovery, except for the short-prompt bypass. Unsupported
    layouts remain native, even if the configured estimate fallback is direct.
    """
    if not supported_path:
        return RoutingDecision(RoutingAction.NATIVE, "unsupported_path")
    if context.prompt_tokens < config.min_length:
        return RoutingDecision(RoutingAction.DIRECT, "short_prompt", True)
    if context.candidate_tokens == context.local_tokens:
        return RoutingDecision(RoutingAction.DIRECT, "no_additional_hit")

    def fallback(reason: str) -> RoutingDecision:
        return RoutingDecision(config.fallback, reason)

    if estimate is None:
        return fallback("missing_estimate")
    if estimate.context != context or estimate.weight != config.weight:
        return fallback("estimate_context_mismatch")
    if not estimate.supported or not estimate.predictor_id:
        return fallback("unsupported_estimate")
    values = (
        estimate.direct_seconds,
        estimate.fetch_seconds,
        estimate.suffix_seconds,
        estimate.saved_service_seconds,
        estimate.uncertainty_seconds,
    )
    if any(not math.isfinite(value) or value < 0 for value in values):
        return fallback("invalid_estimate")
    if not math.isfinite(now) or not math.isfinite(estimate.created_at):
        return fallback("invalid_timestamp")
    age = now - estimate.created_at
    if age < 0 or age > config.max_estimate_age_seconds:
        return fallback("stale_or_future_estimate")
    if config.weight > 0 and estimate.saved_service_seconds <= 0:
        return RoutingDecision(RoutingAction.DIRECT, "no_service_saving")
    if (_queue_balance_enabled()
            and estimate.balance_fetch_makespan_s is not None
            and estimate.balance_direct_makespan_s is not None):
        mf = estimate.balance_fetch_makespan_s
        md = estimate.balance_direct_makespan_s
        if not (math.isfinite(mf) and math.isfinite(md) and mf >= 0 and md >= 0):
            return fallback("invalid_estimate")
        action = RoutingAction.FETCH if mf < md else RoutingAction.DIRECT
        return RoutingDecision(action, "queue_balance", margin_seconds=md - mf)
    if (_depletion_enabled()
            and estimate.depletion_fetch_s is not None
            and estimate.depletion_direct_s is not None):
        df = estimate.depletion_fetch_s
        dd = estimate.depletion_direct_s
        if not (math.isfinite(df) and math.isfinite(dd) and df >= 0 and dd >= 0):
            return fallback("invalid_estimate")
        action = RoutingAction.FETCH if df < dd else RoutingAction.DIRECT
        return RoutingDecision(action, "depletion", margin_seconds=dd - df)
    if (_social_enabled()
            and estimate.social_direct_s is not None):
        # B-V1-SOCIAL branch: queue-priced direct vs estimator fetch
        sd = estimate.social_direct_s
        tf = estimate.fetch_seconds + estimate.suffix_seconds
        if not (math.isfinite(sd) and sd >= 0):
            return fallback("invalid_estimate")
        action = RoutingAction.FETCH if tf < sd else RoutingAction.DIRECT
        return RoutingDecision(action, "social_cost", margin_seconds=sd - tf)
    delta_t = estimate.fetch_seconds + estimate.suffix_seconds - estimate.direct_seconds
    margin = config.weight * estimate.saved_service_seconds - delta_t
    if not math.isfinite(margin):
        return fallback("invalid_estimate")
    if estimate.uncertainty_seconds > 0 and abs(margin) <= estimate.uncertainty_seconds:
        return fallback("uncertain_decision")
    action = RoutingAction.FETCH if margin > 0 else RoutingAction.DIRECT
    return RoutingDecision(action, "weighted_cost", margin_seconds=margin)


@dataclass(frozen=True)
class SimpleCostCalibration:
    """Experimental wall-time proxy, not a queue or CUDA execution model.

    c + a*(n-k) + b*[n*(n+1)-k*(k+1)]/2 estimates compute-path
    delay. f0 + f1*bytes estimates additional fetch-path delay. Coefficients
    are seconds per token/pair/byte, with explicit prompt-domain limits.
    Zero decision uncertainty disables the uncertainty filter; it does not
    assert that these approximations have zero prediction error.
    """

    calibration_id: str
    c: float
    a: float
    b: float
    f0: float
    f1: float
    bytes_per_token: int
    chunk_tokens: int
    min_prompt: int
    max_prompt: int

    @classmethod
    def parse(cls, raw: object) -> "SimpleCostCalibration":
        if not isinstance(raw, dict) or set(raw) != set(cls.__dataclass_fields__):
            raise ValueError("Exact simple cost calibration fields required")
        if not isinstance(raw["calibration_id"], str) or not raw["calibration_id"]:
            raise ValueError("Calibration identity required")
        for name in ("c", "a", "b", "f0", "f1"):
            value = raw[name]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError("Calibration coefficients must be nonnegative finite")
        for name in ("bytes_per_token", "chunk_tokens", "min_prompt", "max_prompt"):
            if type(raw[name]) is not int or raw[name] <= 0:
                raise ValueError("Calibration domain must use positive integers")
        if raw["min_prompt"] > raw["max_prompt"]:
            raise ValueError("Inverted calibration domain")
        return cls(**raw)

    def estimate(
        self, context: RoutingContext, weight: float, *, now: float
    ) -> RoutingEstimate | None:
        n, u, k = (
            context.prompt_tokens,
            context.local_tokens,
            context.candidate_tokens,
        )
        if (
            not self.min_prompt <= n <= self.max_prompt
            or k <= u
            or k % self.chunk_tokens
        ):
            return None

        def compute(prefix: int) -> float:
            return (
                self.c
                + self.a * (n - prefix)
                + self.b * (n * (n + 1) - prefix * (prefix + 1)) / 2
            )

        return RoutingEstimate(
            context=context,
            predictor_id=self.calibration_id,
            created_at=now,
            direct_seconds=compute(u),
            fetch_seconds=self.f0
            + self.f1
            * (k - (u // self.chunk_tokens) * self.chunk_tokens)
            * self.bytes_per_token,
            suffix_seconds=compute(k),
            saved_service_seconds=saved_service_seconds(context, self.a, self.b),
            uncertainty_seconds=0.0,
            supported=True,
            weight=weight,
        )


@dataclass(frozen=True)
class RoutingDeploymentConfig:
    policy: FixedWeightConfig
    model_id: str
    run_id: str
    discovery_timeout_seconds: float
    capture_path: str | None = None
    cost_model: SimpleCostCalibration | None = None

    @classmethod
    def parse(cls, raw: object) -> "RoutingDeploymentConfig | None":
        """Parse operator configuration; absent/native mode never activates routing."""
        if raw is None or raw == {"mode": "native"}:
            return None
        fields = {
            "mode",
            "weight",
            "min_length",
            "max_estimate_age_seconds",
            "fallback",
            "model_id",
            "run_id",
            "discovery_timeout_seconds",
        }
        if (
            not isinstance(raw, dict)
            or not fields <= set(raw) <= fields | {"capture_path", "cost_model"}
            or raw["mode"] != "fixed"
        ):
            raise ValueError("adaptive_routing requires an exact fixed configuration")
        for key in ("weight", "max_estimate_age_seconds", "discovery_timeout_seconds"):
            if type(raw[key]) not in (int, float) or not math.isfinite(raw[key]):
                raise ValueError(f"{key} must be a finite number")
        for key in ("model_id", "run_id"):
            if not isinstance(raw[key], str) or not raw[key].strip():
                raise ValueError(f"{key} must be a nonempty string")
        if raw["discovery_timeout_seconds"] <= 0:
            raise ValueError("Discovery timeout must be positive")
        capture_path = raw.get("capture_path")
        if capture_path is not None:
            from pathlib import Path

            if (
                not isinstance(capture_path, str)
                or not Path(capture_path).is_absolute()
            ):
                raise ValueError("capture_path must be an absolute operator path")
        policy = FixedWeightConfig(
            raw["weight"],
            raw["min_length"],
            raw["max_estimate_age_seconds"],
            RoutingAction(raw["fallback"]),
        )
        return cls(
            policy,
            raw["model_id"],
            raw["run_id"],
            raw["discovery_timeout_seconds"],
            capture_path,
            SimpleCostCalibration.parse(raw["cost_model"])
            if "cost_model" in raw
            else None,
        )


@dataclass(frozen=True)
class EffectiveRateSnapshot:
    """Predicted queue-inclusive rates for this exact decision, not capacity.

    fetch_bytes includes native block rounding and all workers. ST ends at GPU
    readiness. The producer must establish the context/domain and uncertainty;
    observing one completed request does not establish both counterfactual paths.
    """

    context: RoutingContext
    calibration_id: str
    created_at: float
    direct_tokens_per_second: float
    fetch_bytes_per_second: float
    suffix_tokens_per_second: float
    fetch_bytes: int
    uncertainty_seconds: float
    weight: float


@dataclass(frozen=True)
class ServiceCalibration:
    calibration_id: str
    model_id: str
    a: float
    b: float

    def __post_init__(self) -> None:
        if not self.calibration_id or not self.model_id:
            raise ValueError("Calibration and model identities are required")
        if any(not math.isfinite(x) or x < 0 for x in (self.a, self.b)):
            raise ValueError("Service coefficients must be finite and nonnegative")


def estimate_from_rates(
    context: RoutingContext,
    snapshot: EffectiveRateSnapshot | None,
    calibration: ServiceCalibration,
) -> RoutingEstimate | None:
    """Convert supported live estimates without adding queues a second time."""
    if (
        snapshot is None
        or snapshot.context != context
        or snapshot.calibration_id != calibration.calibration_id
        or context.model_id != calibration.model_id
    ):
        return None
    rates = (
        snapshot.direct_tokens_per_second,
        snapshot.fetch_bytes_per_second,
        snapshot.suffix_tokens_per_second,
    )
    if any(not math.isfinite(x) or x <= 0 for x in rates):
        return None
    if type(snapshot.fetch_bytes) is not int or snapshot.fetch_bytes <= 0:
        return None
    return RoutingEstimate(
        context=context,
        predictor_id=calibration.calibration_id,
        created_at=snapshot.created_at,
        direct_seconds=(context.prompt_tokens - context.local_tokens) / rates[0],
        fetch_seconds=snapshot.fetch_bytes / rates[1],
        suffix_seconds=(context.prompt_tokens - context.candidate_tokens) / rates[2],
        saved_service_seconds=saved_service_seconds(
            context, calibration.a, calibration.b
        ),
        uncertainty_seconds=snapshot.uncertainty_seconds,
        supported=True,
        weight=snapshot.weight,
    )
