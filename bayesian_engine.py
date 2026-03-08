"""
Bayesian computation core for Project Entropia.

This module implements the mathematical layer described by the
ENTROPIC-5 Axiomatic Model.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Mapping

import numpy as np

AXIOM_ORDER = ("energetics", "topology", "cognition", "technics", "demographics")


def _normalize_key(key: str) -> str:
    return key.strip().lower().replace(" ", "").replace("_", "")


def _coerce_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _read_metric(axiom_payload: Mapping[str, Any], aliases: Iterable[str], default: float) -> float:
    normalized = {_normalize_key(k): v for k, v in axiom_payload.items()}
    for alias in aliases:
        alias_key = _normalize_key(alias)
        if alias_key in normalized:
            return _coerce_float(normalized[alias_key], default)
    return default


def _extract_axiom_vectors(payload: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    axiom_block: Mapping[str, Any]
    if "axioms" in payload and isinstance(payload["axioms"], Mapping):
        axiom_block = payload["axioms"]
    else:
        axiom_block = payload

    resilience_scores = []
    stress_flows = []
    confidences = []

    for axiom in AXIOM_ORDER:
        raw_axiom = axiom_block.get(axiom, {})
        axiom_payload = raw_axiom if isinstance(raw_axiom, Mapping) else {}

        resilience = _read_metric(
            axiom_payload,
            aliases=("resilience_score", "resilience stock", "resilience", "resilience"),
            default=5.0,
        )
        stress = _read_metric(
            axiom_payload,
            aliases=("stress_flow", "stress flow", "stress"),
            default=5.0,
        )
        confidence = _read_metric(
            axiom_payload,
            aliases=("confidence_rating", "confidence rating", "confidence"),
            default=0.5,
        )

        resilience_scores.append(np.clip(resilience, 1.0, 10.0))
        stress_flows.append(np.clip(stress, 1.0, 10.0))
        confidences.append(np.clip(confidence, 0.0, 1.0))

    return (
        np.array(resilience_scores, dtype=float),
        np.array(stress_flows, dtype=float),
        np.array(confidences, dtype=float),
    )


def calculate_fragility(axiom_scores: Mapping[str, Any]) -> float:
    """ENTROPIC-5 fragility formula: F = Sum(Stress Flows) / Product(Resilience Stocks)."""
    resilience_scores, stress_flows, _ = _extract_axiom_vectors(axiom_scores)

    stress_sum = float(np.sum(stress_flows))
    resilience_product = float(np.prod(np.clip(resilience_scores, 1e-6, None)))

    return stress_sum / resilience_product


def bayesian_update(prior_probability: float, axiom_scores: Mapping[str, Any]) -> float:
    """Update prior probability with current ENTROPIC-5 axiom evidence."""
    prior = float(np.clip(prior_probability, 1e-6, 1.0 - 1e-6))
    fragility = calculate_fragility(axiom_scores)
    _, _, confidences = _extract_axiom_vectors(axiom_scores)

    confidence_weight = float(np.mean(confidences))

    # Map fragility into a Bayesian likelihood in [0.01, 0.99].
    fragility_signal = 1.0 - float(np.exp(-fragility * 5000.0))
    likelihood_phase_shift = float(
        np.clip((fragility_signal * confidence_weight) + ((1.0 - confidence_weight) * 0.5), 0.01, 0.99)
    )
    likelihood_stable = 1.0 - likelihood_phase_shift

    numerator = prior * likelihood_phase_shift
    denominator = numerator + ((1.0 - prior) * likelihood_stable)
    return float(numerator / denominator)


def monte_carlo_phase_shift_probability(
    axiom_scores: Mapping[str, Any],
    prior_probability: float,
    iterations: int = 1000,
    phase_shift_threshold: float = 0.6,
    random_seed: int | None = None,
) -> float:
    """Estimate phase-shift probability from score variance using Monte Carlo sampling."""
    iterations = max(1, int(iterations))
    threshold = float(np.clip(phase_shift_threshold, 0.0, 1.0))

    resilience_scores, stress_flows, confidences = _extract_axiom_vectors(axiom_scores)

    stress_std = max(float(np.std(stress_flows)), 0.25)
    resilience_std = max(float(np.std(resilience_scores)), 0.25)

    rng = np.random.default_rng(random_seed)
    phase_shift_hits = 0

    for _ in range(iterations):
        simulated_axioms: Dict[str, Dict[str, float]] = {}

        for idx, axiom in enumerate(AXIOM_ORDER):
            confidence = float(confidences[idx])
            uncertainty = max(0.05, 1.0 - confidence)

            sampled_stress = float(np.clip(rng.normal(stress_flows[idx], stress_std * uncertainty), 1.0, 10.0))
            sampled_resilience = float(
                np.clip(rng.normal(resilience_scores[idx], resilience_std * uncertainty), 1.0, 10.0)
            )

            simulated_axioms[axiom] = {
                "resilience_score": sampled_resilience,
                "stress_flow": sampled_stress,
                "confidence_rating": confidence,
            }

        posterior = bayesian_update(prior_probability, simulated_axioms)
        if posterior >= threshold:
            phase_shift_hits += 1

    return float(phase_shift_hits / iterations)


class BayesianEngine:
    """Runs ENTROPIC-5 Bayesian inference and phase-shift estimation."""

    def run_inference(self, data: Dict[str, Any]) -> Dict[str, Any]:
        axiom_scores = data.get("axioms", {})
        prior_probability = _coerce_float(data.get("prior_probability", 0.5), 0.5)

        fragility = calculate_fragility(axiom_scores)
        posterior_probability = bayesian_update(prior_probability, axiom_scores)
        phase_shift_probability = monte_carlo_phase_shift_probability(
            axiom_scores=axiom_scores,
            prior_probability=posterior_probability,
            iterations=1000,
        )

        return {
            "scenario": data.get("scenario", "unknown"),
            "timestamp": data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            "fragility": fragility,
            "posterior_probability": posterior_probability,
            "phase_shift_probability": phase_shift_probability,
        }
