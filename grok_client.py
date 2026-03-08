"""
Grok/xAI clients for Project Entropia.

This module follows the ENTROPIC-5 Axiomatic Model by separating
external data retrieval from Bayesian inference internals.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict

import requests

SYSTEM_PROMPT = """You are a Lead Systems Analyst. First, search for the most recent and relevant data regarding the user's specific scenario. Second, evaluate this data through the ENTROPIC-5 Axiomatic Model (Energetics, Topology, Cognition, Technics, Demographics).

For each axiom, provide:

A Resilience Score (1-10, where 10 is absolute stability).

A Stress Flow (1-10, where 10 is maximum disruption).

A Confidence Rating (0.0-1.0).

Return ONLY a raw JSON object with these keys: "scenario", "timestamp", "axioms": {"energetics": {...}, "topology": {...}, etc.}. Do not include prose or conversational filler."""

UPDATE_SYSTEM_PROMPT = """You are a Lead Systems Analyst. You will receive a scenario and prior ENTROPIC-5 axiom scores. Use the last 24 hours of relevant developments to update the metrics.

Return ONLY a raw JSON object with these keys: "scenario", "timestamp", "axioms".

Each axiom must include:
- "resilience_score" (1-10)
- "stress_flow" (1-10)
- "confidence_rating" (0.0-1.0)
- "delta_justification" (brief text on why values changed in the last 24 hours)

Do not include prose outside the JSON object."""


class GrokForecaster:
    """Forecasting client that requests ENTROPIC-5 evaluations from xAI."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str = "https://api.x.ai/v1",
        timeout_seconds: int = 60,
    ) -> None:
        self.api_key = api_key or os.getenv("XAI_API_KEY", "")
        self.model = model or os.getenv("XAI_MODEL", "grok-3-latest")
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def _require_api_key(self) -> None:
        if not self.api_key:
            raise RuntimeError("Missing xAI API key. Set XAI_API_KEY in your environment.")

    def _chat_completion_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        self._require_api_key()

        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()

        payload = response.json()
        content = payload["choices"][0]["message"]["content"]

        try:
            result = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError(f"xAI returned non-JSON content: {content}") from exc

        result.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
        return result

    def analyze_scenario(self, user_query: str) -> Dict[str, Any]:
        """Call xAI and return the forecast JSON for a scenario query."""
        if not user_query or not user_query.strip():
            raise ValueError("user_query must be a non-empty string.")
        return self._chat_completion_json(SYSTEM_PROMPT, user_query.strip())

    def update_analysis(self, scenario: str, previous_scores: Dict[str, Any]) -> Dict[str, Any]:
        """Update prior ENTROPIC-5 metrics using the last 24 hours of news."""
        normalized_scenario = scenario.strip()
        if not normalized_scenario:
            raise ValueError("scenario must be a non-empty string.")
        if not isinstance(previous_scores, dict):
            raise ValueError("previous_scores must be a dictionary.")

        user_prompt = (
            f"Scenario: {normalized_scenario}\n"
            f"Previous ENTROPIC-5 scores: {json.dumps(previous_scores, ensure_ascii=True)}\n\n"
            "Based on the last 24 hours of news, how have these specific metrics shifted? "
            "Return the new values and a brief justification for the delta."
        )
        return self._chat_completion_json(UPDATE_SYSTEM_PROMPT, user_prompt)


class GrokClient:
    """Legacy data client kept for simple scaffold compatibility."""

    def __init__(self, base_url: str | None = None) -> None:
        self.base_url = base_url or "https://api.example.com"

    def fetch_geopolitical_data(self) -> Dict[str, Any]:
        """Return placeholder data until a real upstream endpoint is configured."""
        # ENTROPIC-5: keep network retrieval independent from model math.
        _ = requests  # Keeps dependency explicit for early scaffold stage.
        return {
            "region": "global",
            "signal": "neutral",
            "confidence": 0.5,
        }
