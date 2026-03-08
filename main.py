"""
Project Entropia entrypoint.

This project scaffold follows the ENTROPIC-5 Axiomatic Model:
- Data ingestion is isolated from inference logic.
- Bayesian computation is encapsulated in a dedicated engine.
- Reusable helpers are centralized in a utility module.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from bayesian_engine import BayesianEngine
from grok_client import GrokForecaster
from utils import load_env

ACTIVE_SCENARIOS_PATH = Path("data") / "active_scenarios.json"


def ensure_persistence_infrastructure() -> None:
    """Ensure data directory and scenario store exist before any processing."""
    os.makedirs("data", exist_ok=True)
    if not ACTIVE_SCENARIOS_PATH.exists():
        ACTIVE_SCENARIOS_PATH.write_text("[]", encoding="utf-8")


def _timestamp_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_active_scenarios() -> List[Dict[str, Any]]:
    ensure_persistence_infrastructure()
    if not ACTIVE_SCENARIOS_PATH.exists():
        return []

    try:
        raw = json.loads(ACTIVE_SCENARIOS_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []

    if not isinstance(raw, list):
        return []

    scenarios: List[Dict[str, Any]] = []
    for item in raw:
        if isinstance(item, dict) and isinstance(item.get("query"), str):
            scenarios.append(item)
    return scenarios


def _save_active_scenarios(scenarios: List[Dict[str, Any]]) -> None:
    ensure_persistence_infrastructure()
    ACTIVE_SCENARIOS_PATH.write_text(json.dumps(scenarios, indent=2), encoding="utf-8")


def register_scenario(query: str) -> List[Dict[str, Any]]:
    """Register a scenario query in data/active_scenarios.json if it is not present."""
    normalized_query = query.strip()
    if not normalized_query:
        return _load_active_scenarios()

    scenarios = _load_active_scenarios()
    exists = any(item.get("query", "").strip() == normalized_query for item in scenarios)

    if not exists:
        now = _timestamp_utc()
        scenarios.append(
            {
                "query": normalized_query,
                "start_date": now,
                "last_updated": now,
            }
        )
        _save_active_scenarios(scenarios)

    return scenarios


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Project Entropia forecasting updates.")
    parser.add_argument("--query", type=str, default="", help="Register a scenario query and run updates.")
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="Run updates for all registered scenarios.",
    )
    return parser.parse_args()


def main() -> None:
    # ENTROPIC-5: initialize external context before computation.
    load_env()
    ensure_persistence_infrastructure()

    args = _parse_args()

    if args.query:
        register_scenario(args.query)

    scenarios = _load_active_scenarios()
    if not scenarios:
        print("No active scenarios registered. Use --query to register one.")
        return

    if not args.run_all and not args.query:
        print("No run mode selected. Use --run-all or provide --query.")
        return

    forecaster = GrokForecaster()
    engine = BayesianEngine()

    # Daily update flow: iterate over all registered scenarios.
    for scenario in scenarios:
        query = str(scenario.get("query", "")).strip()
        if not query:
            continue

        data = forecaster.analyze_scenario(query)
        forecast = engine.run_inference(data)

        scenario["last_updated"] = _timestamp_utc()

        print(f"Project Entropia forecast output for: {query}")
        print(forecast)

    _save_active_scenarios(scenarios)


if __name__ == "__main__":
    main()
