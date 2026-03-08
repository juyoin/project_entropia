"""
Streamlit dashboard for Project Entropia forecast monitoring.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

LOG_PATH = Path("data") / "forecast_log.json"
AXIOMS = ("energetics", "topology", "cognition", "technics", "demographics")


def _normalize_key(key: str) -> str:
    return key.strip().lower().replace(" ", "").replace("_", "")


def _read_metric(values: Mapping[str, Any], aliases: Iterable[str], default: float) -> float:
    normalized = {_normalize_key(k): v for k, v in values.items()}
    for alias in aliases:
        alias_key = _normalize_key(alias)
        if alias_key in normalized:
            try:
                return float(normalized[alias_key])
            except (TypeError, ValueError):
                return default
    return default


def _load_log(path: Path) -> Dict[str, list[Dict[str, Any]]]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}

    if isinstance(payload, dict):
        result: Dict[str, list[Dict[str, Any]]] = {}
        for scenario, entries in payload.items():
            if isinstance(entries, list):
                result[str(scenario)] = [e for e in entries if isinstance(e, dict)]
            elif isinstance(entries, dict):
                result[str(scenario)] = [entries]
        return result

    if isinstance(payload, list):
        grouped: Dict[str, list[Dict[str, Any]]] = {}
        for entry in payload:
            if not isinstance(entry, dict):
                continue
            scenario = str(entry.get("scenario", "unlabeled"))
            grouped.setdefault(scenario, []).append(entry)
        return grouped

    return {}


def _entry_to_row(entry: Mapping[str, Any]) -> Dict[str, Any]:
    axioms = entry.get("axioms", {})
    axioms = axioms if isinstance(axioms, Mapping) else {}

    row: Dict[str, Any] = {
        "timestamp": entry.get("timestamp"),
        "systemic_fragility": entry.get("fragility", entry.get("systemic_fragility")),
        "phase_shift_probability": entry.get(
            "phase_shift_probability",
            entry.get("probability_of_phase_shift"),
        ),
    }

    justifications = []
    for axiom in AXIOMS:
        node = axioms.get(axiom, {})
        node = node if isinstance(node, Mapping) else {}

        row[f"{axiom}_resilience"] = _read_metric(
            node,
            ("resilience_score", "resilience stock", "resilience"),
            default=0.0,
        )
        row[f"{axiom}_stress"] = _read_metric(node, ("stress_flow", "stress flow", "stress"), default=0.0)
        row[f"{axiom}_confidence"] = _read_metric(
            node,
            ("confidence_rating", "confidence rating", "confidence"),
            default=0.0,
        )

        justification = str(node.get("delta_justification", "")).strip()
        row[f"{axiom}_justification"] = justification
        if justification:
            justifications.append(f"{axiom}: {justification}")

    row["justification_notes"] = " | ".join(justifications)
    return row


def _build_dataframe(entries: list[Dict[str, Any]]) -> pd.DataFrame:
    rows = [_entry_to_row(entry) for entry in entries]
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    numeric_cols = [col for col in df.columns if col != "timestamp" and col != "justification_notes" and not col.endswith("_justification")]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.sort_values("timestamp", na_position="last").reset_index(drop=True)
    return df


def _radar_chart(latest_row: pd.Series) -> go.Figure:
    categories = [label.title() for label in AXIOMS]
    values = [float(latest_row.get(f"{axiom}_resilience", 0.0)) for axiom in AXIOMS]

    # Close the loop for radar rendering.
    categories += [categories[0]]
    values += [values[0]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=values,
            theta=categories,
            fill="toself",
            name="Current Axiom Levels",
            line={"color": "#00D4FF"},
            fillcolor="rgba(0, 212, 255, 0.35)",
        )
    )
    fig.update_layout(
        template="plotly_dark",
        margin={"l": 20, "r": 20, "t": 30, "b": 20},
        polar={"radialaxis": {"range": [0, 10], "tickfont": {"size": 10}}},
        showlegend=False,
    )
    return fig


def _trend_chart(df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df["systemic_fragility"],
            mode="lines+markers",
            name="Systemic Fragility",
            line={"color": "#FF6B6B", "width": 2},
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df["phase_shift_probability"],
            mode="lines+markers",
            name="Probability of Phase Shift",
            line={"color": "#4DFFB8", "width": 2},
        ),
        secondary_y=True,
    )

    fig.update_xaxes(title_text="Time")
    fig.update_yaxes(title_text="Fragility", secondary_y=False)
    fig.update_yaxes(title_text="Phase Shift Probability", range=[0, 1], secondary_y=True)
    fig.update_layout(
        template="plotly_dark",
        margin={"l": 20, "r": 20, "t": 30, "b": 20},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
    )
    return fig


def _render_metric_cards(df: pd.DataFrame) -> None:
    if df.empty:
        st.info("No entries available for metric cards.")
        return

    latest = df.iloc[-1]
    previous = df.iloc[-2] if len(df) > 1 else None

    columns = st.columns(len(AXIOMS))
    for idx, axiom in enumerate(AXIOMS):
        current = float(latest.get(f"{axiom}_resilience", 0.0))
        delta = None
        if previous is not None:
            delta = current - float(previous.get(f"{axiom}_resilience", 0.0))
        columns[idx].metric(
            label=f"{axiom.title()}",
            value=f"{current:.2f}",
            delta=f"{delta:+.2f}" if delta is not None else None,
            help="Current resilience score and change vs previous logged entry.",
        )


def main() -> None:
    st.set_page_config(page_title="Project Entropia Dashboard", layout="wide")
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(180deg, #0b1020 0%, #06090f 100%);
            color: #e8edf7;
        }
        div[data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 12px;
            padding: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Project Entropia")
    st.caption("ENTROPIC-5 monitoring dashboard")

    data = _load_log(LOG_PATH)
    if not data:
        st.warning(f"No forecast data found at: {LOG_PATH}")
        return

    scenarios = sorted(data.keys())
    selected_scenario = st.sidebar.selectbox("Active Scenario", scenarios)
    scenario_entries = data.get(selected_scenario, [])
    df = _build_dataframe(scenario_entries)

    st.subheader(f"Scenario: {selected_scenario}")
    _render_metric_cards(df)

    if df.empty:
        st.info("No usable records found for this scenario.")
        return

    chart_col_1, chart_col_2 = st.columns([1, 2])
    with chart_col_1:
        st.markdown("### Vital Signs")
        st.plotly_chart(_radar_chart(df.iloc[-1]), use_container_width=True)
    with chart_col_2:
        st.markdown("### Fragility Trend")
        st.plotly_chart(_trend_chart(df), use_container_width=True)

    st.markdown("### Log")
    display_df = df.copy()
    display_df["timestamp"] = display_df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S UTC")
    st.dataframe(display_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
