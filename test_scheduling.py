from dataclasses import replace

import pandas as pd
import pytest

from failure_forecaster.config import load_config
from failure_forecaster.scheduling import analyze_capacity, schedule_inspections


def _predictions() -> pd.DataFrame:
    start = pd.Timestamp("2025-01-01T00:00:00Z")
    return pd.DataFrame(
        {
            "machine_id": ["M0001", "M0002", "M0003"],
            "timestamp": [start, start, start],
            "probability": [0.9, 0.8, 0.1],
            "fault_date": [
                start + pd.Timedelta(hours=12),
                start + pd.Timedelta(hours=12),
                pd.NaT,
            ],
        }
    )


def test_scheduler_respects_daily_hours_and_ignores_outcome_metadata() -> None:
    predictions = _predictions()

    one_inspection = schedule_inspections(
        predictions,
        technician_hours_per_day=1,
        horizon_hours=24,
        score_threshold=0.5,
    )
    no_inspections = schedule_inspections(
        predictions,
        technician_hours_per_day=0,
        horizon_hours=24,
        score_threshold=0.5,
    )

    assert one_inspection["machine_id"].tolist() == ["M0001"]
    assert no_inspections.empty


def test_scheduler_uses_highest_daily_machine_score_not_fault_metadata() -> None:
    start = pd.Timestamp("2025-01-01T00:00:00Z")
    predictions = pd.DataFrame(
        {
            "machine_id": ["M0001", "M0001"],
            "timestamp": [start, start + pd.Timedelta(hours=6)],
            "probability": [0.6, 0.9],
            "fault_date": [pd.NaT, start + pd.Timedelta(hours=12)],
        },
        index=[10, 20],
    )

    scheduled = schedule_inspections(
        predictions,
        technician_hours_per_day=1,
        horizon_hours=24,
        score_threshold=0.5,
    )

    assert scheduled["probability"].tolist() == [0.9]
    assert scheduled["timestamp"].tolist() == [start + pd.Timedelta(hours=6)]


def test_capacity_sweep_shows_faults_missed_and_costs_as_hours_drop() -> None:
    config = replace(
        load_config(),
        fault_horizon_hours=24,
        technician_hours_per_day=2,
        inspection_cost=10,
        missed_failure_cost=100,
    )

    results = analyze_capacity(
        _predictions(),
        config,
        inspection_duration_hours=1,
        score_threshold=0.5,
        step_hours=1,
    ).set_index("technician_hours_per_day")

    assert results.loc[2, "detected_fault_events"] == 2
    assert results.loc[2, "missed_fault_events"] == 0
    assert results.loc[2, "estimated_total_cost"] == 20
    assert results.loc[1, "detected_fault_events"] == 1
    assert results.loc[1, "missed_fault_events"] == 1
    assert len(results.loc[1, "missed_event_ids"]) == 1
    assert results.loc[1, "estimated_total_cost"] == 110
    assert results.loc[0, "missed_fault_events"] == 2
    assert results.loc[0, "estimated_total_cost"] == 200


def test_capacity_analysis_rejects_post_fault_predictions() -> None:
    config = replace(load_config(), fault_horizon_hours=24)
    predictions = _predictions()
    predictions.loc[0, "timestamp"] = predictions.loc[0, "fault_date"]

    with pytest.raises(ValueError, match="exclude observations at or after fault time"):
        analyze_capacity(predictions, config)
