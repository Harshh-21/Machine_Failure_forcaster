from dataclasses import replace

import numpy as np
import pandas as pd

from failure_forecaster.config import HoldoutRun, load_config
from failure_forecaster.evaluation import (
    evaluate_probabilities,
    evaluate_split,
    split_machine_held_out,
    split_time_ordered,
    split_time_ordered_for_calibration,
)
from failure_forecaster.models import MODEL_NAMES
from failure_forecaster.simulator import simulate_sensor_data


def _evaluation_data() -> tuple[pd.Series, np.ndarray, pd.DataFrame]:
    start = pd.Timestamp("2025-01-01T00:00:00Z")
    metadata = pd.DataFrame(
        {
            "machine_id": ["M0001", "M0002", "M0002"],
            "timestamp": [
                start,
                start,
                start + pd.Timedelta(days=1),
            ],
            "fault_date": [
                start + pd.Timedelta(days=1),
                pd.NaT,
                pd.NaT,
            ],
        }
    )
    return pd.Series([1, 0, 0]), np.array([0.9, 0.8, 0.1]), metadata


def _simulated_data() -> tuple[pd.DataFrame, int]:
    config = replace(
        load_config(),
        seed=98127,
        machine_count=20,
        simulation_days=45,
        fault_horizon_hours=24,
        fault_probability=0.45,
        sensor_gap_probability=0.01,
        maintenance_interval_days=0,
    )
    return simulate_sensor_data(config), config.fault_horizon_hours


def test_time_ordered_split_purges_outcomes_crossing_cutoff() -> None:
    observations, horizon = _simulated_data()

    split = split_time_ordered(observations, horizon, train_fraction=0.75)

    train_times = pd.to_datetime(split.train.metadata["timestamp"], utc=True)
    test_times = pd.to_datetime(split.test.metadata["timestamp"], utc=True)
    assert train_times.max() + pd.Timedelta(hours=horizon) <= split.cutoff
    assert test_times.min() >= split.cutoff
    assert split.train.targets.nunique() == 2


def test_machine_holdout_has_no_machine_overlap_and_is_reproducible() -> None:
    observations, horizon = _simulated_data()
    holdout = HoldoutRun(
        name="test",
        machine_fraction=0.25,
        seed=31,
        time_train_fraction=0.75,
    )

    first = split_machine_held_out(observations, horizon, holdout)
    second = split_machine_held_out(observations, horizon, holdout)

    assert first.held_out_machines == second.held_out_machines
    assert set(first.train.metadata["machine_id"]).isdisjoint(
        first.test.metadata["machine_id"]
    )
    assert set(first.test.metadata["machine_id"]) == set(first.held_out_machines)


def test_calibration_split_is_disjoint_and_purges_both_boundaries() -> None:
    observations, horizon = _simulated_data()

    split = split_time_ordered_for_calibration(
        observations,
        horizon,
        train_fraction=0.75,
        calibration_fraction=0.2,
    )

    train_times = pd.to_datetime(split.train.metadata["timestamp"], utc=True)
    calibration_times = pd.to_datetime(split.calibration.metadata["timestamp"], utc=True)
    test_times = pd.to_datetime(split.test.metadata["timestamp"], utc=True)
    assert train_times.max() + pd.Timedelta(hours=horizon) <= split.calibration_cutoff
    assert calibration_times.min() >= split.calibration_cutoff
    assert calibration_times.max() + pd.Timedelta(hours=horizon) <= split.test_cutoff
    assert test_times.min() >= split.test_cutoff
    assert split.train.targets.nunique() == 2


def test_metrics_count_fault_events_lead_time_and_alarm_episodes() -> None:
    targets, probabilities, metadata = _evaluation_data()

    metrics = evaluate_probabilities(
        targets,
        probabilities,
        metadata,
        horizon_hours=24,
        threshold=0.5,
    )

    assert metrics["pr_auc"] == 1.0
    assert metrics["event_recall"] == 1.0
    assert metrics["fault_events"] == 1
    assert metrics["detected_fault_events"] == 1
    assert metrics["mean_lead_time_hours"] == 24.0
    assert metrics["false_alarm_episodes"] == 1
    assert metrics["false_alarms_per_machine_day"] == 1.0


def test_all_three_models_fit_and_evaluate_on_time_ordered_split() -> None:
    observations, horizon = _simulated_data()
    split = split_time_ordered(observations, horizon, train_fraction=0.75)
    holdout = HoldoutRun(
        name="test",
        machine_fraction=0.25,
        seed=31,
        time_train_fraction=0.75,
    )
    machine_split = split_machine_held_out(observations, horizon, holdout)

    results = evaluate_split(split, horizon_hours=horizon, seed=16)
    machine_results = evaluate_split(machine_split, horizon_hours=horizon, seed=16)

    for split_results in (results, machine_results):
        assert set(split_results) == set(MODEL_NAMES)
        for metrics in split_results.values():
            assert metrics["pr_auc"] is None or 0 <= metrics["pr_auc"] <= 1
            assert metrics["false_alarm_episodes"] >= 0
