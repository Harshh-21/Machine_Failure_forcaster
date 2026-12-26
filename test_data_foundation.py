from dataclasses import replace

import pandas as pd
import pytest

from failure_forecaster.config import load_config
from failure_forecaster.features import FEATURE_COLUMNS, build_features
from failure_forecaster.labels import label_faults
from failure_forecaster.simulator import RAW_COLUMNS, simulate_sensor_data


def _observations(
    sample_hours: list[int],
    fault_hour: int | None,
    maintenance_hours: set[int] | None = None,
) -> pd.DataFrame:
    start = pd.Timestamp("2025-01-01T00:00:00Z")
    return pd.DataFrame(
        {
            "machine_id": ["M0001"] * len(sample_hours),
            "timestamp": [start + pd.Timedelta(hours=hour) for hour in sample_hours],
            "maintenance_event": [
                hour in (maintenance_hours or set()) for hour in sample_hours
            ],
            "fault_date": [
                start + pd.Timedelta(hours=fault_hour) if fault_hour is not None else pd.NaT
            ]
            * len(sample_hours),
        }
    )


def test_fault_inside_horizon_before_maintenance_is_positive() -> None:
    observations = _observations([0, 4, 8, 12, 16], fault_hour=12, maintenance_hours={16})

    labels = label_faults(observations, horizon_hours=12)

    assert labels.loc[0:2, "target"].tolist() == [1, 1, 1]
    assert labels.loc[3, "prediction_eligible"] == False
    assert pd.isna(labels.loc[3, "target"])


def test_maintenance_before_fault_censors_outcome() -> None:
    observations = _observations([0, 4, 8, 12], fault_hour=8, maintenance_hours={4})

    labels = label_faults(observations, horizon_hours=12)

    assert pd.isna(labels.loc[0, "target"])
    assert labels.loc[0, "censoring_flag"]
    assert labels.loc[1, "target"] == 1


def test_incomplete_followup_is_censored_but_complete_window_is_negative() -> None:
    observations = _observations([0, 4, 8], fault_hour=None)

    labels = label_faults(observations, horizon_hours=8)

    assert labels.loc[0, "target"] == 0
    assert pd.isna(labels.loc[1, "target"])
    assert labels.loc[1, "censoring_flag"]


def test_fault_maintenance_tie_is_censored_but_known_fault_survives_short_followup() -> None:
    tied_fault = _observations([0, 4], fault_hour=4, maintenance_hours={4})
    tied_fault["machine_id"] = "M0001"
    known_fault = _observations([0, 4], fault_hour=4)
    known_fault["machine_id"] = "M0002"
    observations = pd.concat([tied_fault, known_fault], ignore_index=True)

    labels = label_faults(observations, horizon_hours=8)

    assert pd.isna(labels.loc[0, "target"])
    assert labels.loc[0, "censoring_flag"]
    assert labels.loc[2, "target"] == 1
    assert not labels.loc[2, "censoring_flag"]


def test_features_are_as_of_and_do_not_mutate_raw_observations() -> None:
    observations = _observations([0, 4, 8], fault_hour=8)
    observations["operating_hours"] = [0, 4, 8]
    observations["temperature"] = [60.0, 61.0, 999.0]
    observations["vibration"] = [0.2, 0.21, 9.0]
    observations["load"] = [0.5, 0.55, 1.2]
    observations["censoring_flag"] = [False, False, False]
    original = observations.copy(deep=True)

    features = build_features(observations)

    assert features.index.tolist() == [0, 1]
    assert tuple(features.columns) == FEATURE_COLUMNS
    assert 999.0 not in features["temperature"].values
    pd.testing.assert_frame_equal(observations, original)


def test_simulator_is_seeded_and_includes_gaps_resets_and_rare_faults() -> None:
    config = replace(
        load_config(),
        seed=1407,
        machine_count=30,
        simulation_days=35,
        maintenance_interval_days=7,
        fault_probability=0.15,
    )

    first = simulate_sensor_data(config)
    second = simulate_sensor_data(config)

    pd.testing.assert_frame_equal(first, second)
    assert tuple(first.columns) == RAW_COLUMNS
    assert first[["temperature", "vibration", "load"]].isna().any().any()
    assert first["maintenance_event"].any()
    fault_count = first.loc[first["fault_date"].notna(), "machine_id"].nunique()
    assert 0 < fault_count < config.machine_count

    reset_rows = first.loc[first["maintenance_event"]]
    assert (reset_rows["operating_hours"] == 0).all()
    labels = label_faults(first, config.fault_horizon_hours)
    pd.testing.assert_series_equal(
        first["censoring_flag"],
        labels["censoring_flag"],
        check_names=False,
    )


def test_labeler_rejects_invalid_horizon_and_inconsistent_machine_fault_dates() -> None:
    observations = _observations([0, 4], fault_hour=8)

    with pytest.raises(ValueError, match="positive integer"):
        label_faults(observations, horizon_hours=0)

    observations.loc[1, "fault_date"] += pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="consistent within each machine"):
        label_faults(observations, horizon_hours=8)
