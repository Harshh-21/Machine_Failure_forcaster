import sqlite3

import numpy as np
import pandas as pd
import pytest

from failure_forecaster.audit import AuditLog
from failure_forecaster.config import load_config
from failure_forecaster.replay import OfflineReplay
from failure_forecaster.simulator import RAW_COLUMNS, simulate_sensor_data


def test_audit_log_persists_alert_feedback_and_human_override(tmp_path) -> None:
    log = AuditLog(tmp_path / "audit.sqlite3")
    issued_at = pd.Timestamp("2025-02-01T00:00:00Z").to_pydatetime()
    alert_id = log.log_alert(
        "M0001",
        {"machine_id": "M0001", "decision": "alert", "calibrated_confidence": 0.81},
        issued_at=issued_at,
    )
    log.record_feedback(
        alert_id,
        "tech-7",
        "confirm",
        note="confirmed on inspection",
        created_at=issued_at + pd.Timedelta(minutes=1),
    )
    log.record_override(
        alert_id,
        "tech-7",
        "dismiss",
        "sensor was under repair",
        created_at=issued_at + pd.Timedelta(minutes=2),
    )

    history = log.read_history(alert_id)

    assert history["receipt"]["calibrated_confidence"] == 0.81
    assert [item["interaction_type"] for item in history["interactions"]] == [
        "feedback",
        "override",
    ]
    assert history["interactions"][0]["outcome"] == "confirm"
    assert history["interactions"][1]["outcome"] == "dismiss"


def test_audit_log_rejects_unknown_alerts_and_updates(tmp_path) -> None:
    database = tmp_path / "audit.sqlite3"
    log = AuditLog(database)
    with pytest.raises(ValueError, match="unknown alert_id"):
        log.record_feedback("missing", "tech-1", "reject")

    alert_id = log.log_alert("M0001", {"machine_id": "M0001"})
    with sqlite3.connect(database) as connection:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute(
                "UPDATE alerts SET machine_id = 'M0002' WHERE alert_id = ?",
                (alert_id,),
            )


def test_replay_hides_actual_outcome_until_explicit_reveal() -> None:
    start = pd.Timestamp("2025-01-01T00:00:00Z")
    fault_date = start + pd.Timedelta(hours=12)
    observations = pd.DataFrame(
        {
            "machine_id": ["M0001"] * 4,
            "timestamp": [start + pd.Timedelta(hours=4 * index) for index in range(4)],
            "operating_hours": [0, 4, 8, 12],
            "temperature": [60.0, 61.0, 62.0, 100.0],
            "vibration": [0.2, 0.21, 0.22, 1.0],
            "load": [0.5, 0.6, 0.55, 0.8],
            "maintenance_event": [False] * 4,
            "fault_date": [fault_date] * 4,
            "censoring_flag": [False] * 4,
        },
        columns=RAW_COLUMNS,
    )
    replay = OfflineReplay(observations, np.full(4, 0.2), horizon_hours=12)
    frame = replay.step()

    assert frame.timestamp == start
    assert not hasattr(frame, "fault_date")
    assert set(frame.features) == {
        "operating_hours",
        "temperature",
        "vibration",
        "load",
    }
    outcome = replay.reveal_actual()
    assert outcome.target == 1
    assert outcome.fault_date == fault_date
    assert outcome.lead_time_hours == 12


def test_replay_requires_step_before_reveal_and_resets() -> None:
    config = load_config()
    observations = simulate_sensor_data(config).iloc[:20].reset_index(drop=True)
    replay = OfflineReplay(
        observations.loc[:, list(RAW_COLUMNS)],
        np.zeros(len(observations)),
        horizon_hours=config.fault_horizon_hours,
    )

    with pytest.raises(RuntimeError, match="step to a prediction"):
        replay.reveal_actual()
    first_frame = replay.step()
    replay.reset()
    assert replay.step() == first_frame


def test_replay_steps_globally_in_timestamp_order() -> None:
    start = pd.Timestamp("2025-01-01T00:00:00Z")
    observations = pd.DataFrame(
        {
            "machine_id": ["M0001", "M0001", "M0002", "M0002"],
            "timestamp": [
                start,
                start + pd.Timedelta(hours=6),
                start,
                start + pd.Timedelta(hours=6),
            ],
            "operating_hours": [0, 6, 0, 6],
            "temperature": [60.0, 61.0, 62.0, 63.0],
            "vibration": [0.2, 0.21, 0.22, 0.23],
            "load": [0.5, 0.6, 0.7, 0.8],
            "maintenance_event": [False] * 4,
            "fault_date": [pd.NaT] * 4,
            "censoring_flag": [False] * 4,
        },
        columns=RAW_COLUMNS,
    )
    replay = OfflineReplay(observations, np.array([0.1, 0.2, 0.3, 0.4]), 6)

    frames = [replay.step() for _ in range(4)]

    assert [(frame.timestamp, frame.machine_id) for frame in frames] == [
        (start, "M0001"),
        (start, "M0002"),
        (start + pd.Timedelta(hours=6), "M0001"),
        (start + pd.Timedelta(hours=6), "M0002"),
    ]
    assert [frame.risk_score for frame in frames] == [0.1, 0.3, 0.2, 0.4]
