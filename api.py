"""HTTP backend for the offline machine failure forecaster."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
import pandas as pd
from pydantic import BaseModel, Field

from failure_forecaster.alerts import build_alert_receipt
from failure_forecaster.audit import AuditLog
from failure_forecaster.config import DEFAULT_CONFIG_PATH, load_config
from failure_forecaster.demo import build_demo_run
from failure_forecaster.features import FEATURE_COLUMNS
from failure_forecaster.scheduling import analyze_capacity, schedule_inspections

ROOT = Path(__file__).resolve().parents[2]
AUDIT_DATABASE = ROOT / "data" / "audit.sqlite3"

config = load_config(DEFAULT_CONFIG_PATH)
demo = build_demo_run(config)
audit = AuditLog(AUDIT_DATABASE)

app = FastAPI(
    title="Machine Failure Forecaster API",
    version="1.0.0",
    description="Offline synthetic maintenance decision-support backend.",
)


class FeedbackRequest(BaseModel):
    alert_id: str
    technician_id: str = Field(min_length=1)
    feedback: str
    note: str | None = None


class OverrideRequest(BaseModel):
    alert_id: str
    technician_id: str = Field(min_length=1)
    decision: str
    reason: str = Field(min_length=1)


@app.get("/api/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "mode": "offline",
        "machine_count": int(demo.observations["machine_id"].nunique()),
        "observation_count": len(demo.observations),
    }


@app.get("/api/overview")
def overview() -> dict[str, object]:
    return {
        "fault_horizon_hours": config.fault_horizon_hours,
        "machine_count": int(demo.observations["machine_id"].nunique()),
        "observation_count": len(demo.observations),
        "calibration_cutoff": demo.split.calibration_cutoff.isoformat(),
        "test_cutoff": demo.split.test_cutoff.isoformat(),
        "time_metrics": demo.time_metrics,
        "machine_metrics": demo.machine_metrics,
        "machine_metrics_status": demo.machine_metrics_status,
        "calibration_status": demo.calibration_status,
    }


@app.get("/api/predictions")
def predictions(
    model: str = Query(default="lightgbm"),
    threshold: float = Query(default=0.5, ge=0, le=1),
    limit: int = Query(default=50, ge=1, le=500),
) -> dict[str, object]:
    if model not in demo.test_predictions:
        raise HTTPException(status_code=404, detail=f"Unknown model: {model}")
    ranked = (
        demo.test_predictions[model]
        .loc[lambda frame: frame["probability"] >= threshold]
        .sort_values("probability", ascending=False)
        .head(limit)
    )
    candidates = ranked.loc[
        :, ["machine_id", "timestamp", "probability"]
    ].copy()
    candidates["timestamp"] = candidates["timestamp"].map(
        lambda value: value.isoformat() if hasattr(value, "isoformat") else str(value)
    )
    candidates["probability"] = candidates["probability"].astype(float)
    return {
        "model": model,
        "threshold": threshold,
        "count": int(len(ranked)),
        "candidates": candidates.to_dict(orient="records"),
    }


@app.get("/api/capacity")
def capacity(
    model: str = Query(default="lightgbm"),
    threshold: float = Query(default=0.5, ge=0, le=1),
    technician_hours: float = Query(default=config.technician_hours_per_day, ge=0),
) -> dict[str, object]:
    if model not in demo.test_predictions:
        raise HTTPException(status_code=404, detail=f"Unknown model: {model}")
    try:
        sweep = analyze_capacity(
            demo.test_predictions[model],
            config,
            score_threshold=threshold,
            step_hours=0.5,
        )
        scheduled = schedule_inspections(
            demo.test_predictions[model],
            technician_hours_per_day=technician_hours,
            horizon_hours=config.fault_horizon_hours,
            score_threshold=threshold,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {
        "model": model,
        "threshold": threshold,
        "rows": sweep.to_dict(orient="records"),
        "scheduled_inspections": scheduled.loc[
            :, ["machine_id", "timestamp", "probability"]
        ].assign(
            timestamp=lambda frame: frame["timestamp"].map(
                lambda value: value.isoformat() if hasattr(value, "isoformat") else str(value)
            )
        ).to_dict(orient="records"),
    }


@app.post("/api/alerts/{machine_id}")
def create_alert(machine_id: str, model: str = "lightgbm", threshold: float = 0.5) -> dict[str, Any]:
    if model not in demo.test_predictions:
        raise HTTPException(status_code=404, detail=f"Unknown model: {model}")
    ranked = demo.test_predictions[model].loc[
        lambda frame: frame["machine_id"].astype(str).eq(machine_id)
        & frame["probability"].ge(threshold)
    ]
    if ranked.empty:
        raise HTTPException(status_code=404, detail="No alert candidate for this machine")
    selected = ranked.iloc[int(ranked["probability"].argmax())]
    feature_row = pd.DataFrame(
        [selected.loc[list(FEATURE_COLUMNS)].to_dict()],
        columns=FEATURE_COLUMNS,
    )
    try:
        receipt = build_alert_receipt(
            model=demo.models[model],
            model_name=model,
            feature_row=feature_row,
            training_features=demo.split.train.features,
            machine_id=machine_id,
            known_machine_ids=demo.training_machine_ids,
            calibrator=demo.calibrators[model],
            threshold=threshold,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    alert_id = audit.log_alert(
        machine_id,
        receipt,
        issued_at=selected["timestamp"].to_pydatetime(),
    )
    return {"alert_id": alert_id, "receipt": receipt}


@app.post("/api/feedback")
def save_feedback(request: FeedbackRequest) -> dict[str, str]:
    if request.feedback not in ("confirm", "reject"):
        raise HTTPException(status_code=422, detail="feedback must be confirm or reject")
    try:
        interaction_id = audit.record_feedback(
            request.alert_id,
            request.technician_id,
            request.feedback,
            note=request.note,
        )
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return {"interaction_id": interaction_id}


@app.post("/api/overrides")
def save_override(request: OverrideRequest) -> dict[str, str]:
    if request.decision not in ("inspect", "dismiss"):
        raise HTTPException(status_code=422, detail="decision must be inspect or dismiss")
    try:
        interaction_id = audit.record_override(
            request.alert_id,
            request.technician_id,
            request.decision,
            request.reason,
        )
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return {"interaction_id": interaction_id}


@app.get("/api/audit/{alert_id}")
def audit_history(alert_id: str) -> dict[str, object]:
    try:
        return audit.read_history(alert_id)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
