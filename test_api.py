import pandas as pd
from fastapi.testclient import TestClient

import failure_forecaster.api as api_module
from failure_forecaster.audit import AuditLog
from failure_forecaster.api import app


def test_api_health_overview_and_predictions() -> None:
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        overview = client.get("/api/overview")
        assert overview.status_code == 200
        assert overview.json()["machine_count"] == 40

        predictions = client.get(
            "/api/predictions",
            params={"model": "lightgbm", "threshold": 0.5, "limit": 5},
        )
        assert predictions.status_code == 200
        payload = predictions.json()
        assert payload["model"] == "lightgbm"
        assert len(payload["candidates"]) <= 5


def test_api_capacity_returns_retrospective_rows() -> None:
    with TestClient(app) as client:
        response = client.get(
            "/api/capacity",
            params={"model": "lightgbm", "threshold": 0.5},
        )
    assert response.status_code == 200
    rows = response.json()["rows"]
    assert rows
    frame = pd.DataFrame(rows)
    assert "scheduled_inspections" in frame
    assert "estimated_total_cost" in frame


def test_alert_feedback_and_audit_round_trip(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(api_module, "audit", AuditLog(tmp_path / "api-audit.sqlite3"))
    with TestClient(app) as client:
        candidates = client.get(
            "/api/predictions",
            params={"model": "lightgbm", "threshold": 0, "limit": 1},
        ).json()["candidates"]
        machine_id = candidates[0]["machine_id"]
        alert_response = client.post(
            f"/api/alerts/{machine_id}",
            params={"model": "lightgbm", "threshold": 0},
        )
        assert alert_response.status_code == 200
        alert_id = alert_response.json()["alert_id"]

        feedback_response = client.post(
            "/api/feedback",
            json={
                "alert_id": alert_id,
                "technician_id": "tech-test",
                "feedback": "confirm",
                "note": "verified",
            },
        )
        assert feedback_response.status_code == 200
        history = client.get(f"/api/audit/{alert_id}")

    assert history.status_code == 200
    assert history.json()["interactions"][0]["outcome"] == "confirm"
