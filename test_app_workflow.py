import sqlite3
from pathlib import Path

import failure_forecaster.audit as audit_module
import requests
from failure_forecaster.audit import AuditLog
from streamlit.testing.v1 import AppTest


def test_streamlit_capacity_and_replay_workflow() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=90).run()

    app.radio[0].set_value("Capacity & cost").run()
    assert not app.exception
    assert app.radio[0].value == "Capacity & cost"
    assert "Capacity slider: inspections and missed faults" in [
        element.value for element in app.subheader
    ]
    assert any("Fault events missed at this capacity" in element.value for element in app.markdown)

    app.radio[0].set_value("Time machine").run()
    assert not app.exception
    app.button[0].click().run()
    app.button[1].click().run()
    assert not app.exception
    assert "**Revealed outcome**" not in {
        element.value for element in app.markdown
    }

    app.button[2].click().run()
    assert not app.exception
    assert "**Revealed outcome**" in {
        element.value for element in app.markdown
    }
    assert "horizon_target" in app.json[-1].value


def test_streamlit_feedback_is_saved_to_local_audit(
    tmp_path: Path,
    monkeypatch,
) -> None:
    database = tmp_path / "ui-audit.sqlite3"
    original_audit_log = AuditLog

    def isolated_audit_log(_database_path: Path) -> AuditLog:
        return original_audit_log(database)

    def backend_offline(*_args, **_kwargs):
        raise requests.ConnectionError("backend disabled for local audit test")

    monkeypatch.setattr(audit_module, "AuditLog", isolated_audit_log)
    monkeypatch.setattr(requests, "request", backend_offline)
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=90).run()

    app.radio[0].set_value("Alerts").run()
    assert not app.exception
    feedback_button = next(
        button for button in app.button if button.label == "Save feedback"
    )
    feedback_button.click().run()

    assert not app.exception
    assert "Feedback saved to the local audit log." in [
        element.value for element in app.success
    ]
    connection = sqlite3.connect(database)
    try:
        row = connection.execute(
            """
            SELECT interaction_type, outcome, technician_id
            FROM technician_interactions
            """
        ).fetchone()
    finally:
        connection.close()
    assert row == ("feedback", "confirm", "tech-01")
