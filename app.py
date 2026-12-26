"""Offline Streamlit interface for the machine failure forecaster workshop."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st

from failure_forecaster.alerts import build_alert_receipt
from failure_forecaster.audit import AuditLog
from failure_forecaster.config import DEFAULT_CONFIG_PATH, ProjectConfig, load_config
from failure_forecaster.demo import DemoRun, build_demo_run
from failure_forecaster.features import FEATURE_COLUMNS
from failure_forecaster.scheduling import analyze_capacity, schedule_inspections

ROOT = Path(__file__).resolve().parent
AUDIT_DATABASE = ROOT / "data" / "audit.sqlite3"
BACKEND_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Machine Failure Forecaster",
    page_icon="🛠️",
    layout="wide",
)


def _inject_theme() -> None:
    st.markdown(
        """
        <style>
        :root {
            --ink: #17283a;
            --muted: #66768a;
            --line: #dde5ed;
            --blue: #176b87;
            --blue-deep: #124f66;
            --orange: #ef9a4d;
            --surface: #ffffff;
            --canvas: #f4f7f9;
        }
        .stApp {
            background: var(--canvas);
            color: var(--ink);
        }
        [data-testid="stAppViewContainer"] > .main {
            background:
                radial-gradient(circle at 92% 4%, rgba(23,107,135,.07), transparent 22rem),
                var(--canvas);
        }
        .block-container {
            max-width: 1180px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        h1, h2, h3 {
            color: var(--ink);
            letter-spacing: -.035em;
        }
        h1 {
            font-size: 2.35rem;
            margin-bottom: .15rem;
        }
        [data-testid="stCaptionContainer"] {
            color: var(--muted);
        }
        [data-testid="stSidebar"] {
            background: #edf3f6;
            border-right: 1px solid var(--line);
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {
            font-size: 1.05rem;
        }
        [data-testid="stHorizontalBlock"] {
            align-items: stretch;
        }
        [data-testid="stMetric"] {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 14px;
            padding: 18px;
            box-shadow: 0 8px 24px rgba(27, 59, 78, .05);
        }
        [data-testid="stMetricLabel"] {
            color: var(--muted);
            font-size: .78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: .08em;
        }
        [data-testid="stMetricValue"] {
            color: var(--ink);
            font-size: 1.55rem;
        }
        [data-testid="stRadio"] > div {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 12px;
            padding: 5px;
            box-shadow: 0 6px 18px rgba(27, 59, 78, .04);
        }
        [role="radiogroup"] label {
            border-radius: 8px;
            padding: 7px 12px;
        }
        [role="radiogroup"] label:has(input:checked) {
            background: #e5f1f5;
        }
        [data-testid="stDataFrame"] {
            border: 1px solid var(--line);
            border-radius: 12px;
            overflow: hidden;
            background: var(--surface);
        }
        [data-testid="stDataFrame"] [role="table"] {
            font-size: .88rem;
        }
        [data-testid="stAlert"] {
            border-radius: 12px;
            border: 1px solid var(--line);
        }
        [data-testid="stTextInput"] input,
        [data-testid="stSelectbox"] > div,
        [data-testid="stSlider"] {
            border-radius: 9px;
        }
        .dashboard-hero {
            position: relative;
            overflow: hidden;
            background: linear-gradient(135deg, #153f52 0%, #176b87 72%, #2a7f94 100%);
            border-radius: 18px;
            padding: 26px 30px;
            margin: 6px 0 22px;
            color: white;
        }
        .dashboard-hero:after {
            content: "";
            position: absolute;
            width: 240px;
            height: 240px;
            right: -70px;
            bottom: -150px;
            border: 28px solid rgba(255,255,255,.08);
            border-radius: 50%;
        }
        .dashboard-hero .eyebrow {
            color: #b8dde7;
            font-size: .72rem;
            font-weight: 800;
            letter-spacing: .14em;
            text-transform: uppercase;
        }
        .dashboard-hero h2 {
            color: white;
            margin: 5px 0 6px;
            font-size: 1.55rem;
        }
        .dashboard-hero p {
            max-width: 680px;
            margin: 0;
            color: #d8eaf0;
            font-size: .92rem;
        }
        .section-rule {
            border: 0;
            border-top: 1px solid var(--line);
            margin: 22px 0 18px;
        }
        .status-chip {
            display: inline-block;
            border-radius: 999px;
            background: #e8f3f6;
            color: var(--blue-deep);
            padding: 5px 10px;
            font-size: .75rem;
            font-weight: 800;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Generating synthetic data and training offline models...")
def _cached_demo(config: ProjectConfig) -> DemoRun:
    return build_demo_run(config)


def _backend_request(
    method: str,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    try:
        response = requests.request(
            method,
            f"{BACKEND_URL}{path}",
            params=params,
            json=payload,
            timeout=10,
        )
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


def main() -> None:
    _inject_theme()
    st.title("Machine Failure Forecaster")
    st.caption("Offline maintenance decision support  /  synthetic workshop data")
    st.markdown(
        '<div class="status-chip">Advisory workflow · no machine control</div>',
        unsafe_allow_html=True,
    )

    try:
        config = load_config(DEFAULT_CONFIG_PATH)
        demo = _cached_demo(config)
    except (OSError, ValueError) as error:
        st.error(f"Unable to prepare the offline demo: {error}")
        st.stop()

    backend_health = _backend_request("GET", "/api/health")
    model_name, threshold, technician_hours = _sidebar(config, backend_health is not None)
    predictions = demo.test_predictions[model_name]
    calibrated = demo.calibrators[model_name]
    if calibrated is None:
        st.info(f"Calibrated confidence unavailable: {demo.calibration_status[model_name]}")

    section = st.radio(
        "View",
        ["Overview", "Capacity & cost", "Alerts", "Time machine", "Audit"],
        key="main_section",
        horizontal=True,
        label_visibility="collapsed",
    )
    if section == "Overview":
        _render_overview(config, demo, _backend_request("GET", "/api/overview"))
    elif section == "Capacity & cost":
        _render_capacity(
            config,
            predictions,
            technician_hours,
            threshold,
            model_name,
            _backend_request(
                "GET",
                "/api/capacity",
                params={
                    "model": model_name,
                    "threshold": threshold,
                    "technician_hours": technician_hours,
                },
            ),
        )
    elif section == "Alerts":
        _render_alerts(
            demo,
            model_name,
            predictions,
            threshold,
            _backend_request(
                "GET",
                "/api/predictions",
                params={"model": model_name, "threshold": threshold, "limit": 500},
            ),
        )
    elif section == "Time machine":
        _render_replay(demo, model_name)
    elif section == "Audit":
        _render_audit_history()


def _sidebar(config: ProjectConfig, backend_connected: bool) -> tuple[str, float, float]:
    with st.sidebar:
        st.header("Demo settings")
        if backend_connected:
            st.caption("Backend: connected · live data enabled")
        else:
            st.caption("Backend: optional service offline")
        model_name = st.selectbox(
            "Candidate model",
            ["usage_age_baseline", "logistic_regression", "lightgbm"],
            index=2,
            format_func=lambda value: {
                "usage_age_baseline": "Usage-age baseline",
                "logistic_regression": "Logistic regression",
                "lightgbm": "LightGBM",
            }[value],
        )
        threshold = st.slider(
            "Raw score threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.01,
            help="This is an uncalibrated model-score cutoff, not calibrated confidence.",
        )
        max_hours = max(0.0, float(config.technician_hours_per_day))
        technician_hours = st.slider(
            "Technician hours per day",
            min_value=0.0,
            max_value=max_hours if max_hours > 0 else 1.0,
            value=max_hours,
            step=0.5 if max_hours > 0 else 0.25,
        )
        st.caption(f"Fault horizon: {config.fault_horizon_hours} hours")
        st.caption(f"Configuration: {DEFAULT_CONFIG_PATH.name}")
    return model_name, threshold, technician_hours


def _render_overview(
    config: ProjectConfig,
    demo: DemoRun,
    backend_data: dict[str, Any] | None = None,
) -> None:
    st.markdown(
        """
        <section class="dashboard-hero">
          <div class="eyebrow">Workshop overview</div>
          <h2>Forecasting with human judgment in the loop</h2>
          <p>Compare candidates, assess capacity, review alert evidence, and record
          technician decisions in one offline workspace.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    overview = backend_data or {}
    observation_count = int(overview.get("observation_count", len(demo.observations)))
    machine_count = int(
        overview.get("machine_count", demo.observations["machine_id"].nunique())
    )
    time_metric_data = overview.get("time_metrics", demo.time_metrics)
    machine_metric_data = overview.get("machine_metrics", demo.machine_metrics)
    calibration_data = overview.get("calibration_status", demo.calibration_status)
    best_model = max(
        time_metric_data,
        key=lambda name: time_metric_data[name].get("pr_auc") or 0.0,
    )
    best_pr_auc = time_metric_data[best_model].get("pr_auc")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Workshop machines", f"{machine_count:,}")
    c2.metric("Sensor observations", f"{observation_count:,}")
    c3.metric("Fault horizon", f"{config.fault_horizon_hours} hrs")
    c4.metric(
        "Top PR-AUC",
        "—" if best_pr_auc is None else f"{float(best_pr_auc):.3f}",
    )

    st.markdown('<hr class="section-rule">', unsafe_allow_html=True)
    st.subheader("Evaluation overview")
    st.write(
        "The time-ordered test follows a separate calibration period. "
        "Training and calibration label windows are purged at split boundaries."
    )
    calibration_cutoff = overview.get("calibration_cutoff", demo.split.calibration_cutoff)
    test_cutoff = overview.get("test_cutoff", demo.split.test_cutoff)
    st.caption(
        f"Calibration cutoff: {calibration_cutoff} · "
        f"final test starts: {test_cutoff} · observations: {observation_count:,}"
    )
    time_metrics = pd.DataFrame(time_metric_data).T
    st.markdown("**Time-ordered holdout metrics**")
    st.caption("Raw score threshold 0.5")
    time_chart, time_table = st.columns([0.8, 1.2])
    with time_chart:
        if "pr_auc" in time_metrics:
            chart_data = time_metrics[["pr_auc"]].rename(
                columns={"pr_auc": "PR-AUC"}
            )
            st.bar_chart(chart_data, color="#176b87", height=220)
    with time_table:
        st.dataframe(
            time_metrics,
            hide_index=False,
            width="stretch",
        )
    if machine_metric_data is None:
        st.warning(
            "Machine-held-out evaluation unavailable: "
            f"{overview.get('machine_metrics_status', demo.machine_metrics_status)}"
        )
    else:
        st.markdown("**Machine-held-out metrics** (raw score threshold 0.5)")
        st.dataframe(pd.DataFrame(machine_metric_data).T, width="stretch")
    st.markdown("**Calibration status**")
    st.dataframe(
        pd.DataFrame(
            [
                {"model": name, "status": status}
                for name, status in calibration_data.items()
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.info(
        "Results are from one seeded synthetic run and are not estimates of real-machine "
        "performance. PR-AUC is average precision; fault-event recall counts represented "
        "fault events in the test window."
    )
    st.caption(
        f"Configured reference costs: inspection ${config.inspection_cost:,.2f}; "
        f"missed failure ${config.missed_failure_cost:,.2f}. Replace these assumptions "
        "with reviewed local costs before operational interpretation."
    )


def _render_capacity(
    config: ProjectConfig,
    predictions: pd.DataFrame,
    technician_hours: float,
    threshold: float,
    model_name: str,
    backend_data: dict[str, Any] | None = None,
) -> None:
    st.subheader("Capacity slider: inspections and missed faults")
    try:
        if backend_data is None:
            sweep = analyze_capacity(
                predictions,
                config,
                score_threshold=threshold,
                step_hours=0.5,
            )
            scheduled = schedule_inspections(
                predictions,
                technician_hours_per_day=technician_hours,
                horizon_hours=config.fault_horizon_hours,
                score_threshold=threshold,
            )
        else:
            sweep = pd.DataFrame(backend_data["rows"])
            scheduled = pd.DataFrame(backend_data["scheduled_inspections"])
            if not scheduled.empty:
                scheduled["timestamp"] = pd.to_datetime(scheduled["timestamp"], utc=True)
    except ValueError as error:
        st.error(f"Capacity analysis unavailable: {error}")
        return
    except (KeyError, TypeError) as error:
        st.error(f"Backend returned incomplete capacity data: {error}")
        return

    selected = sweep.loc[
        (sweep["technician_hours_per_day"] - technician_hours).abs() < 1e-9
    ]
    if selected.empty:
        selected = sweep.iloc[[(sweep["technician_hours_per_day"] - technician_hours).abs().argmin()]]
    result = selected.iloc[0]
    first, second, third = st.columns(3)
    first.metric("Inspections scheduled", int(result["scheduled_inspections"]))
    second.metric("Observed faults missed", int(result["missed_fault_events"]))
    third.metric("Estimated total cost", f"${result['estimated_total_cost']:,.2f}")
    st.caption(
        f"{int(result['detected_fault_events'])} of "
        f"{int(result['eligible_fault_events'])} represented fault events detected; "
        f"{int(result['false_alarm_inspections'])} scheduled inspections were not followed "
        "by an in-horizon fault."
    )

    missed_chart, cost_chart = st.columns(2)
    if sweep["missed_fault_events"].nunique() > 1:
        with missed_chart:
            st.line_chart(
                sweep.loc[
                    :, ["technician_hours_per_day", "missed_fault_events"]
                ],
                x="technician_hours_per_day",
                y="missed_fault_events",
                width="stretch",
            )
    else:
        missed_chart.caption("Missed event count is constant across this capacity range.")
    if sweep["estimated_total_cost"].nunique() > 1:
        with cost_chart:
            st.line_chart(
                sweep.loc[
                    :, ["technician_hours_per_day", "estimated_total_cost"]
                ],
                x="technician_hours_per_day",
                y="estimated_total_cost",
                width="stretch",
            )
    else:
        cost_chart.caption("Estimated cost is constant across this capacity range.")
    st.dataframe(sweep, hide_index=True, width="stretch")
    st.download_button(
        "Download capacity analysis",
        data=sweep.to_csv(index=False).encode("utf-8"),
        file_name="capacity-analysis.csv",
        mime="text/csv",
        key="download_capacity",
    )
    missed = result["missed_event_ids"]
    if missed:
        st.markdown("**Fault events missed at this capacity**")
        st.write(list(missed))
    else:
        st.markdown("Fault events missed at this capacity: none.")
    st.markdown("**Selected inspections**")
    st.dataframe(
        scheduled.loc[:, ["machine_id", "timestamp", "probability"]],
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Capacity scheduling uses the raw model-score threshold and an assumed one-hour "
        "inspection duration. Cost totals are illustrative, not measured business costs."
    )


def _render_alerts(
    demo: DemoRun,
    model_name: str,
    predictions: pd.DataFrame,
    threshold: float,
    backend_data: dict[str, Any] | None = None,
) -> None:
    st.subheader("Ranked candidates and alert receipt")
    if backend_data is None:
        ranked = predictions.loc[predictions["probability"] >= threshold].sort_values(
            "probability",
            ascending=False,
        )
    else:
        ranked = pd.DataFrame(backend_data.get("candidates", []))
        if not ranked.empty:
            ranked["timestamp"] = pd.to_datetime(ranked["timestamp"], utc=True)
    if ranked.empty:
        st.info("No held-out predictions meet this raw-score threshold.")
        return
    calibrator = demo.calibrators[model_name]
    display = ranked.loc[:, ["machine_id", "timestamp", "probability"]].copy()
    display = display.rename(columns={"probability": "raw_model_score"})
    display["calibrated_confidence"] = (
        calibrator.transform(ranked["probability"].to_numpy())
        if calibrator is not None
        else None
    )
    st.dataframe(display.head(50), hide_index=True, width="stretch")
    st.download_button(
        "Download ranked candidates",
        data=display.to_csv(index=False).encode("utf-8"),
        file_name="ranked-alert-candidates.csv",
        mime="text/csv",
        key="download_alert_candidates",
    )

    options = ranked["machine_id"].astype(str).drop_duplicates().tolist()
    machine_id = st.selectbox("Receipt machine", options)
    candidates = ranked.loc[ranked["machine_id"].astype(str) == machine_id]
    selected = candidates.iloc[candidates["probability"].argmax()]
    alert_key = _alert_session_key(model_name, machine_id, selected["timestamp"])
    alert_record = st.session_state.get("backend_alert_records", {}).get(alert_key)
    if alert_record is None:
        response = _backend_request(
            "POST",
            f"/api/alerts/{machine_id}",
            params={"model": model_name, "threshold": threshold},
        )
        if response is not None:
            alert_record = response
            st.session_state.setdefault("audit_alert_ids", {})[alert_key] = response[
                "alert_id"
            ]
        else:
            feature_row = pd.DataFrame(
                [selected.loc[list(FEATURE_COLUMNS)].to_dict()],
                columns=FEATURE_COLUMNS,
            ) if set(FEATURE_COLUMNS).issubset(selected.index) else None
            if feature_row is None:
                local_selected = predictions.loc[
                    (predictions["machine_id"].astype(str) == machine_id)
                    & (predictions["timestamp"] == selected["timestamp"])
                ].iloc[0]
                feature_row = pd.DataFrame(
                    [local_selected.loc[list(FEATURE_COLUMNS)].to_dict()],
                    columns=FEATURE_COLUMNS,
                )
            try:
                receipt = build_alert_receipt(
                    model=demo.models[model_name],
                    model_name=model_name,
                    feature_row=feature_row,
                    training_features=demo.split.train.features,
                    machine_id=machine_id,
                    known_machine_ids=demo.training_machine_ids,
                    calibrator=calibrator,
                    threshold=threshold,
                )
            except ValueError as error:
                st.error(f"Could not build an alert receipt: {error}")
                return
            alert_record = {
                "alert_id": _get_or_create_alert_id(receipt, selected["timestamp"]),
                "receipt": receipt,
            }
        st.session_state.setdefault("backend_alert_records", {})[alert_key] = alert_record

    receipt = alert_record["receipt"]
    alert_id = alert_record["alert_id"]
    if receipt["decision"] == "review_unknown":
        st.warning("I don't know mode: escalate for human review; do not treat this as a confident prediction.")
    elif receipt["decision"] == "alert":
        st.error("Alert candidate: human inspection decision required.")
    else:
        st.success("Below the raw score threshold; this is not an all-clear guarantee.")
    st.json(receipt)
    st.caption(
        "Model factors and median substitutions explain this model only; they do not "
        "establish causes or prescribe machine changes."
    )
    _render_feedback_forms(receipt, alert_id)


def _alert_session_key(model_name: str, machine_id: str, timestamp: Any) -> str:
    return (
        f"{model_name}@{machine_id}@"
        f"{pd.Timestamp(timestamp).isoformat()}"
    )


def _render_feedback_forms(receipt: dict[str, Any], alert_id: str) -> None:
    st.markdown("**Technician feedback and human override**")
    technician_id = st.text_input("Technician ID", value="tech-01", key="technician_id")
    feedback_col, override_col = st.columns(2)

    with feedback_col:
        with st.form("technician_feedback_form"):
            feedback = st.selectbox("Feedback", ["confirm", "reject"])
            note = st.text_input("Feedback note")
            submitted = st.form_submit_button("Save feedback")
        if submitted:
            if not technician_id.strip():
                st.error("Technician ID must not be empty.")
            else:
                result = _backend_request(
                    "POST",
                    "/api/feedback",
                    payload={
                        "alert_id": alert_id,
                        "technician_id": technician_id.strip(),
                        "feedback": feedback,
                        "note": note or None,
                    },
                )
                if result is not None:
                    st.success("Feedback saved to the backend audit log.")
                else:
                    try:
                        AuditLog(AUDIT_DATABASE).record_feedback(
                            alert_id,
                            technician_id.strip(),
                            feedback,
                            note=note or None,
                        )
                        st.success("Feedback saved to the local audit log.")
                    except (OSError, sqlite3.Error, ValueError) as error:
                        st.error(f"Could not save feedback: {error}")

    with override_col:
        with st.form("human_override_form"):
            decision = st.selectbox("Human decision", ["inspect", "dismiss"])
            reason = st.text_input("Override reason")
            submitted = st.form_submit_button("Save human override")
        if submitted:
            if not technician_id.strip() or not reason.strip():
                st.error("Technician ID and override reason are required.")
            else:
                result = _backend_request(
                    "POST",
                    "/api/overrides",
                    payload={
                        "alert_id": alert_id,
                        "technician_id": technician_id.strip(),
                        "decision": decision,
                        "reason": reason.strip(),
                    },
                )
                if result is not None:
                    st.success("Override saved to backend; no machine control is performed.")
                else:
                    try:
                        AuditLog(AUDIT_DATABASE).record_override(
                            alert_id,
                            technician_id.strip(),
                            decision,
                            reason.strip(),
                        )
                        st.success("Override saved locally; no machine control is performed.")
                    except (OSError, sqlite3.Error, ValueError) as error:
                        st.error(f"Could not save override: {error}")


def _get_or_create_alert_id(
    receipt: dict[str, Any],
    timestamp: pd.Timestamp,
) -> str:
    key = (
        f"{receipt['model_name']}@{receipt['machine_id']}@"
        f"{pd.Timestamp(timestamp).isoformat()}"
    )
    alert_ids: dict[str, str] = st.session_state.setdefault("audit_alert_ids", {})
    if key not in alert_ids:
        alert_ids[key] = AuditLog(AUDIT_DATABASE).log_alert(
            str(receipt["machine_id"]),
            receipt,
            issued_at=pd.Timestamp(timestamp).to_pydatetime(),
        )
    return alert_ids[key]


def _render_replay(demo: DemoRun, model_name: str) -> None:
    st.subheader("Time machine replay")
    st.write(
        "Step through the final time-ordered segment. Outcomes remain hidden until "
        "you explicitly reveal the current step."
    )
    if (
        st.session_state.get("replay_model") is not None
        and st.session_state["replay_model"] != model_name
    ):
        st.session_state.pop("offline_replay", None)
        st.session_state.pop("replay_frame", None)
        st.session_state.pop("replay_outcome", None)
    if st.button("Start / reset replay", key="replay_start"):
        try:
            st.session_state["offline_replay"] = demo.make_replay(model_name)
            st.session_state["replay_model"] = model_name
            st.session_state.pop("replay_frame", None)
            st.session_state.pop("replay_outcome", None)
        except ValueError as error:
            st.error(f"Replay unavailable: {error}")

    replay = st.session_state.get("offline_replay")
    if replay is None:
        st.info("Start replay to begin.")
        return
    step_col, reveal_col = st.columns(2)
    with step_col:
        if st.button("Step forward", key="replay_step"):
            st.session_state.pop("replay_outcome", None)
            try:
                st.session_state["replay_frame"] = replay.step()
            except StopIteration:
                st.info("Replay reached the end of the held-out segment.")
    frame = st.session_state.get("replay_frame")
    if frame is None:
        st.info("No prediction step selected yet.")
        return
    st.markdown(f"**{frame.machine_id} · {frame.timestamp}**")
    st.metric("Risk score (uncalibrated if calibration unavailable)", f"{frame.risk_score:.3f}")
    trust_col, progress_col = st.columns([0.35, 1.65])
    with trust_col:
        st.metric("Sensor trust", f"{frame.sensor_trust:.0%}")
    with progress_col:
        st.write("Sensor coverage")
        st.progress(frame.sensor_trust)
    st.json(frame.features)
    with reveal_col:
        if st.button("Reveal what happened", key="replay_reveal"):
            st.session_state["replay_outcome"] = replay.reveal_actual()
    outcome = st.session_state.get("replay_outcome")
    if outcome is not None:
        st.markdown("**Revealed outcome**")
        st.json(
            {
                "horizon_target": outcome.target,
                "censored": outcome.censoring_flag,
                "fault_date": (
                    None if outcome.fault_date is None else outcome.fault_date.isoformat()
                ),
                "lead_time_hours": outcome.lead_time_hours,
            }
        )


def _render_audit_history() -> None:
    st.subheader("Local audit history")
    alert_ids = st.session_state.get("audit_alert_ids", {})
    if not alert_ids:
        st.info("No alerts have been opened for feedback in this session.")
        return
    selected_key = st.selectbox("Audited alert", list(alert_ids))
    if st.button("Load audit history", key="load_audit_history"):
        history = _backend_request(
            "GET",
            f"/api/audit/{alert_ids[selected_key]}",
        )
        if history is not None:
            st.json(history)
        else:
            try:
                st.json(AuditLog(AUDIT_DATABASE).read_history(alert_ids[selected_key]))
            except (OSError, sqlite3.Error, ValueError) as error:
                st.error(f"Could not load audit history: {error}")


if __name__ == "__main__":
    main()
