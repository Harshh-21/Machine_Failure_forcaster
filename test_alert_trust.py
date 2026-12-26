import numpy as np
import pandas as pd
import pytest

from failure_forecaster.alerts import build_alert_receipt
from failure_forecaster.calibration import fit_probability_calibrator
from failure_forecaster.features import FEATURE_COLUMNS
from failure_forecaster.models import build_models
from failure_forecaster.trust import assess_sensor_trust


def _training_features() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(2201)
    count = 120
    features = pd.DataFrame(
        {
            "operating_hours": rng.uniform(0, 1000, count),
            "temperature": rng.normal(65, 4, count),
            "vibration": rng.normal(0.2, 0.04, count),
            "load": rng.uniform(0.2, 1.0, count),
        },
        columns=FEATURE_COLUMNS,
    )
    probability = (
        0.004 * features["operating_hours"]
        + 0.07 * (features["temperature"] - 65)
        + 0.8 * (features["vibration"] - 0.2)
        + 0.1
    )
    targets = pd.Series((probability > probability.median()).astype(int))
    return features, targets


def test_sigmoid_calibrator_needs_both_classes_and_maps_to_probabilities() -> None:
    probabilities = np.linspace(0.05, 0.95, 40)
    targets = np.array([0] * 20 + [1] * 20)

    calibrator = fit_probability_calibrator(probabilities, targets, minimum_per_class=5)
    calibrated = calibrator.transform(np.array([0.2, 0.8]))

    assert calibrator.positive_count == 20
    assert calibrator.negative_count == 20
    assert np.all((calibrated >= 0) & (calibrated <= 1))
    assert calibrated[0] < calibrated[1]

    with pytest.raises(ValueError, match="insufficient held-out calibration observations"):
        fit_probability_calibrator([0.1, 0.2, 0.8], [0, 0, 1], minimum_per_class=2)


def test_sensor_gaps_reduce_trust_and_new_or_extreme_inputs_are_flagged() -> None:
    training, _ = _training_features()
    row = training.iloc[[0]].copy()
    row["temperature"] = np.nan
    row["vibration"] = np.nan
    row["load"] = 5.0

    status = assess_sensor_trust(row, training, "M-NEW", {"M-OLD"})

    assert status["sensor_trust"] == 1 / 3
    assert status["missing_sensors"] == ("temperature", "vibration")
    assert status["new_machine"]
    assert "load" in status["unfamiliar_features"]
    assert status["uncertain"]


def test_alert_receipt_exposes_missing_data_factors_and_calibration_status() -> None:
    training, targets = _training_features()
    model = build_models(seed=3)["lightgbm"]
    model.fit(training, targets)
    feature_row = training.iloc[[0]].copy()
    feature_row["vibration"] = np.nan

    receipt = build_alert_receipt(
        model=model,
        model_name="lightgbm",
        feature_row=feature_row,
        training_features=training,
        machine_id="M-NEW",
        known_machine_ids={"M-OLD"},
        calibrator=None,
    )

    assert receipt["decision"] == "review_unknown"
    assert receipt["calibrated_confidence"] is None
    assert receipt["confidence_status"] == "unavailable"
    assert receipt["sensor_trust"] == 2 / 3
    assert receipt["missing_data"] == [
        {"sensor": "vibration", "reason": "reading_missing_at_prediction_time"}
    ]
    assert receipt["explanation_method"] == "SHAP"
    assert receipt["key_factors"]
    assert "calibration_unavailable" in receipt["uncertainty_reasons"]


def test_known_familiar_input_can_show_calibrated_confidence() -> None:
    training, targets = _training_features()
    model = build_models(seed=4)["lightgbm"]
    model.fit(training, targets)
    calibration_scores = np.linspace(0.05, 0.95, 40)
    calibration_targets = np.array([0] * 20 + [1] * 20)
    calibrator = fit_probability_calibrator(calibration_scores, calibration_targets)
    center = training.median()
    scale = training.std().replace(0, 1)
    familiar_index = training.sub(center).abs().div(scale).sum(axis=1).idxmin()
    feature_row = training.loc[[familiar_index]].copy()
    feature_row["vibration"] = np.nan

    receipt = build_alert_receipt(
        model=model,
        model_name="lightgbm",
        feature_row=feature_row,
        training_features=training,
        machine_id="M0001",
        known_machine_ids={"M0001"},
        calibrator=calibrator,
    )

    assert receipt["decision"] in {"alert", "monitor"}
    assert 0 <= receipt["calibrated_confidence"] <= 1
    assert receipt["confidence_status"] == "reduced_sensor_trust"
    assert "calibration_unavailable" not in receipt["uncertainty_reasons"]


@pytest.mark.parametrize("model_name", ["usage_age_baseline", "logistic_regression"])
def test_linear_model_receipts_use_shap(model_name: str) -> None:
    training, targets = _training_features()
    model = build_models(seed=5)[model_name]
    model_features = (
        training.loc[:, ["operating_hours"]]
        if model_name == "usage_age_baseline"
        else training
    )
    model.fit(model_features, targets)
    center = training.median()
    scale = training.std().replace(0, 1)
    familiar_index = training.sub(center).abs().div(scale).sum(axis=1).idxmin()

    receipt = build_alert_receipt(
        model=model,
        model_name=model_name,
        feature_row=training.loc[[familiar_index]],
        training_features=training,
        machine_id="M0001",
        known_machine_ids={"M0001"},
        calibrator=None,
    )

    assert receipt["explanation_method"] == "SHAP"
    assert receipt["key_factors"]
