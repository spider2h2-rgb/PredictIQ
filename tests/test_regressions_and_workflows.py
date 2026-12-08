"""Regression tests covering health aggregation, demo isolation, NASA preview, CSV validation & alert inspections.

Separates deterministic tests (using controlled inference outputs so CI passes without binary artifacts)
from optional real-inference checks gated on local model file availability.
"""

from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import django
from django.core.files.uploadedfile import SimpleUploadedFile
from django.core.management import call_command
from django.utils import timezone
import pytest

os.environ["DJANGO_SETTINGS_MODULE"] = "config.test_settings"
django.setup()

from rest_framework.test import APIClient  # noqa: E402

from apps.alerts.models import Alert  # noqa: E402
from apps.machines.models import Machine, MaintenanceRecord  # noqa: E402
from apps.predictions.models import Prediction  # noqa: E402
from apps.sensors.models import SensorReading  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
HAS_ML_BINARY = (REPO_ROOT / "artifacts" / "models" / "v1.0.0" / "full_pipeline.joblib").is_file()
HAS_DL_BINARY = (REPO_ROOT / "artifacts" / "models" / "dl_v1.0.0" / "lstm_model.keras").is_file()


@pytest.fixture(scope="module", autouse=True)
def _migrate_test_db():
    call_command("migrate", verbosity=0, interactive=False)
    yield


def _auth(username: str) -> APIClient:
    client = APIClient()
    resp = client.post(
        "/api/v1/auth/register/",
        {
            "username": username,
            "email": f"{username}@predictiq.local",
            "password": "StrongPassword123",
            "role": "engineer",
        },
        format="json",
    )
    assert resp.status_code == 201, resp.data
    client.credentials(HTTP_AUTHORIZATION=f"Bearer {resp.data['access']}")
    return client


def _fake_shap(_canonical: dict) -> dict:
    return {
        "explainer_type": "TreeExplainer",
        "base_value": 0.03,
        "contributions": [
            {
                "feature": "Torque [Nm]",
                "shap_value": 0.35,
                "transformed_value": 1.2,
                "direction": "increases_risk",
            }
        ],
        "limitations_note": "Controlled test attribution.",
    }


def _fake_ml_critical(payload: dict) -> dict:
    return {
        "task_type": "ML_FAILURE",
        "predicted_failure": True,
        "failure_probability": 0.91,
        "health_status": "CRITICAL",
        "model_name": "RandomForest",
        "model_version": "1.0.0",
        "canonical_input": payload,
    }


def _fake_ml_healthy(payload: dict) -> dict:
    return {
        "task_type": "ML_FAILURE",
        "predicted_failure": False,
        "failure_probability": 0.04,
        "health_status": "HEALTHY",
        "model_name": "RandomForest",
        "model_version": "1.0.0",
        "canonical_input": payload,
    }


def test_controlled_health_aggregation_preserves_worst_status_alerts_and_offline() -> None:
    """Critical ML -> Healthy RUL stays CRITICAL; Healthy ML + Open Alert stays CRITICAL until resolved; OFFLINE preserved."""
    client = _auth("reg_health_eng")
    m_resp = client.post(
        "/api/v1/machines/",
        {"machine_code": "HLT-100", "name": "Health Press", "machine_type": "M", "location": "Bay 1"},
        format="json",
    )
    assert m_resp.status_code == 201
    mid = m_resp.data["id"]

    ml_payload = {
        "machine_id": mid,
        "product_type": "M",
        "air_temperature_k": 302.5,
        "process_temperature_k": 311.0,
        "rotational_speed_rpm": 1350,
        "torque_nm": 64.0,
        "tool_wear_min": 220,
    }

    with (
        patch("apps.predictions.views.predict_machine_failure", side_effect=_fake_ml_critical),
        patch("apps.predictions.views.explain_ml_prediction", side_effect=_fake_shap),
    ):
        r1 = client.post("/api/v1/predictions/failure/", ml_payload, format="json")
        assert r1.status_code == 201
        assert r1.data["machine"]["status"] == "CRITICAL"

    open_alert_id = r1.data["alert"]["id"]

    # Healthy RUL must NOT overwrite CRITICAL ML failure or open CRITICAL alert
    healthy_dl = {
        "task_type": "DL_RUL",
        "predicted_rul": 112.5,
        "rul_unit": "cycles",
        "health_status": "HEALTHY",
        "model_name": "LSTM",
        "model_version": "dl-1.0.0",
        "cycles_observed": 30,
    }
    with patch("apps.predictions.views.predict_engine_rul_from_sequence", return_value=healthy_dl):
        r2 = client.post(
            "/api/v1/predictions/rul/",
            {"machine_id": mid, "model_type": "LSTM", "sequence": [{"cycle": i} for i in range(1, 31)]},
            format="json",
        )
        assert r2.status_code == 201
        assert r2.data["machine"]["status"] == "CRITICAL"

    # Both ML & DL now HEALTHY, but unresolved CRITICAL alert still keeps machine CRITICAL
    with (
        patch("apps.predictions.views.predict_machine_failure", side_effect=_fake_ml_healthy),
        patch("apps.predictions.views.explain_ml_prediction", side_effect=_fake_shap),
    ):
        r3 = client.post("/api/v1/predictions/failure/", ml_payload, format="json")
        assert r3.status_code == 201
        assert r3.data["machine"]["status"] == "CRITICAL"

    # Machine detail returns each model's status and timestamp
    h_before = client.get(f"/api/v1/machines/{mid}/health/")
    assert h_before.status_code == 200
    assert h_before.data["latest_ml_prediction"]["health_status"] == "HEALTHY"
    assert h_before.data["latest_ml_prediction"]["created_at"] is not None
    assert h_before.data["latest_dl_prediction"]["health_status"] == "HEALTHY"
    assert h_before.data["latest_dl_prediction"]["created_at"] is not None

    # Resolving the alert recalculates overall health down to HEALTHY
    res_alert = client.patch(f"/api/v1/alerts/{open_alert_id}/resolve/", {}, format="json")
    assert res_alert.status_code == 200
    assert Machine.objects.get(pk=mid).status == "HEALTHY"

    # Explicit OFFLINE machine must remain OFFLINE even on new CRITICAL predictions
    off_resp = client.patch(f"/api/v1/machines/{mid}/", {"status": "OFFLINE"}, format="json")
    assert off_resp.status_code == 200
    with (
        patch("apps.predictions.views.predict_machine_failure", side_effect=_fake_ml_critical),
        patch("apps.predictions.views.explain_ml_prediction", side_effect=_fake_shap),
    ):
        r4 = client.post("/api/v1/predictions/failure/", ml_payload, format="json")
        assert r4.status_code == 201
        assert r4.data["machine"]["status"] == "OFFLINE"


def test_controlled_nasa_preview_returns_exact_error_and_zero_db_writes() -> None:
    """NASA preview computes absolute_error and leaves Machine/Sensor/Prediction/Alert counts unchanged."""
    client = _auth("reg_preview_eng")
    counts_before = (
        Machine.objects.count(),
        SensorReading.objects.count(),
        Prediction.objects.count(),
        Alert.objects.count(),
    )

    fake_sample = {
        "engine_id": 20,
        "window_size_required": 30,
        "cycles_count": 184,
        "selected_features": ["sensor_2"],
        "actual_rul_reference": 16,
        "sequence": [{"cycle": i, "sensor_2": 642.0} for i in range(1, 31)],
    }
    fake_dl = {
        "task_type": "DL_RUL",
        "predicted_rul": 19.25,
        "rul_unit": "cycles",
        "health_status": "CRITICAL",
        "model_name": "LSTM",
        "model_version": "dl-1.0.0",
        "cycles_observed": 184,
    }
    with (
        patch("apps.predictions.views.load_sample_cmapss_sequence", return_value=fake_sample),
        patch("apps.predictions.views.predict_engine_rul_from_sequence", return_value=fake_dl),
    ):
        resp = client.post(
            "/api/v1/predictions/rul/preview/",
            {"engine_id": 20, "model_type": "LSTM"},
            format="json",
        )

    assert resp.status_code == 200, resp.data
    assert resp.data["saved"] is False
    assert resp.data["mode"] == "nasa_sample_preview"
    assert resp.data["predicted_rul"] == 19.25
    assert resp.data["actual_rul_reference"] == 16.0
    assert resp.data["absolute_error"] == 3.25
    assert resp.data["rul_unit"] == "cycles"

    assert (
        Machine.objects.count(),
        SensorReading.objects.count(),
        Prediction.objects.count(),
        Alert.objects.count(),
    ) == counts_before


@pytest.mark.skipif(not HAS_DL_BINARY, reason="Local DL .keras model file not present")
def test_real_inference_nasa_preview_zero_db_writes() -> None:
    """Real LSTM inference preview computes true absolute error with zero database writes."""
    client = _auth("reg_real_dl_eng")
    counts_before = (
        Machine.objects.count(),
        SensorReading.objects.count(),
        Prediction.objects.count(),
        Alert.objects.count(),
    )
    resp = client.post(
        "/api/v1/predictions/rul/preview/",
        {"engine_id": 20, "model_type": "LSTM"},
        format="json",
    )
    assert resp.status_code == 200, resp.data
    assert resp.data["absolute_error"] == round(
        abs(resp.data["predicted_rul"] - resp.data["actual_rul_reference"]), 2
    )
    assert (
        Machine.objects.count(),
        SensorReading.objects.count(),
        Prediction.objects.count(),
        Alert.objects.count(),
    ) == counts_before


def test_controlled_simulator_isolation_fleet_exclusion_and_legacy_source() -> None:
    """Simulator ticks write only to isolated demo machine, leave production intact, and default legacy source."""
    Machine.objects.filter(is_demo=True).delete()
    client = _auth("reg_sim_eng")

    # Even if a production machine happens to use PREDICTIQ-DEMO, simulator must NEVER repurpose it
    prod_clash = client.post(
        "/api/v1/machines/",
        {"machine_code": "PREDICTIQ-DEMO", "name": "Prod Press Named Demo", "machine_type": "M"},
        format="json",
    )
    assert prod_clash.status_code == 201
    prod_id = prod_clash.data["id"]

    # Legacy reading without explicit data_source must default to 'legacy'
    legacy_sr = SensorReading.objects.create(
        machine_id=prod_id,
        product_type="M",
        air_temperature_k=298.1,
        process_temperature_k=308.6,
        rotational_speed_rpm=1550,
        torque_nm=40.0,
        tool_wear_min=20,
    )
    assert legacy_sr.data_source == "legacy"

    # Attempting to aim simulator at a production machine must fail with 400
    rejected = client.post(
        "/api/v1/predictions/simulate-tick/",
        {"machine_id": prod_id, "mode": "stress"},
        format="json",
    )
    assert rejected.status_code == 400

    before_summary = client.get("/api/v1/machines/summary/").data

    with (
        patch("apps.predictions.views.predict_machine_failure", side_effect=_fake_ml_critical),
        patch("apps.predictions.views.explain_ml_prediction", side_effect=_fake_shap),
    ):
        sim = client.post("/api/v1/predictions/simulate-tick/", {"mode": "stress"}, format="json")

    assert sim.status_code == 201, sim.data
    demo_id = sim.data["prediction"]["machine"]
    assert demo_id != prod_id
    demo_machine = Machine.objects.get(pk=demo_id)
    assert demo_machine.is_demo is True
    assert Machine.objects.get(pk=prod_id).is_demo is False
    assert Machine.objects.get(pk=prod_id).status == "HEALTHY"
    assert Prediction.objects.filter(machine_id=prod_id).count() == 0
    assert sim.data["prediction"]["data_source"] == "simulator"

    # Production fleet summary, list, dashboard & CSV export exclude the demo machine
    after_summary = client.get("/api/v1/machines/summary/").data
    assert after_summary["critical"] == before_summary["critical"]
    assert after_summary["total"] == before_summary["total"]
    prod_list_ids = [m["id"] for m in client.get("/api/v1/machines/").data["results"]]
    assert demo_id not in prod_list_ids

    csv_export = client.get("/api/v1/predictions/reports/export/?export_format=csv")
    assert csv_export.status_code == 200
    assert b"Data Source" in csv_export.content
    assert b"legacy" in csv_export.content
    assert demo_machine.machine_code.encode("utf-8") not in csv_export.content
    assert b"simulator" not in csv_export.content


def test_controlled_batch_csv_rejects_blank_product_type_and_processes_valid_rows() -> None:
    """Batch CSV with 1 blank product_type row + 1 valid row reports 1 error and 1 success."""
    client = _auth("reg_csv_eng")
    csv_body = (
        "product_type,air_temperature_k,process_temperature_k,rotational_speed_rpm,torque_nm,tool_wear_min\n"
        ",298.5,309.1,1500,42.0,30\n"
        "H,298.1,308.6,1551,42.8,15\n"
    ).encode("utf-8")
    upload = SimpleUploadedFile("mixed.csv", csv_body, content_type="text/csv")

    with patch("apps.predictions.views.predict_machine_failure", side_effect=_fake_ml_healthy):
        resp = client.post("/api/v1/predictions/failure/batch/", {"file": upload}, format="multipart")

    assert resp.status_code == 200, resp.data
    assert resp.data["summary"]["total_rows"] == 2
    assert resp.data["summary"]["processed_rows"] == 1
    assert resp.data["summary"]["success_count"] == 1
    assert resp.data["summary"]["error_rows"] == 1
    assert resp.data["results"][0]["health_status"] == "ERROR"
    assert "product_type" in resp.data["results"][0]["error"]
    assert resp.data["results"][1]["health_status"] == "HEALTHY"


def test_controlled_alert_inspection_resume_cross_machine_guard_and_post_reading() -> None:
    """Alert Start Inspection resumes cleanly, rejects cross-machine links, tracks outcomes, and detects next sensor."""
    client = _auth("reg_insp_eng")
    m1 = client.post(
        "/api/v1/machines/",
        {"machine_code": "INSP-1", "name": "Inspection Mill 1", "machine_type": "M"},
        format="json",
    ).data["id"]
    m2 = client.post(
        "/api/v1/machines/",
        {"machine_code": "INSP-2", "name": "Inspection Mill 2", "machine_type": "M"},
        format="json",
    ).data["id"]

    with (
        patch("apps.predictions.views.predict_machine_failure", side_effect=_fake_ml_critical),
        patch("apps.predictions.views.explain_ml_prediction", side_effect=_fake_shap),
    ):
        ml_r = client.post(
            "/api/v1/predictions/failure/",
            {
                "machine_id": m1,
                "product_type": "M",
                "air_temperature_k": 302.5,
                "process_temperature_k": 311.0,
                "rotational_speed_rpm": 1340,
                "torque_nm": 64.0,
                "tool_wear_min": 220,
            },
            format="json",
        )
    alert_id = ml_r.data["alert"]["id"]

    # First click starts PENDING inspection (201)
    start1 = client.post(f"/api/v1/alerts/{alert_id}/start-inspection/", {}, format="json")
    assert start1.status_code == 201, start1.data
    assert start1.data["resumed"] is False
    insp_id = start1.data["inspection"]["id"]

    # Repeated click resumes same inspection (200) without duplicating
    start2 = client.post(f"/api/v1/alerts/{alert_id}/start-inspection/", {}, format="json")
    assert start2.status_code == 200
    assert start2.data["resumed"] is True
    assert start2.data["inspection"]["id"] == insp_id
    assert MaintenanceRecord.objects.filter(alert_id=alert_id).count() == 1

    # Cross-machine alert link MUST fail with 400
    cross = client.post(
        f"/api/v1/machines/{m2}/maintenance/",
        {
            "alert": alert_id,
            "maintenance_type": "Wrong Machine Inspect",
            "outcome": "FAULT_FOUND",
            "notes": "Should reject",
        },
        format="json",
    )
    assert cross.status_code == 400

    # Complete inspection outcome WITHOUT auto-resolving alert
    upd = client.patch(
        f"/api/v1/machines/{m1}/maintenance/{insp_id}/",
        {
            "maintenance_type": "Replaced Spindle Bearing",
            "notes": "Found inner race scoring.",
            "outcome": "FAULT_FOUND",
        },
        format="json",
    )
    assert upd.status_code == 200, upd.data
    assert upd.data["outcome"] == "FAULT_FOUND"
    assert Alert.objects.get(pk=alert_id).is_resolved is False

    # Before any new reading, first_sensor_after_maintenance is None ("Awaiting next reading")
    h1 = client.get(f"/api/v1/machines/{m1}/health/").data
    assert h1["recent_maintenance"][0]["first_sensor_after_maintenance"] is None

    # Ingest a sensor reading timestamped strictly after inspection completion
    future_ts = (timezone.now() + timedelta(minutes=5)).isoformat()
    sr_post = client.post(
        "/api/v1/sensors/readings/",
        {
            "machine": m1,
            "product_type": "M",
            "air_temperature_k": 298.2,
            "process_temperature_k": 308.8,
            "rotational_speed_rpm": 1540,
            "torque_nm": 41.0,
            "tool_wear_min": 5,
            "recorded_at": future_ts,
        },
        format="json",
    )
    assert sr_post.status_code == 201, sr_post.data

    h2 = client.get(f"/api/v1/machines/{m1}/health/").data
    first_sr = h2["recent_maintenance"][0]["first_sensor_after_maintenance"]
    assert first_sr is not None
    assert first_sr["id"] == sr_post.data["id"]

    # Explicit alert resolution succeeds cleanly
    res = client.patch(f"/api/v1/alerts/{alert_id}/resolve/", {}, format="json")
    assert res.status_code == 200
    assert res.data["is_resolved"] is True


def test_controlled_batch_csv_computes_accuracy_and_confusion_matrix() -> None:
    """Labeled batch CSV calculates exact accuracy, precision, recall, F1, and confusion matrix."""
    client = _auth("reg_eval_eng")
    csv_body = (
        "product_type,air_temperature_k,process_temperature_k,rotational_speed_rpm,torque_nm,tool_wear_min,actual_failure\n"
        "L,298.9,310.2,1400,55.0,150,1\n"
        "M,298.1,308.6,1550,35.0,40,0\n"
        "H,299.2,309.5,1420,52.0,110,0\n"
        "L,298.0,308.5,1580,32.0,60,1\n"
        ",298.5,309.1,1500,42.0,30,0\n"
    ).encode("utf-8")
    upload = SimpleUploadedFile("labeled_eval.csv", csv_body, content_type="text/csv")

    def _side_effect(payload: dict) -> dict:
        if float(payload["torque_nm"]) >= 50.0:
            return _fake_ml_critical(payload)
        return _fake_ml_healthy(payload)

    with patch("apps.predictions.views.predict_machine_failure", side_effect=_side_effect):
        resp = client.post("/api/v1/predictions/failure/batch/", {"file": upload}, format="multipart")

    assert resp.status_code == 200, resp.data
    summary = resp.data["summary"]
    ev = resp.data["evaluation"]
    assert summary["total_rows"] == 5
    assert summary["processed_rows"] == 4
    assert summary["error_rows"] == 1
    assert summary["evaluated_rows"] == 4
    assert summary["accuracy_pct"] == 50.0

    assert ev["evaluated_rows"] == 4
    assert ev["correct_predictions"] == 2
    assert ev["incorrect_predictions"] == 2
    assert ev["accuracy"] == 0.5
    assert ev["accuracy_pct"] == 50.0
    assert ev["precision"] == 0.5
    assert ev["recall"] == 0.5
    assert ev["f1_score"] == 0.5
    assert ev["confusion_matrix"] == {"tp": 1, "tn": 1, "fp": 1, "fn": 1}
    assert [r["is_correct"] for r in resp.data["results"]] == [True, True, False, False, None]


@pytest.mark.skipif(not HAS_ML_BINARY, reason="Local RandomForest joblib bundle not present")
def test_real_inference_demo_test_csv_and_batch_sample_endpoint() -> None:
    """Built-in demo test dataset is served by batch-sample and scores >=90% accuracy with real RF."""
    demo_csv = REPO_ROOT / "data" / "samples" / "demo_test_dataset.csv"
    assert demo_csv.is_file()

    client = _auth("reg_demo_real_eng")
    sample_resp = client.get("/api/v1/predictions/failure/batch-sample/")
    assert sample_resp.status_code == 200
    assert b"actual_failure" in sample_resp.content

    upload = SimpleUploadedFile("demo_test_dataset.csv", sample_resp.content, content_type="text/csv")
    batch_resp = client.post("/api/v1/predictions/failure/batch/", {"file": upload}, format="multipart")
    assert batch_resp.status_code == 200, batch_resp.data
    assert batch_resp.data["summary"]["total_rows"] == 20
    assert batch_resp.data["summary"]["error_rows"] == 0
    assert batch_resp.data["evaluation"]["evaluated_rows"] == 20
    assert batch_resp.data["evaluation"]["accuracy_pct"] >= 90.0

