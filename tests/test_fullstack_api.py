"""End-to-end Full-Stack API, AI/DL/SHAP inference, Auth, and Tailwind UI tests."""

from __future__ import annotations

import os

import django
from django.core.management import call_command
import pytest

os.environ["DJANGO_SETTINGS_MODULE"] = "config.test_settings"
django.setup()

from django.core.files.uploadedfile import SimpleUploadedFile  # noqa: E402
from django.test import Client  # noqa: E402
from rest_framework.test import APIClient  # noqa: E402

from accounts.models import AppUser  # noqa: E402
from apps.alerts.models import Alert  # noqa: E402
from apps.machines.models import Machine  # noqa: E402
from apps.predictions.models import Prediction, PredictionExplanation  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def setup_in_memory_db():
    """Migrate schema into SQLite :memory: for isolated API integration tests."""
    call_command("migrate", verbosity=0, interactive=False)
    call_command("sync_model_versions")
    yield


def _auth_client(username: str, email: str, password: str, role: str = "engineer") -> tuple[APIClient, dict]:
    client = APIClient()
    resp = client.post(
        "/api/v1/auth/register/",
        {"username": username, "email": email, "password": password, "role": role},
        format="json",
    )
    assert resp.status_code == 201, resp.data
    client.credentials(HTTP_AUTHORIZATION=f"Bearer {resp.data['access']}")
    return client, resp.data


def test_public_health_and_tailwind_ui_routes() -> None:
    """Verify public health endpoint, Home header/footer/login icon, and all Tailwind UI pages."""
    http = Client()
    health = http.get("/api/v1/health/")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    home = http.get("/")
    assert home.status_code == 200
    assert b"<header" in home.content
    assert b"<footer" in home.content
    assert b'href="/login/"' in home.content
    assert b"css/output.css" in home.content

    for path in (
        "/dashboard/",
        "/login/",
        "/register/",
        "/machines/",
        "/machines/1/",
        "/sensors/",
        "/predictions/",
        "/explainability/",
        "/alerts/",
        "/models/",
    ):
        resp = http.get(path)
        assert resp.status_code == 200, f"UI route failed: {path}"
        assert b"css/output.css" in resp.content


def test_jwt_auth_register_login_refresh_profile_logout_and_roles() -> None:
    """Verify full JWT lifecycle, password hashing, token revocation, and operator RBAC."""
    client, reg_data = _auth_client("eng_user", "eng@predictiq.local", "StrongPass123", role="engineer")
    db_user = AppUser.objects.get(username="eng_user")
    assert db_user.password != "StrongPass123"
    assert db_user.check_password("StrongPass123")

    # Profile
    profile = client.get("/api/v1/auth/profile/")
    assert profile.status_code == 200
    assert profile.data["username"] == "eng_user"

    # Login by email
    anon = APIClient()
    login = anon.post(
        "/api/v1/auth/login/",
        {"identifier": "eng@predictiq.local", "password": "StrongPass123"},
        format="json",
    )
    assert login.status_code == 200
    assert "access" in login.data

    # Refresh
    refreshed = anon.post("/api/v1/auth/refresh/", {"refresh": login.data["refresh"]}, format="json")
    assert refreshed.status_code == 200
    assert "access" in refreshed.data

    # Unauthenticated protected route rejected
    assert anon.get("/api/v1/machines/").status_code == 401

    # Logout revokes access token
    logout = client.post("/api/v1/auth/logout/", {"refresh": reg_data["refresh"]}, format="json")
    assert logout.status_code == 200
    assert client.get("/api/v1/auth/profile/").status_code == 401

    # Operator cannot create machines (403)
    op_client, _ = _auth_client("op_user", "op@predictiq.local", "StrongPass123", role="operator")
    assert op_client.get("/api/v1/machines/").status_code == 200
    forbidden = op_client.post(
        "/api/v1/machines/",
        {"machine_code": "OP-BLOCK", "name": "Blocked"},
        format="json",
    )
    assert forbidden.status_code == 403


def test_machines_sensors_ml_dl_shap_alerts_end_to_end() -> None:
    """Verify machine CRUD, sensor validation, live ML+SHAP prediction, DL RUL prediction, and alerts."""
    client, _ = _auth_client("lead_eng", "lead@predictiq.local", "StrongPass123", role="engineer")

    # 1. Create & query machine
    create_m = client.post(
        "/api/v1/machines/",
        {
            "machine_code": "CNC-900",
            "name": "High-Torque CNC Spindle",
            "machine_type": "L",
            "location": "Bay 3",
        },
        format="json",
    )
    assert create_m.status_code == 201
    machine_id = create_m.data["id"]

    assert client.get("/api/v1/machines/?search=CNC-900").data["count"] == 1
    assert client.get("/api/v1/machines/summary/").data["total"] >= 1

    # 2. Sensor validation & ingestion
    bad_sensor = client.post(
        "/api/v1/sensors/readings/",
        {
            "machine": machine_id,
            "product_type": "L",
            "air_temperature_k": 310.0,
            "process_temperature_k": 300.0,  # invalid: process < air
            "rotational_speed_rpm": 1400,
            "torque_nm": 45.0,
            "tool_wear_min": 50,
        },
        format="json",
    )
    assert bad_sensor.status_code == 400

    good_sensor = client.post(
        "/api/v1/sensors/readings/",
        {
            "machine": machine_id,
            "product_type": "L",
            "air_temperature_k": 298.5,
            "process_temperature_k": 308.9,
            "rotational_speed_rpm": 1520,
            "torque_nm": 41.2,
            "tool_wear_min": 25,
        },
        format="json",
    )
    assert good_sensor.status_code == 201
    assert client.get(f"/api/v1/sensors/history/?machine_id={machine_id}").data["count"] == 1

    # 3. Live Phase 1 ML Failure Prediction + SHAP + Alert + duplicate suppression
    high_stress_payload = {
        "machine_id": machine_id,
        "product_type": "L",
        "air_temperature_k": 303.2,
        "process_temperature_k": 311.5,
        "rotational_speed_rpm": 1320,
        "torque_nm": 65.4,
        "tool_wear_min": 225,
    }
    ml_resp = client.post("/api/v1/predictions/failure/", high_stress_payload, format="json")
    assert ml_resp.status_code == 201, ml_resp.data
    pred_data = ml_resp.data["prediction"]
    exp_data = ml_resp.data["explanation"]
    assert pred_data["task_type"] == "ML_FAILURE"
    assert pred_data["predicted_failure"] is True
    assert pred_data["failure_probability"] >= 0.70
    assert pred_data["health_status"] == "CRITICAL"
    assert len(exp_data["contributions"]) > 0
    assert PredictionExplanation.objects.filter(prediction_id=pred_data["id"]).exists()
    assert Alert.objects.filter(machine_id=machine_id, source_task="ML_FAILURE", is_resolved=False).count() == 1

    # Duplicate high-stress ML prediction should NOT create duplicate unresolved CRITICAL alert
    ml_resp_2 = client.post("/api/v1/predictions/failure/", high_stress_payload, format="json")
    assert ml_resp_2.status_code == 201
    assert Alert.objects.filter(machine_id=machine_id, source_task="ML_FAILURE", is_resolved=False).count() == 1

    # 4. Live Phase 2 DL RUL Prediction using real NASA C-MAPSS FD001 engine #20
    dl_resp = client.post(
        "/api/v1/predictions/rul/",
        {"machine_id": machine_id, "model_type": "LSTM", "sample_engine_id": 20},
        format="json",
    )
    assert dl_resp.status_code == 201, dl_resp.data
    rul_pred = dl_resp.data["prediction"]
    assert rul_pred["task_type"] == "DL_RUL"
    assert rul_pred["rul_unit"] == "cycles"
    assert rul_pred["predicted_rul"] <= 25.0
    assert rul_pred["health_status"] == "CRITICAL"
    assert Alert.objects.filter(machine_id=machine_id, source_task="DL_RUL", is_resolved=False).count() == 1

    # 5. Explanations, History, Model Versions, Machine Health, Maintenance & Alert Resolution
    exp_list = client.get("/api/v1/predictions/explanations/")
    assert exp_list.status_code == 200
    assert len(exp_list.data["global_shap"]["global_feature_importance"]) > 0
    assert len(exp_list.data["local_explanations"]) >= 1

    versions = client.get("/api/v1/models/versions/")
    assert versions.status_code == 200
    assert versions.data["count"] >= 2

    health = client.get(f"/api/v1/machines/{machine_id}/health/")
    assert health.status_code == 200
    assert health.data["latest_ml_prediction"] is not None
    assert health.data["latest_dl_prediction"] is not None

    maint = client.post(
        f"/api/v1/machines/{machine_id}/maintenance/",
        {
            "maintenance_type": "Bearing Inspection",
            "notes": "Replaced worn spindle bearing.",
            "performed_at": "2026-11-27T01:00:00Z",
        },
        format="json",
    )
    assert maint.status_code == 201

    open_alert = Alert.objects.filter(machine_id=machine_id, is_resolved=False).first()
    resolved = client.patch(f"/api/v1/alerts/{open_alert.id}/resolve/", {}, format="json")
    assert resolved.status_code == 200
    assert resolved.data["is_resolved"] is True

    # Confirm Machine and Prediction counts persisted cleanly
    assert Machine.objects.filter(id=machine_id).exists()
    assert Prediction.objects.filter(machine_id=machine_id).count() == 3


def test_seed_demo_data_command_is_idempotent() -> None:
    """Verify seed_demo_data populates 5 machines, 25 readings, ML/DL/SHAP, and is idempotent."""
    from apps.machines.models import MaintenanceRecord
    from apps.sensors.models import SensorReading

    call_command("seed_demo_data")
    assert AppUser.objects.filter(username="demo_engineer").exists()
    for code in ("CNC-101", "TURB-202", "LATHE-303", "PRESS-404", "DRILL-505"):
        assert Machine.objects.filter(machine_code=code).exists()

    readings_before = SensorReading.objects.count()
    preds_before = Prediction.objects.count()
    shap_before = PredictionExplanation.objects.count()
    maint_before = MaintenanceRecord.objects.count()

    assert readings_before >= 25
    assert preds_before >= 10
    assert shap_before >= 5
    assert maint_before >= 5

    # Second run must not duplicate readings, predictions, or maintenance records
    call_command("seed_demo_data")
    assert SensorReading.objects.count() == readings_before
    assert Prediction.objects.count() == preds_before
    assert PredictionExplanation.objects.count() == shap_before
    assert MaintenanceRecord.objects.count() == maint_before


def test_new_features_recommendations_simulator_batch_reports_and_model_comparison() -> None:
    """Verify recommendations, live simulator tick, bulk CSV batch scoring, PDF/CSV export & model comparison."""
    client, _ = _auth_client("feat_eng", "feat@predictiq.local", "StrongPass123", role="engineer")

    machine_resp = client.post(
        "/api/v1/machines/",
        {
            "machine_code": "SIM-777",
            "name": "Telemetry Simulator Mill",
            "machine_type": "M",
            "location": "Bay 7",
        },
        format="json",
    )
    assert machine_resp.status_code == 201
    machine_id = machine_resp.data["id"]

    # 1. Live IoT simulator tick + recommendations
    sim_resp = client.post(
        "/api/v1/predictions/simulate-tick/",
        {"machine_id": machine_id, "mode": "stress"},
        format="json",
    )
    assert sim_resp.status_code == 201, sim_resp.data
    assert sim_resp.data["sensor_reading"] is not None
    assert sim_resp.data["prediction"]["machine_code"] == "SIM-777"
    assert len(sim_resp.data["recommendations"]) >= 1

    # Explanations & machine health also carry actionable recommendations
    exp_resp = client.get(f"/api/v1/predictions/explanations/?machine_id={machine_id}")
    assert exp_resp.status_code == 200
    assert len(exp_resp.data["local_explanations"][0]["recommendations"]) >= 1

    health_resp = client.get(f"/api/v1/machines/{machine_id}/health/")
    assert health_resp.status_code == 200
    assert len(health_resp.data["recommendations"]) >= 1

    # 2. Sample CSV download & Bulk CSV failure prediction
    sample_resp = client.get("/api/v1/predictions/failure/batch-sample/")
    assert sample_resp.status_code == 200
    assert "text/csv" in sample_resp["Content-Type"]
    assert b"product_type" in sample_resp.content

    csv_upload = SimpleUploadedFile(
        "batch.csv",
        sample_resp.content,
        content_type="text/csv",
    )
    batch_resp = client.post(
        "/api/v1/predictions/failure/batch/",
        {"file": csv_upload},
        format="multipart",
    )
    assert batch_resp.status_code == 200, batch_resp.data
    assert batch_resp.data["summary"]["processed_rows"] == 6
    assert batch_resp.data["summary"]["error_rows"] == 0
    assert len(batch_resp.data["results"]) == 6
    assert batch_resp.data["results"][0]["recommendation"]

    # 3. PDF & CSV Health Report export
    csv_report = client.get(f"/api/v1/predictions/reports/export/?export_format=csv&machine_id={machine_id}")
    assert csv_report.status_code == 200
    assert "text/csv" in csv_report["Content-Type"]
    assert b"Machine Code" in csv_report.content
    assert b"SIM-777" in csv_report.content

    pdf_report = client.get("/api/v1/predictions/reports/export/?export_format=pdf")
    assert pdf_report.status_code == 200
    assert "application/pdf" in pdf_report["Content-Type"]
    assert pdf_report.content.startswith(b"%PDF")

    # 4. Model Comparison API (real saved Phase 1 ML & Phase 2 DL benchmarks)
    cmp_resp = client.get("/api/v1/models/comparison/")
    assert cmp_resp.status_code == 200
    assert cmp_resp.data["phase1_ml"]["selected_model"] == "RandomForest"
    for ml_name in ("LogisticRegression", "RandomForest", "XGBoost"):
        assert ml_name in cmp_resp.data["phase1_ml"]["test_metrics"]
    assert cmp_resp.data["phase2_dl"]["selected_model"] == "LSTM"
    for dl_name in ("ANN", "LSTM"):
        assert dl_name in cmp_resp.data["phase2_dl"]["models"]



def test_new_features_recommendations_simulator_batch_reports_and_model_comparison() -> None:
    """Verify recommendations, live IoT simulator, bulk CSV scoring, PDF/CSV export, and model comparison."""
    from django.core.files.uploadedfile import SimpleUploadedFile

    client, _ = _auth_client("feat_eng", "feat@predictiq.local", "StrongPass123", role="engineer")
    machine = client.post(
        "/api/v1/machines/",
        {
            "machine_code": "CNC-950",
            "name": "Precision Mill Alpha",
            "machine_type": "M",
            "location": "Bay 5",
        },
        format="json",
    )
    assert machine.status_code == 201
    machine_id = machine.data["id"]

    # 1. ML & DL Predictions + Machine Health + Explanations include recommendations
    ml_resp = client.post(
        "/api/v1/predictions/failure/",
        {
            "machine_id": machine_id,
            "product_type": "M",
            "air_temperature_k": 302.8,
            "process_temperature_k": 311.0,
            "rotational_speed_rpm": 1340,
            "torque_nm": 64.0,
            "tool_wear_min": 220,
        },
        format="json",
    )
    assert ml_resp.status_code == 201
    assert len(ml_resp.data["recommendations"]) >= 1
    assert ml_resp.data["recommendations"][0]["priority"] in ("CRITICAL", "WARNING")

    dl_resp = client.post(
        "/api/v1/predictions/rul/",
        {"machine_id": machine_id, "model_type": "LSTM", "sample_engine_id": 20},
        format="json",
    )
    assert dl_resp.status_code == 201
    assert len(dl_resp.data["recommendations"]) >= 1

    health_resp = client.get(f"/api/v1/machines/{machine_id}/health/")
    assert health_resp.status_code == 200
    assert len(health_resp.data["recommendations"]) >= 1

    exp_resp = client.get(f"/api/v1/predictions/explanations/?machine_id={machine_id}")
    assert exp_resp.status_code == 200
    assert len(exp_resp.data["local_explanations"][0]["recommendations"]) >= 1

    # 2. Live IoT Simulator tick
    sim_resp = client.post(
        "/api/v1/predictions/simulate-tick/",
        {"machine_id": machine_id, "mode": "stress"},
        format="json",
    )
    assert sim_resp.status_code == 201
    assert sim_resp.data["sensor_reading"] is not None
    assert sim_resp.data["prediction"]["machine"] == machine_id
    assert len(sim_resp.data["recommendations"]) >= 1

    # 3. Bulk CSV Sample Download & Batch Scoring
    sample_resp = client.get("/api/v1/predictions/failure/batch-sample/")
    assert sample_resp.status_code == 200
    assert "text/csv" in sample_resp["Content-Type"]
    assert b"product_type" in sample_resp.content

    csv_file = SimpleUploadedFile("sample.csv", sample_resp.content, content_type="text/csv")
    batch_resp = client.post(
        "/api/v1/predictions/failure/batch/",
        {"file": csv_file},
        format="multipart",
    )
    assert batch_resp.status_code == 200, batch_resp.data
    assert batch_resp.data["summary"]["total_rows"] == 6
    assert batch_resp.data["summary"]["processed_rows"] == 6
    assert batch_resp.data["summary"]["error_rows"] == 0
    assert batch_resp.data["summary"]["critical_count"] >= 1
    assert len(batch_resp.data["results"]) == 6

    # 4. CSV & PDF Health Report Exports
    csv_export = client.get("/api/v1/predictions/reports/export/?export_format=csv")
    assert csv_export.status_code == 200
    assert "text/csv" in csv_export["Content-Type"]
    assert b"CNC-950" in csv_export.content

    pdf_export = client.get(f"/api/v1/predictions/reports/export/?export_format=pdf&machine_id={machine_id}")
    assert pdf_export.status_code == 200
    assert "application/pdf" in pdf_export["Content-Type"]
    assert pdf_export.content.startswith(b"%PDF")

    # 5. Model Comparison API
    comp_resp = client.get("/api/v1/models/comparison/")
    assert comp_resp.status_code == 200
    assert set(["LogisticRegression", "RandomForest", "XGBoost"]).issubset(
        comp_resp.data["phase1_ml"]["test_metrics"].keys()
    )
    assert set(["ANN", "LSTM"]).issubset(comp_resp.data["phase2_dl"]["models"].keys())
