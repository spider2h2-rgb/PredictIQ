"""Idempotent management command to populate realistic demo machines, sensors, AI predictions, SHAP, and alerts."""

from __future__ import annotations

from datetime import timedelta

from django.core.management import call_command
from django.core.management.base import BaseCommand
from django.utils import timezone

from accounts.models import AppUser
from apps.alerts.models import Alert
from apps.alerts.service import evaluate_and_create_alert
from apps.machines.models import Machine, MaintenanceRecord
from apps.model_management.models import ModelVersion
from apps.predictions.models import Prediction, PredictionExplanation
from apps.sensors.models import SensorReading
from services.dl_service import load_sample_cmapss_sequence, predict_engine_rul_from_sequence
from services.ml_service import predict_machine_failure
from services.shap_service import explain_ml_prediction

SEVERITY_RANK = {"HEALTHY": 0, "WARNING": 1, "CRITICAL": 2}

DEMO_MACHINES = [
    {
        "machine_code": "CNC-101",
        "name": "Spindle Milling Unit A",
        "machine_type": "H",
        "location": "Bay 1 - Precision Machining",
        "cmapss_engine_id": 1,
        "maintenance_type": "Routine Calibration",
        "maintenance_notes": "Verified spindle alignment and coolant pressure.",
        "readings": [
            {"air": 297.8, "proc": 308.4, "rpm": 1590, "torque": 34.5, "wear": 10},
            {"air": 298.0, "proc": 308.5, "rpm": 1575, "torque": 35.8, "wear": 14},
            {"air": 298.1, "proc": 308.6, "rpm": 1560, "torque": 37.0, "wear": 18},
            {"air": 298.2, "proc": 308.7, "rpm": 1555, "torque": 38.2, "wear": 22},
            {"air": 298.1, "proc": 308.6, "rpm": 1551, "torque": 39.0, "wear": 25},
        ],
    },
    {
        "machine_code": "TURB-202",
        "name": "High-Speed Compressor B",
        "machine_type": "M",
        "location": "Bay 2 - Thermal Compression",
        "cmapss_engine_id": 5,
        "maintenance_type": "Coolant Filter Cleaning",
        "maintenance_notes": "Cleaned heat exchanger fins; slight thermal drift observed.",
        "readings": [
            {"air": 299.1, "proc": 309.5, "rpm": 1510, "torque": 41.0, "wear": 70},
            {"air": 299.8, "proc": 309.9, "rpm": 1480, "torque": 44.5, "wear": 85},
            {"air": 300.5, "proc": 310.2, "rpm": 1445, "torque": 47.2, "wear": 100},
            {"air": 301.2, "proc": 310.4, "rpm": 1410, "torque": 49.8, "wear": 115},
            {"air": 301.8, "proc": 310.5, "rpm": 1390, "torque": 51.5, "wear": 130},
        ],
    },
    {
        "machine_code": "LATHE-303",
        "name": "Heavy Turning Lathe C",
        "machine_type": "L",
        "location": "Bay 3 - Heavy Turning",
        "cmapss_engine_id": 24,
        "maintenance_type": "Bearing Lubrication",
        "maintenance_notes": "Lubricated main chuck bearing; monitor tool wear closely.",
        "readings": [
            {"air": 298.9, "proc": 309.1, "rpm": 1495, "torque": 43.0, "wear": 120},
            {"air": 299.6, "proc": 309.6, "rpm": 1465, "torque": 46.8, "wear": 142},
            {"air": 300.2, "proc": 310.0, "rpm": 1430, "torque": 49.9, "wear": 164},
            {"air": 300.8, "proc": 310.3, "rpm": 1405, "torque": 52.4, "wear": 182},
            {"air": 301.4, "proc": 310.7, "rpm": 1385, "torque": 54.5, "wear": 198},
        ],
    },
    {
        "machine_code": "PRESS-404",
        "name": "Hydraulic Forming Press D",
        "machine_type": "L",
        "location": "Bay 4 - Stamping Line",
        "cmapss_engine_id": 20,
        "maintenance_type": "Emergency Vibration Check",
        "maintenance_notes": "Severe torque spikes and advanced tool wear detected.",
        "readings": [
            {"air": 300.5, "proc": 310.2, "rpm": 1420, "torque": 52.0, "wear": 170},
            {"air": 301.4, "proc": 310.7, "rpm": 1390, "torque": 56.2, "wear": 185},
            {"air": 302.1, "proc": 311.0, "rpm": 1365, "torque": 59.8, "wear": 200},
            {"air": 302.7, "proc": 311.3, "rpm": 1340, "torque": 62.6, "wear": 212},
            {"air": 303.2, "proc": 311.5, "rpm": 1320, "torque": 65.4, "wear": 225},
        ],
    },
    {
        "machine_code": "DRILL-505",
        "name": "Multi-Axis Bore Drill E",
        "machine_type": "M",
        "location": "Bay 5 - Assembly Cell",
        "cmapss_engine_id": 34,
        "maintenance_type": "Thermal & Spindle Audit",
        "maintenance_notes": "High load operation with critical RUL progression.",
        "readings": [
            {"air": 299.5, "proc": 309.7, "rpm": 1460, "torque": 48.0, "wear": 160},
            {"air": 300.3, "proc": 310.2, "rpm": 1425, "torque": 53.0, "wear": 178},
            {"air": 301.1, "proc": 310.6, "rpm": 1395, "torque": 57.5, "wear": 194},
            {"air": 301.8, "proc": 310.9, "rpm": 1365, "torque": 61.2, "wear": 208},
            {"air": 302.5, "proc": 311.1, "rpm": 1345, "torque": 64.0, "wear": 220},
        ],
    },
]


class Command(BaseCommand):
    help = "Populate 5 demo machines, sensor trajectories, real ML/DL predictions, SHAP, and alerts."

    def handle(self, *args, **options):
        call_command("sync_model_versions", verbosity=0)

        demo_user, created_user = AppUser.objects.get_or_create(
            username="demo_engineer",
            defaults={
                "email": "demo@predictiq.local",
                "role": "engineer",
                "is_active": True,
            },
        )
        if created_user:
            demo_user.set_password("DemoUser123")
            demo_user.save()

        ml_mv = ModelVersion.objects.filter(task_type="ML_FAILURE", is_active=True).first()
        dl_mv = ModelVersion.objects.filter(task_type="DL_RUL", is_active=True).first()
        now = timezone.now()

        seeded_machines = 0
        for item in DEMO_MACHINES:
            machine, _ = Machine.objects.get_or_create(
                machine_code=item["machine_code"],
                defaults={
                    "name": item["name"],
                    "machine_type": item["machine_type"],
                    "location": item["location"],
                    "created_by": demo_user,
                },
            )

            # Skip if machine already has demo telemetry populated (idempotent)
            if machine.sensor_readings.count() >= 5:
                continue

            seeded_machines += 1
            last_sr = None
            last_payload = None
            total_points = len(item["readings"])

            for idx, r in enumerate(item["readings"]):
                recorded_at = now - timedelta(hours=(total_points - 1 - idx) * 2)
                last_sr = SensorReading.objects.create(
                    machine=machine,
                    product_type=item["machine_type"],
                    air_temperature_k=r["air"],
                    process_temperature_k=r["proc"],
                    rotational_speed_rpm=r["rpm"],
                    torque_nm=r["torque"],
                    tool_wear_min=r["wear"],
                    recorded_at=recorded_at,
                )
                last_payload = {
                    "product_type": item["machine_type"],
                    "air_temperature_k": r["air"],
                    "process_temperature_k": r["proc"],
                    "rotational_speed_rpm": r["rpm"],
                    "torque_nm": r["torque"],
                    "tool_wear_min": r["wear"],
                }

            # 1. Real Phase 1 ML Prediction + SHAP on final reading
            ml_res = predict_machine_failure(last_payload)
            shap_res = explain_ml_prediction(ml_res["canonical_input"])
            ml_pred = Prediction.objects.create(
                machine=machine,
                sensor_reading=last_sr,
                model_version=ml_mv,
                task_type="ML_FAILURE",
                predicted_failure=ml_res["predicted_failure"],
                failure_probability=ml_res["failure_probability"],
                health_status=ml_res["health_status"],
                input_payload=last_payload,
                created_by=demo_user,
            )
            PredictionExplanation.objects.create(
                prediction=ml_pred,
                explainer_type=shap_res["explainer_type"],
                base_value=shap_res["base_value"],
                contributions=shap_res["contributions"],
                limitations_note=shap_res["limitations_note"],
            )
            prob_pct = f"{ml_res['failure_probability'] * 100:.2f}%"
            evaluate_and_create_alert(
                machine=machine,
                prediction=ml_pred,
                source_task="ML_FAILURE",
                health_status=ml_res["health_status"],
                details=(
                    f"{ml_res['model_name']} v{ml_res['model_version']} flagged "
                    f"{ml_res['health_status']} failure risk (probability={prob_pct})."
                ),
            )

            # 2. Real Phase 2 DL RUL Prediction on real NASA FD001 engine sequence
            sample = load_sample_cmapss_sequence(item["cmapss_engine_id"])
            dl_res = predict_engine_rul_from_sequence(sample["sequence"], model_type="LSTM")
            dl_pred = Prediction.objects.create(
                machine=machine,
                model_version=dl_mv,
                task_type="DL_RUL",
                predicted_rul=dl_res["predicted_rul"],
                rul_unit=dl_res["rul_unit"],
                health_status=dl_res["health_status"],
                input_payload={
                    "sample_engine_id": item["cmapss_engine_id"],
                    "cycles_observed": dl_res["cycles_observed"],
                    "model_type": dl_res["model_name"],
                },
                created_by=demo_user,
            )
            evaluate_and_create_alert(
                machine=machine,
                prediction=dl_pred,
                source_task="DL_RUL",
                health_status=dl_res["health_status"],
                details=(
                    f"{dl_res['model_name']} ({dl_res['model_version']}) estimated "
                    f"RUL = {dl_res['predicted_rul']} {dl_res['rul_unit']}."
                ),
            )

            # Update machine status using worst severity between ML and DL
            worst_status = max(
                ml_res["health_status"],
                dl_res["health_status"],
                key=lambda s: SEVERITY_RANK.get(s, 0),
            )
            machine.last_failure_probability = ml_res["failure_probability"]
            machine.last_predicted_rul = dl_res["predicted_rul"]
            machine.status = worst_status
            machine.save(
                update_fields=[
                    "last_failure_probability",
                    "last_predicted_rul",
                    "status",
                    "updated_at",
                ]
            )

            MaintenanceRecord.objects.create(
                machine=machine,
                performed_by=demo_user,
                maintenance_type=item["maintenance_type"],
                notes=item["maintenance_notes"],
                performed_at=now - timedelta(hours=12),
            )

            self.stdout.write(
                f"Seeded {machine.machine_code}: status={machine.status}, "
                f"ML_prob={machine.last_failure_probability:.4f}, RUL={machine.last_predicted_rul} cyc"
            )

        self.stdout.write(
            self.style.SUCCESS(
                f"Demo seed complete (newly seeded={seeded_machines}). "
                f"Totals -> Users={AppUser.objects.count()}, Machines={Machine.objects.count()}, "
                f"Readings={SensorReading.objects.count()}, Predictions={Prediction.objects.count()}, "
                f"SHAP={PredictionExplanation.objects.count()}, Alerts={Alert.objects.count()}, "
                f"Maintenance={MaintenanceRecord.objects.count()}"
            )
        )
