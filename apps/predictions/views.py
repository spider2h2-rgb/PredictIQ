"""Views for ML Failure, DL RUL, Previews, Batch CSV, Live Simulation, Reports & Dashboard."""

from __future__ import annotations

import csv
import io
import random
from pathlib import Path
from typing import Any

from django.conf import settings
from django.db import transaction
from django.db.models import Count, Q
from django.http import HttpResponse
from django.shortcuts import get_object_or_404
from rest_framework import generics, status
from rest_framework.parsers import FormParser, JSONParser, MultiPartParser
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from accounts.permissions import IsAdminOrEngineer
from apps.alerts.models import Alert
from apps.alerts.serializers import AlertSerializer
from apps.alerts.service import evaluate_and_create_alert
from apps.machines.health import get_or_create_simulator_machine, recalculate_machine_health
from apps.machines.models import Machine
from apps.machines.serializers import MachineSerializer
from apps.model_management.models import ModelVersion
from apps.predictions.models import Prediction, PredictionExplanation
from apps.predictions.serializers import (
    FailurePredictionRequestSerializer,
    PredictionExplanationSerializer,
    PredictionSerializer,
    RulPredictionRequestSerializer,
    RulPreviewRequestSerializer,
    SimulateTickRequestSerializer,
)
from apps.sensors.models import SensorReading
from apps.sensors.serializers import SensorReadingSerializer
from services.dl_service import load_sample_cmapss_sequence, predict_engine_rul_from_sequence
from services.ml_service import predict_machine_failure
from services.recommendation_service import (
    generate_dl_recommendations,
    generate_ml_recommendations,
)
from services.report_service import build_health_csv, build_health_pdf
from services.shap_service import explain_ml_prediction, get_global_shap_summary


def _get_or_register_model_version(task_type: str, model_name: str, version: str) -> ModelVersion:
    """Resolve an active ModelVersion record matching the loaded inference model."""
    obj, _ = ModelVersion.objects.get_or_create(
        task_type=task_type,
        version=version,
        defaults={
            "model_name": model_name,
            "artifact_path": "",
            "metrics_json": {},
            "is_active": True,
        },
    )
    return obj


def _run_ml_prediction_pipeline(
    machine: Machine,
    payload: dict[str, Any],
    user,
    save_reading: bool = True,
    data_source: str = "production",
) -> dict[str, Any]:
    """Execute ML failure inference, SHAP attribution, DB persistence, alerts & health sync."""
    ml_result = predict_machine_failure(payload)
    shap_result = explain_ml_prediction(ml_result["canonical_input"])
    recommendations = generate_ml_recommendations(
        payload,
        shap_result["contributions"],
        ml_result["health_status"],
        ml_result["failure_probability"],
    )

    with transaction.atomic():
        sensor_reading = None
        if save_reading:
            sensor_reading = SensorReading.objects.create(
                machine=machine,
                product_type=payload["product_type"],
                air_temperature_k=payload["air_temperature_k"],
                process_temperature_k=payload["process_temperature_k"],
                rotational_speed_rpm=payload["rotational_speed_rpm"],
                torque_nm=payload["torque_nm"],
                tool_wear_min=payload["tool_wear_min"],
                data_source=data_source,
            )

        mv = _get_or_register_model_version(
            "ML_FAILURE", ml_result["model_name"], ml_result["model_version"]
        )
        prediction = Prediction.objects.create(
            machine=machine,
            sensor_reading=sensor_reading,
            model_version=mv,
            task_type="ML_FAILURE",
            predicted_failure=ml_result["predicted_failure"],
            failure_probability=ml_result["failure_probability"],
            health_status=ml_result["health_status"],
            data_source=data_source,
            input_payload=payload,
            created_by=user,
        )

        explanation = PredictionExplanation.objects.create(
            prediction=prediction,
            explainer_type=shap_result["explainer_type"],
            base_value=shap_result["base_value"],
            contributions=shap_result["contributions"],
            limitations_note=shap_result["limitations_note"],
        )

        prob_pct = (
            f"{ml_result['failure_probability'] * 100:.2f}%"
            if ml_result["failure_probability"] is not None
            else "N/A"
        )
        alert = evaluate_and_create_alert(
            machine=machine,
            prediction=prediction,
            source_task="ML_FAILURE",
            health_status=ml_result["health_status"],
            details=(
                f"{ml_result['model_name']} v{ml_result['model_version']} flagged "
                f"{ml_result['health_status']} failure risk (probability={prob_pct})."
            ),
            data_source=data_source,
        )
        refreshed_machine = recalculate_machine_health(machine.id)

    return {
        "sensor_reading": SensorReadingSerializer(sensor_reading).data if sensor_reading else None,
        "prediction": PredictionSerializer(prediction).data,
        "explanation": PredictionExplanationSerializer(explanation).data,
        "alert": AlertSerializer(alert).data if alert else None,
        "machine": MachineSerializer(refreshed_machine).data,
        "recommendations": recommendations,
    }


class FailurePredictionView(APIView):
    """POST /api/v1/predictions/failure/ — Predict AI4I machine failure + local SHAP."""

    permission_classes = [IsAdminOrEngineer]

    def post(self, request):
        serializer = FailurePredictionRequestSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data

        machine = get_object_or_404(Machine, pk=data["machine_id"])
        product_type = data.get("product_type") or machine.machine_type
        payload = {
            "product_type": product_type,
            "air_temperature_k": data["air_temperature_k"],
            "process_temperature_k": data["process_temperature_k"],
            "rotational_speed_rpm": data["rotational_speed_rpm"],
            "torque_nm": data["torque_nm"],
            "tool_wear_min": data["tool_wear_min"],
        }
        data_source = "simulator" if machine.is_demo else "production"

        try:
            result = _run_ml_prediction_pipeline(
                machine=machine,
                payload=payload,
                user=request.user,
                save_reading=data.get("save_reading", True),
                data_source=data_source,
            )
        except (TypeError, ValueError) as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)

        return Response(
            {
                "prediction": result["prediction"],
                "explanation": result["explanation"],
                "alert": result["alert"],
                "machine": result["machine"],
                "recommendations": result["recommendations"],
            },
            status=status.HTTP_201_CREATED,
        )


class SimulateTelemetryTickView(APIView):
    """POST /api/v1/predictions/simulate-tick/ — Simulate 1 isolated demo telemetry tick."""

    permission_classes = [IsAdminOrEngineer]

    def post(self, request):
        serializer = SimulateTickRequestSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data

        machine_id = data.get("machine_id")
        if machine_id is not None:
            machine = get_object_or_404(Machine, pk=machine_id)
            if not machine.is_demo:
                return Response(
                    {
                        "detail": (
                            "Simulator ticks can only write to the dedicated PREDICTIQ-DEMO "
                            "machine and must not modify production assets."
                        )
                    },
                    status=status.HTTP_400_BAD_REQUEST,
                )
        else:
            machine = get_or_create_simulator_machine(created_by=request.user)

        mode = data.get("mode", "mixed")
        is_stress = mode == "stress" or (mode == "mixed" and random.random() < 0.30)

        if is_stress:
            air_t = round(random.uniform(301.5, 304.2), 1)
            proc_t = round(air_t + random.uniform(7.4, 8.8), 1)
            rpm = random.randint(1280, 1410)
            torque = round(random.uniform(57.0, 68.5), 1)
            wear = random.randint(202, 245)
        else:
            air_t = round(random.uniform(297.0, 300.5), 1)
            proc_t = round(air_t + random.uniform(9.0, 11.2), 1)
            rpm = random.randint(1450, 1780)
            torque = round(random.uniform(32.0, 46.0), 1)
            wear = random.randint(15, 135)

        payload = {
            "product_type": machine.machine_type,
            "air_temperature_k": air_t,
            "process_temperature_k": proc_t,
            "rotational_speed_rpm": rpm,
            "torque_nm": torque,
            "tool_wear_min": wear,
        }
        result = _run_ml_prediction_pipeline(
            machine=machine,
            payload=payload,
            user=request.user,
            save_reading=True,
            data_source="simulator",
        )
        return Response(result, status=status.HTTP_201_CREATED)


def _parse_optional_actual_failure(raw: dict[str, Any]) -> int | None:
    """Parse an optional ground-truth failure label (0/1) for test accuracy evaluation."""
    cleaned = {str(k).strip(): v for k, v in raw.items() if k is not None}
    for key in ("actual_failure", "Machine failure", "machine_failure", "target", "label", "actual"):
        if key in cleaned and str(cleaned[key]).strip() != "":
            val = str(cleaned[key]).strip().lower()
            if val in {"0", "0.0", "false", "healthy", "normal", "no"}:
                return 0
            if val in {"1", "1.0", "true", "failure", "fault", "yes"}:
                return 1
            raise ValueError(
                f"Invalid {key} '{cleaned[key]}'; expected 0 or 1 (healthy/failure)."
            )
    return None


def _normalize_batch_row(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize and strictly validate either AI4I or snake_case CSV/JSON rows."""
    cleaned = {str(k).strip(): v for k, v in raw.items() if k is not None}

    def pick_required(field_label: str, *keys: str):
        for k in keys:
            if k in cleaned and str(cleaned[k]).strip() != "":
                return cleaned[k]
        raise ValueError(f"Missing or blank required field: {field_label}.")

    raw_type = pick_required("product_type (L, M, or H)", "product_type", "Type", "type")
    product_type = str(raw_type).strip().upper()
    if product_type not in {"L", "M", "H"}:
        raise ValueError(f"Invalid product_type '{product_type}'; must be L, M, or H.")

    return {
        "product_type": product_type,
        "air_temperature_k": float(
            pick_required("air_temperature_k", "air_temperature_k", "Air temperature [K]", "air_temp")
        ),
        "process_temperature_k": float(
            pick_required(
                "process_temperature_k",
                "process_temperature_k",
                "Process temperature [K]",
                "process_temp",
            )
        ),
        "rotational_speed_rpm": int(
            float(
                pick_required(
                    "rotational_speed_rpm",
                    "rotational_speed_rpm",
                    "Rotational speed [rpm]",
                    "rpm",
                )
            )
        ),
        "torque_nm": float(pick_required("torque_nm", "torque_nm", "Torque [Nm]", "torque")),
        "tool_wear_min": int(
            float(pick_required("tool_wear_min", "tool_wear_min", "Tool wear [min]", "tool_wear"))
        ),
    }


class BatchFailurePredictionView(APIView):
    """POST /api/v1/predictions/failure/batch/ — Bulk CSV or JSON failure prediction."""

    permission_classes = [IsAdminOrEngineer]
    parser_classes = [MultiPartParser, FormParser, JSONParser]

    MAX_ROWS = 200

    def post(self, request):
        raw_rows: list[dict[str, Any]] = []
        uploaded = request.FILES.get("file")

        if uploaded is not None:
            try:
                decoded = uploaded.read().decode("utf-8-sig")
            except UnicodeDecodeError:
                return Response(
                    {"detail": "Uploaded CSV must be UTF-8 encoded."},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            reader = csv.DictReader(io.StringIO(decoded))
            if not reader.fieldnames:
                return Response(
                    {"detail": "Uploaded CSV has no header row."},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            raw_rows = list(reader)
        elif isinstance(request.data.get("rows"), list):
            raw_rows = list(request.data["rows"])
        else:
            return Response(
                {"detail": "Upload a CSV 'file' or provide a JSON 'rows' list."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        if not raw_rows:
            return Response(
                {"detail": "No data rows found in batch payload."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        if len(raw_rows) > self.MAX_ROWS:
            return Response(
                {"detail": f"Batch size exceeds limit of {self.MAX_ROWS} rows."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        results: list[dict[str, Any]] = []
        critical_count = 0
        warning_count = 0
        healthy_count = 0
        error_rows = 0
        tp = 0
        tn = 0
        fp = 0
        fn = 0
        model_name = ""
        model_version = ""

        for idx, raw in enumerate(raw_rows, start=1):
            try:
                payload = _normalize_batch_row(raw)
                actual_failure = _parse_optional_actual_failure(raw)
                ml_res = predict_machine_failure(payload)
                model_name = ml_res["model_name"]
                model_version = ml_res["model_version"]
                recs = generate_ml_recommendations(
                    payload,
                    [],
                    ml_res["health_status"],
                    ml_res["failure_probability"],
                )
                hs = ml_res["health_status"]
                if hs == "CRITICAL":
                    critical_count += 1
                elif hs == "WARNING":
                    warning_count += 1
                else:
                    healthy_count += 1

                pred_val = 1 if ml_res["predicted_failure"] else 0
                is_correct: bool | None = None
                if actual_failure is not None:
                    is_correct = pred_val == actual_failure
                    if pred_val == 1 and actual_failure == 1:
                        tp += 1
                    elif pred_val == 0 and actual_failure == 0:
                        tn += 1
                    elif pred_val == 1 and actual_failure == 0:
                        fp += 1
                    else:
                        fn += 1

                results.append(
                    {
                        "row_number": idx,
                        **payload,
                        "predicted_failure": ml_res["predicted_failure"],
                        "failure_probability": ml_res["failure_probability"],
                        "actual_failure": actual_failure,
                        "is_correct": is_correct,
                        "health_status": hs,
                        "recommendation": recs[0]["title"] if recs else "",
                        "error": None,
                    }
                )
            except (KeyError, TypeError, ValueError) as exc:
                error_rows += 1
                results.append(
                    {
                        "row_number": idx,
                        "product_type": str(raw.get("product_type") or raw.get("Type") or "").strip(),
                        "predicted_failure": None,
                        "failure_probability": None,
                        "actual_failure": None,
                        "is_correct": None,
                        "health_status": "ERROR",
                        "recommendation": "",
                        "error": str(exc),
                    }
                )

        processed_rows = len(raw_rows) - error_rows
        evaluated_rows = tp + tn + fp + fn
        evaluation: dict[str, Any] | None = None
        accuracy_pct: float | None = None
        if evaluated_rows > 0:
            correct = tp + tn
            accuracy = round(correct / evaluated_rows, 4)
            accuracy_pct = round((correct / evaluated_rows) * 100.0, 2)
            precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
            recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
            f1_score = (
                round((2 * precision * recall) / (precision + recall), 4)
                if (precision is not None and recall is not None and (precision + recall) > 0)
                else None
            )
            evaluation = {
                "evaluated_rows": evaluated_rows,
                "correct_predictions": correct,
                "incorrect_predictions": evaluated_rows - correct,
                "accuracy": accuracy,
                "accuracy_pct": accuracy_pct,
                "precision": precision,
                "recall": recall,
                "f1_score": f1_score,
                "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
            }

        return Response(
            {
                "summary": {
                    "total_rows": len(raw_rows),
                    "processed_rows": processed_rows,
                    "success_count": processed_rows,
                    "error_rows": error_rows,
                    "critical_count": critical_count,
                    "warning_count": warning_count,
                    "healthy_count": healthy_count,
                    "evaluated_rows": evaluated_rows,
                    "accuracy_pct": accuracy_pct,
                    "model_name": model_name,
                    "model_version": model_version,
                },
                "evaluation": evaluation,
                "results": results,
            },
            status=status.HTTP_200_OK,
        )


class BatchSampleCsvView(APIView):
    """GET /api/v1/predictions/failure/batch-sample/ — Download labeled demo CSV for bulk testing."""

    permission_classes = [IsAuthenticated]

    def get(self, request):
        sample_path = Path(settings.BASE_DIR) / "data" / "samples" / "demo_test_dataset.csv"
        if sample_path.exists():
            content = sample_path.read_text(encoding="utf-8")
        else:
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow(
                [
                    "product_type",
                    "air_temperature_k",
                    "process_temperature_k",
                    "rotational_speed_rpm",
                    "torque_nm",
                    "tool_wear_min",
                    "actual_failure",
                ]
            )
            writer.writerows(
                [
                    ["L", 298.1, 309.0, 1557, 36.0, 56, 0],
                    ["M", 297.7, 308.5, 1559, 35.2, 127, 0],
                    ["L", 298.9, 310.2, 2737, 8.8, 142, 1],
                    ["H", 302.3, 310.9, 1366, 48.4, 130, 1],
                ]
            )
            content = buf.getvalue()
        resp = HttpResponse(content, content_type="text/csv; charset=utf-8")
        resp["Content-Disposition"] = 'attachment; filename="predictiq_demo_test_dataset.csv"'
        return resp


class HealthReportExportView(APIView):
    """GET /api/v1/predictions/reports/export/ — Export Plant/Machine Health Report (PDF/CSV)."""

    permission_classes = [IsAuthenticated]

    def get(self, request):
        export_format = request.query_params.get("export_format", "pdf").strip().lower()
        raw_machine_id = request.query_params.get("machine_id")
        machine_id: int | None = None

        if raw_machine_id:
            try:
                machine_id = int(raw_machine_id)
            except ValueError:
                return Response(
                    {"detail": "machine_id must be an integer."},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            get_object_or_404(Machine, pk=machine_id)

        suffix = f"_machine_{machine_id}" if machine_id is not None else "_fleet"
        if export_format == "csv":
            csv_text = build_health_csv(machine_id=machine_id)
            resp = HttpResponse(csv_text, content_type="text/csv; charset=utf-8")
            resp["Content-Disposition"] = f'attachment; filename="predictiq_health_report{suffix}.csv"'
            return resp

        if export_format == "pdf":
            pdf_bytes = build_health_pdf(machine_id=machine_id)
            resp = HttpResponse(pdf_bytes, content_type="application/pdf")
            resp["Content-Disposition"] = f'attachment; filename="predictiq_health_report{suffix}.pdf"'
            return resp

        return Response(
            {"detail": "Unsupported export_format. Choose 'pdf' or 'csv'."},
            status=status.HTTP_400_BAD_REQUEST,
        )


class RulPredictionView(APIView):
    """POST /api/v1/predictions/rul/ — Predict & persist RUL for a registered machine."""

    permission_classes = [IsAdminOrEngineer]

    def post(self, request):
        serializer = RulPredictionRequestSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data

        machine = get_object_or_404(Machine, pk=data["machine_id"])
        sample_engine_id = data.get("sample_engine_id")
        model_type = data.get("model_type")

        try:
            if sample_engine_id is not None:
                sample_info = load_sample_cmapss_sequence(int(sample_engine_id))
                sequence = sample_info["sequence"]
            else:
                sequence = data["sequence"]

            dl_result = predict_engine_rul_from_sequence(sequence, model_type=model_type)
        except (TypeError, ValueError) as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)

        recommendations = generate_dl_recommendations(
            dl_result["predicted_rul"],
            dl_result["health_status"],
            dl_result["model_name"],
        )
        data_source = "simulator" if machine.is_demo else "production"

        with transaction.atomic():
            mv = _get_or_register_model_version(
                "DL_RUL", dl_result["model_name"], dl_result["model_version"]
            )
            prediction = Prediction.objects.create(
                machine=machine,
                model_version=mv,
                task_type="DL_RUL",
                predicted_rul=dl_result["predicted_rul"],
                rul_unit=dl_result["rul_unit"],
                health_status=dl_result["health_status"],
                data_source=data_source,
                input_payload={
                    "sample_engine_id": sample_engine_id,
                    "cycles_observed": dl_result["cycles_observed"],
                    "model_type": dl_result["model_name"],
                },
                created_by=request.user,
            )

            alert = evaluate_and_create_alert(
                machine=machine,
                prediction=prediction,
                source_task="DL_RUL",
                health_status=dl_result["health_status"],
                details=(
                    f"{dl_result['model_name']} ({dl_result['model_version']}) estimated "
                    f"RUL = {dl_result['predicted_rul']} {dl_result['rul_unit']}."
                ),
                data_source=data_source,
            )
            refreshed_machine = recalculate_machine_health(machine.id)

        return Response(
            {
                "prediction": PredictionSerializer(prediction).data,
                "alert": AlertSerializer(alert).data if alert else None,
                "machine": MachineSerializer(refreshed_machine).data,
                "recommendations": recommendations,
            },
            status=status.HTTP_201_CREATED,
        )


class RulSamplePreviewView(APIView):
    """POST /api/v1/predictions/rul/preview/ — Zero-DB preview for NASA FD001 sample engines."""

    permission_classes = [IsAuthenticated]

    def post(self, request):
        serializer = RulPreviewRequestSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data
        engine_id = int(data["engine_id"])
        model_type = data.get("model_type", "LSTM")

        try:
            sample_info = load_sample_cmapss_sequence(engine_id=engine_id)
            dl_result = predict_engine_rul_from_sequence(
                sample_info["sequence"], model_type=model_type
            )
        except (TypeError, ValueError) as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)

        predicted_rul = round(float(dl_result["predicted_rul"]), 2)
        actual_rul = round(float(sample_info["actual_rul_reference"]), 2)
        absolute_error = round(abs(predicted_rul - actual_rul), 2)

        return Response(
            {
                "mode": "nasa_sample_preview",
                "saved": False,
                "engine_id": engine_id,
                "cycles_observed": dl_result["cycles_observed"],
                "model_name": dl_result["model_name"],
                "model_version": dl_result["model_version"],
                "predicted_rul": predicted_rul,
                "actual_rul_reference": actual_rul,
                "absolute_error": absolute_error,
                "rul_unit": "cycles",
                "health_status": dl_result["health_status"],
                "recommendations": generate_dl_recommendations(
                    predicted_rul,
                    dl_result["health_status"],
                    dl_result["model_name"],
                ),
            },
            status=status.HTTP_200_OK,
        )


class PredictionHistoryListView(generics.ListAPIView):
    """GET /api/v1/predictions/history/ — Filterable, paginated prediction history."""

    serializer_class = PredictionSerializer

    def get_queryset(self):
        qs = Prediction.objects.select_related("machine", "model_version", "explanation").all()
        machine_id = self.request.query_params.get("machine_id")
        task_type = self.request.query_params.get("task_type", "").strip().upper()
        data_source = self.request.query_params.get("data_source", "").strip().lower()
        include_demo = (
            self.request.query_params.get("include_demo", "").strip().lower()
            in {"1", "true", "yes"}
        )

        if machine_id:
            qs = qs.filter(machine_id=machine_id)
        elif not include_demo and data_source != "simulator":
            qs = qs.filter(machine__is_demo=False)

        if task_type:
            qs = qs.filter(task_type=task_type)
        if data_source:
            qs = qs.filter(data_source=data_source)
        return qs


class PredictionExplanationsView(APIView):
    """GET /api/v1/predictions/explanations/ — Global SHAP + recent local explanations."""

    permission_classes = [IsAuthenticated]

    def get(self, request):
        global_shap = get_global_shap_summary()
        qs = PredictionExplanation.objects.select_related("prediction", "prediction__machine").all()
        machine_id = request.query_params.get("machine_id")
        include_demo = (
            request.query_params.get("include_demo", "").strip().lower()
            in {"1", "true", "yes"}
        )
        if machine_id:
            qs = qs.filter(prediction__machine_id=machine_id)
        elif not include_demo:
            qs = qs.filter(prediction__machine__is_demo=False)
        local_list = PredictionExplanationSerializer(qs[:25], many=True).data
        return Response(
            {
                "global_shap": global_shap,
                "local_explanations": local_list,
            }
        )


class PredictionExplanationDetailView(APIView):
    """GET /api/v1/predictions/explanations/{prediction_id}/ — Local SHAP for one prediction."""

    permission_classes = [IsAuthenticated]

    def get(self, request, prediction_id: int):
        explanation = get_object_or_404(
            PredictionExplanation.objects.select_related("prediction", "prediction__machine"),
            prediction_id=prediction_id,
        )
        return Response(PredictionExplanationSerializer(explanation).data)


class CmapssSampleSequenceView(APIView):
    """GET /api/v1/predictions/cmapss-sample/{engine_id}/ — Real FD001 test engine cycles."""

    permission_classes = [IsAuthenticated]

    def get(self, request, engine_id: int):
        try:
            sample = load_sample_cmapss_sequence(engine_id=engine_id)
        except ValueError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        return Response(sample)


class DashboardOverviewView(APIView):
    """GET /api/v1/predictions/dashboard/ — Production-only live data for main dashboard."""

    permission_classes = [IsAuthenticated]

    def get(self, request):
        prod_machines = Machine.objects.filter(is_demo=False)
        machine_summary = prod_machines.aggregate(
            total=Count("id"),
            healthy=Count("id", filter=Q(status="HEALTHY")),
            warning=Count("id", filter=Q(status="WARNING")),
            critical=Count("id", filter=Q(status="CRITICAL")),
            offline=Count("id", filter=Q(status="OFFLINE")),
        )
        machines = MachineSerializer(prod_machines[:10], many=True).data
        recent_predictions = PredictionSerializer(
            Prediction.objects.filter(machine__is_demo=False)
            .select_related("machine", "model_version")[:8],
            many=True,
        ).data
        recent_alerts = AlertSerializer(
            Alert.objects.filter(machine__is_demo=False)
            .select_related("machine", "resolved_by")
            .prefetch_related("maintenance_records")[:8],
            many=True,
        ).data
        recent_sensors = SensorReadingSerializer(
            SensorReading.objects.filter(machine__is_demo=False).select_related("machine")[:20],
            many=True,
        ).data
        unresolved_alerts_count = Alert.objects.filter(
            machine__is_demo=False, is_resolved=False
        ).count()

        return Response(
            {
                "machine_summary": machine_summary,
                "unresolved_alerts_count": unresolved_alerts_count,
                "machines": machines,
                "recent_predictions": recent_predictions,
                "recent_alerts": recent_alerts,
                "recent_sensors": recent_sensors,
            }
        )
