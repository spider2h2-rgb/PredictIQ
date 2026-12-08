"""Views for Machine CRUD, fleet summary, health detail, and alert-linked maintenance logs."""

from __future__ import annotations

from django.db.models import Count, Q
from django.shortcuts import get_object_or_404
from django.utils import timezone
from rest_framework import generics, status
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from accounts.permissions import IsAdminOrEngineer
from apps.alerts.models import Alert
from apps.alerts.serializers import AlertSerializer
from apps.machines.models import Machine, MaintenanceRecord
from apps.machines.serializers import MachineSerializer, MaintenanceRecordSerializer
from apps.predictions.models import Prediction
from services.recommendation_service import (
    generate_dl_recommendations,
    generate_ml_recommendations,
)


class MachineListCreateView(generics.ListCreateAPIView):
    """GET/POST /api/v1/machines/ — List, search, filter, and register production machines."""

    serializer_class = MachineSerializer
    permission_classes = [IsAdminOrEngineer]

    def get_queryset(self):
        qs = Machine.objects.select_related("created_by").all()
        include_demo = (
            self.request.query_params.get("include_demo", "").strip().lower()
            in {"1", "true", "yes"}
        )
        if not include_demo:
            qs = qs.filter(is_demo=False)

        search = self.request.query_params.get("search", "").strip()
        status_filter = self.request.query_params.get("status", "").strip().upper()
        machine_type = self.request.query_params.get("machine_type", "").strip().upper()

        if search:
            qs = qs.filter(
                Q(machine_code__icontains=search)
                | Q(name__icontains=search)
                | Q(location__icontains=search)
            )
        if status_filter:
            qs = qs.filter(status=status_filter)
        if machine_type:
            qs = qs.filter(machine_type=machine_type)
        return qs

    def perform_create(self, serializer):
        serializer.save(created_by=self.request.user)


class MachineDetailView(generics.RetrieveUpdateDestroyAPIView):
    """GET/PUT/PATCH/DELETE /api/v1/machines/{id}/ — Retrieve, update, or delete a machine."""

    queryset = Machine.objects.select_related("created_by").all()
    serializer_class = MachineSerializer
    permission_classes = [IsAdminOrEngineer]


class MachineSummaryView(APIView):
    """GET /api/v1/machines/summary/ — Production fleet health status distribution."""

    permission_classes = [IsAuthenticated]

    def get(self, request):
        counts = Machine.objects.filter(is_demo=False).aggregate(
            total=Count("id"),
            healthy=Count("id", filter=Q(status="HEALTHY")),
            warning=Count("id", filter=Q(status="WARNING")),
            critical=Count("id", filter=Q(status="CRITICAL")),
            offline=Count("id", filter=Q(status="OFFLINE")),
        )
        return Response(counts)


class MachineHealthView(APIView):
    """GET /api/v1/machines/{id}/health/ — Combined ML failure, DL RUL, alerts, maintenance."""

    permission_classes = [IsAuthenticated]

    def get(self, request, pk: int):
        machine = get_object_or_404(Machine, pk=pk)
        latest_ml = (
            Prediction.objects.filter(machine=machine, task_type="ML_FAILURE")
            .select_related("model_version", "explanation")
            .order_by("-created_at", "-id")
            .first()
        )
        latest_dl = (
            Prediction.objects.filter(machine=machine, task_type="DL_RUL")
            .select_related("model_version")
            .order_by("-created_at", "-id")
            .first()
        )
        unresolved_alerts_qs = (
            Alert.objects.filter(machine=machine, is_resolved=False)
            .select_related("machine", "resolved_by")
            .prefetch_related("maintenance_records")
        )
        unresolved_alerts = AlertSerializer(unresolved_alerts_qs, many=True).data
        recent_maintenance = MaintenanceRecordSerializer(
            machine.maintenance_records.select_related("alert", "performed_by").all()[:10],
            many=True,
        ).data

        recommendations: list[dict[str, str]] = []
        if latest_ml is not None:
            contribs = (
                latest_ml.explanation.contributions
                if hasattr(latest_ml, "explanation") and latest_ml.explanation
                else []
            )
            recommendations.extend(
                generate_ml_recommendations(
                    latest_ml.input_payload,
                    contribs,
                    latest_ml.health_status,
                    latest_ml.failure_probability,
                )
            )
        if latest_dl is not None and latest_dl.predicted_rul is not None:
            recommendations.extend(
                generate_dl_recommendations(
                    latest_dl.predicted_rul,
                    latest_dl.health_status,
                    latest_dl.model_version.model_name if latest_dl.model_version else "LSTM",
                )
            )

        return Response(
            {
                "machine": MachineSerializer(machine).data,
                "latest_ml_prediction": {
                    "id": latest_ml.id,
                    "predicted_failure": latest_ml.predicted_failure,
                    "failure_probability": latest_ml.failure_probability,
                    "health_status": latest_ml.health_status,
                    "model_name": latest_ml.model_version.model_name if latest_ml.model_version else "",
                    "model_version": latest_ml.model_version.version if latest_ml.model_version else "",
                    "data_source": latest_ml.data_source,
                    "created_at": latest_ml.created_at,
                }
                if latest_ml
                else None,
                "latest_dl_prediction": {
                    "id": latest_dl.id,
                    "predicted_rul": latest_dl.predicted_rul,
                    "rul_unit": latest_dl.rul_unit,
                    "health_status": latest_dl.health_status,
                    "model_name": latest_dl.model_version.model_name if latest_dl.model_version else "",
                    "model_version": latest_dl.model_version.version if latest_dl.model_version else "",
                    "data_source": latest_dl.data_source,
                    "created_at": latest_dl.created_at,
                }
                if latest_dl
                else None,
                "unresolved_alerts_count": len(unresolved_alerts),
                "unresolved_alerts": unresolved_alerts,
                "recent_maintenance": recent_maintenance,
                "recommendations": recommendations,
            }
        )


class MachineMaintenanceListCreateView(generics.ListCreateAPIView):
    """GET/POST /api/v1/machines/{id}/maintenance/ — View or log maintenance & inspections."""

    serializer_class = MaintenanceRecordSerializer
    permission_classes = [IsAdminOrEngineer]

    def _get_machine(self) -> Machine:
        return get_object_or_404(Machine, pk=self.kwargs["pk"])

    def get_serializer_context(self):
        ctx = super().get_serializer_context()
        if hasattr(self, "kwargs") and "pk" in self.kwargs:
            ctx["machine"] = self._get_machine()
        return ctx

    def get_queryset(self):
        machine = self._get_machine()
        return MaintenanceRecord.objects.filter(machine=machine).select_related(
            "alert", "performed_by"
        )

    def create(self, request, *args, **kwargs):
        machine = self._get_machine()
        serializer = self.get_serializer(
            data=request.data, context={"request": request, "machine": machine}
        )
        serializer.is_valid(raise_exception=True)
        outcome = serializer.validated_data.get("outcome", "PENDING")
        completed_at = timezone.now() if outcome != "PENDING" else None
        serializer.save(machine=machine, performed_by=request.user, completed_at=completed_at)
        return Response(serializer.data, status=status.HTTP_201_CREATED)


class MachineMaintenanceDetailView(APIView):
    """GET/PATCH /api/v1/machines/{id}/maintenance/{record_id}/ — Complete or update inspection."""

    permission_classes = [IsAdminOrEngineer]

    def _get_record(self, pk: int, record_id: int) -> MaintenanceRecord:
        return get_object_or_404(
            MaintenanceRecord.objects.select_related("machine", "alert", "performed_by"),
            pk=record_id,
            machine_id=pk,
        )

    def get(self, request, pk: int, record_id: int):
        record = self._get_record(pk, record_id)
        return Response(MaintenanceRecordSerializer(record).data)

    def patch(self, request, pk: int, record_id: int):
        record = self._get_record(pk, record_id)
        serializer = MaintenanceRecordSerializer(
            record,
            data=request.data,
            partial=True,
            context={"request": request, "machine": record.machine},
        )
        serializer.is_valid(raise_exception=True)

        extra_kwargs = {"performed_by": request.user}
        if "outcome" in serializer.validated_data:
            new_outcome = serializer.validated_data["outcome"]
            extra_kwargs["completed_at"] = None if new_outcome == "PENDING" else timezone.now()

        serializer.save(**extra_kwargs)
        return Response(serializer.data, status=status.HTTP_200_OK)
