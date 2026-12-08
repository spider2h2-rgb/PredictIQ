"""Views for Alert history, filtering, inspection start/resume, and resolution."""

from django.db import transaction
from django.shortcuts import get_object_or_404
from django.utils import timezone
from rest_framework import generics, status
from rest_framework.response import Response
from rest_framework.views import APIView

from accounts.permissions import IsAdminOrEngineer
from apps.alerts.models import Alert
from apps.alerts.serializers import AlertSerializer
from apps.alerts.service import get_alert_thresholds
from apps.machines.health import recalculate_machine_health
from apps.machines.models import MaintenanceRecord
from apps.machines.serializers import MaintenanceRecordSerializer


class AlertListView(generics.ListAPIView):
    """GET /api/v1/alerts/ — Filterable, paginated alert history."""

    serializer_class = AlertSerializer

    def get_queryset(self):
        qs = Alert.objects.select_related("machine", "resolved_by").prefetch_related(
            "maintenance_records"
        )
        machine_id = self.request.query_params.get("machine_id")
        severity = self.request.query_params.get("severity", "").strip().upper()
        is_resolved = self.request.query_params.get("is_resolved")
        data_source = self.request.query_params.get("data_source", "").strip().lower()
        include_demo = (
            self.request.query_params.get("include_demo", "").strip().lower()
            in {"1", "true", "yes"}
        )

        if machine_id:
            qs = qs.filter(machine_id=machine_id)
        elif not include_demo and data_source != "simulator":
            qs = qs.filter(machine__is_demo=False)

        if severity:
            qs = qs.filter(severity=severity)
        if data_source:
            qs = qs.filter(data_source=data_source)
        if is_resolved is not None and is_resolved != "":
            flag = is_resolved.lower() in {"1", "true", "yes"}
            qs = qs.filter(is_resolved=flag)
        return qs

    def list(self, request, *args, **kwargs):
        response = super().list(request, *args, **kwargs)
        if isinstance(response.data, dict):
            response.data["thresholds"] = get_alert_thresholds()
        return response


class AlertResolveView(APIView):
    """PATCH /api/v1/alerts/{id}/resolve/ — Explicitly resolve alert and recalculate health."""

    permission_classes = [IsAdminOrEngineer]

    def patch(self, request, pk: int):
        with transaction.atomic():
            alert = get_object_or_404(Alert.objects.select_for_update(), pk=pk)
            if not alert.is_resolved:
                alert.is_resolved = True
                alert.resolved_by = request.user
                alert.resolved_at = timezone.now()
                alert.save(update_fields=["is_resolved", "resolved_by", "resolved_at"])
            recalculate_machine_health(alert.machine_id)

        alert.refresh_from_db()
        return Response(AlertSerializer(alert).data, status=status.HTTP_200_OK)


class AlertStartInspectionView(APIView):
    """POST /api/v1/alerts/{id}/start-inspection/ — Start or resume linked maintenance inspection."""

    permission_classes = [IsAdminOrEngineer]

    def post(self, request, pk: int):
        with transaction.atomic():
            alert = get_object_or_404(
                Alert.objects.select_for_update().select_related("machine"), pk=pk
            )
            existing = (
                MaintenanceRecord.objects.filter(alert=alert, machine=alert.machine)
                .select_related("alert", "performed_by")
                .order_by("-created_at", "-id")
                .first()
            )
            if existing is not None:
                return Response(
                    {
                        "inspection": MaintenanceRecordSerializer(existing).data,
                        "resumed": True,
                    },
                    status=status.HTTP_200_OK,
                )

            if alert.is_resolved:
                return Response(
                    {"detail": "Cannot start a new inspection on an already resolved alert."},
                    status=status.HTTP_400_BAD_REQUEST,
                )

            inspection = MaintenanceRecord.objects.create(
                machine=alert.machine,
                alert=alert,
                performed_by=request.user,
                maintenance_type=f"Inspect: {alert.title}"[:80],
                notes="",
                outcome="PENDING",
                performed_at=timezone.now(),
            )
            return Response(
                {
                    "inspection": MaintenanceRecordSerializer(inspection).data,
                    "resumed": False,
                },
                status=status.HTTP_201_CREATED,
            )
