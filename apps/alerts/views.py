"""Views for Alert history, filtering, and resolution."""

from django.shortcuts import get_object_or_404
from django.utils import timezone
from rest_framework import generics, status
from rest_framework.response import Response
from rest_framework.views import APIView

from accounts.permissions import IsAdminOrEngineer
from apps.alerts.models import Alert
from apps.alerts.serializers import AlertSerializer
from apps.alerts.service import get_alert_thresholds


class AlertListView(generics.ListAPIView):
    """GET /api/v1/alerts/ — Filterable, paginated alert history."""

    serializer_class = AlertSerializer

    def get_queryset(self):
        qs = Alert.objects.select_related("machine", "resolved_by").all()
        machine_id = self.request.query_params.get("machine_id")
        severity = self.request.query_params.get("severity", "").strip().upper()
        is_resolved = self.request.query_params.get("is_resolved")

        if machine_id:
            qs = qs.filter(machine_id=machine_id)
        if severity:
            qs = qs.filter(severity=severity)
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
    """PATCH /api/v1/alerts/{id}/resolve/ — Mark an unresolved alert as resolved."""

    permission_classes = [IsAdminOrEngineer]

    def patch(self, request, pk: int):
        alert = get_object_or_404(Alert, pk=pk)
        if not alert.is_resolved:
            alert.is_resolved = True
            alert.resolved_by = request.user
            alert.resolved_at = timezone.now()
            alert.save(update_fields=["is_resolved", "resolved_by", "resolved_at"])
        return Response(AlertSerializer(alert).data, status=status.HTTP_200_OK)
