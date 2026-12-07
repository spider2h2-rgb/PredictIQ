"""Views for SensorReading ingestion and filtered/paginated history."""

from django.utils.dateparse import parse_date, parse_datetime
from rest_framework import generics

from accounts.permissions import IsAdminOrEngineer
from apps.sensors.models import SensorReading
from apps.sensors.serializers import SensorReadingSerializer


class SensorReadingCreateView(generics.CreateAPIView):
    """POST /api/v1/sensors/readings/ — Ingest and validate a sensor reading."""

    queryset = SensorReading.objects.all()
    serializer_class = SensorReadingSerializer
    permission_classes = [IsAdminOrEngineer]


class SensorHistoryListView(generics.ListAPIView):
    """GET /api/v1/sensors/history/ — Paginated sensor history with machine/date filters."""

    serializer_class = SensorReadingSerializer

    def get_queryset(self):
        qs = SensorReading.objects.select_related("machine").all()
        machine_id = self.request.query_params.get("machine_id")
        start_date = self.request.query_params.get("start_date")
        end_date = self.request.query_params.get("end_date")

        if machine_id:
            qs = qs.filter(machine_id=machine_id)
        if start_date:
            parsed = parse_datetime(start_date) or parse_date(start_date)
            if parsed is not None:
                qs = qs.filter(recorded_at__gte=parsed)
        if end_date:
            parsed = parse_datetime(end_date) or parse_date(end_date)
            if parsed is not None:
                qs = qs.filter(recorded_at__lte=parsed)
        return qs
