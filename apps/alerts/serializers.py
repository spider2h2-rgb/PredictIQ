"""Serializers for Alert listing, inspections, and resolution."""

from rest_framework import serializers

from apps.alerts.models import Alert


class AlertSerializer(serializers.ModelSerializer):
    """Serializer for Alert objects with machine metadata and linked inspection status."""

    machine_code = serializers.CharField(source="machine.machine_code", read_only=True)
    machine_name = serializers.CharField(source="machine.name", read_only=True)
    is_demo_machine = serializers.BooleanField(source="machine.is_demo", read_only=True)
    resolved_by_username = serializers.CharField(
        source="resolved_by.username", read_only=True, default=None
    )
    active_inspection_id = serializers.SerializerMethodField()
    inspection_outcome = serializers.SerializerMethodField()
    inspection_outcome_display = serializers.SerializerMethodField()

    class Meta:
        model = Alert
        fields = (
            "id",
            "machine",
            "machine_code",
            "machine_name",
            "is_demo_machine",
            "prediction",
            "source_task",
            "severity",
            "title",
            "message",
            "data_source",
            "is_resolved",
            "resolved_by",
            "resolved_by_username",
            "resolved_at",
            "active_inspection_id",
            "inspection_outcome",
            "inspection_outcome_display",
            "created_at",
        )
        read_only_fields = fields

    def _latest_inspection(self, obj: Alert):
        # Use prefetched maintenance_records when available to avoid extra queries.
        records = list(obj.maintenance_records.all())
        if not records:
            return None
        return max(records, key=lambda r: (r.created_at, r.id))

    def get_active_inspection_id(self, obj: Alert) -> int | None:
        rec = self._latest_inspection(obj)
        return rec.id if rec is not None else None

    def get_inspection_outcome(self, obj: Alert) -> str | None:
        rec = self._latest_inspection(obj)
        return rec.outcome if rec is not None else None

    def get_inspection_outcome_display(self, obj: Alert) -> str | None:
        rec = self._latest_inspection(obj)
        return rec.get_outcome_display() if rec is not None else None
