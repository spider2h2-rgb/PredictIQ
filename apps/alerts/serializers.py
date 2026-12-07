"""Serializers for Alert listing and resolution."""

from rest_framework import serializers

from apps.alerts.models import Alert


class AlertSerializer(serializers.ModelSerializer):
    """Serializer for Alert objects with machine metadata."""

    machine_code = serializers.CharField(source="machine.machine_code", read_only=True)
    machine_name = serializers.CharField(source="machine.name", read_only=True)
    resolved_by_username = serializers.CharField(
        source="resolved_by.username", read_only=True, default=None
    )

    class Meta:
        model = Alert
        fields = (
            "id",
            "machine",
            "machine_code",
            "machine_name",
            "prediction",
            "source_task",
            "severity",
            "title",
            "message",
            "is_resolved",
            "resolved_by",
            "resolved_by_username",
            "resolved_at",
            "created_at",
        )
        read_only_fields = fields
