"""Serializers for Machine and MaintenanceRecord endpoints."""

from rest_framework import serializers

from apps.machines.models import Machine, MaintenanceRecord


class MachineSerializer(serializers.ModelSerializer):
    """Serializer for industrial Machine CRUD operations."""

    created_by_username = serializers.CharField(
        source="created_by.username", read_only=True, default=None
    )

    class Meta:
        model = Machine
        fields = (
            "id",
            "machine_code",
            "name",
            "machine_type",
            "location",
            "status",
            "last_failure_probability",
            "last_predicted_rul",
            "created_by",
            "created_by_username",
            "created_at",
            "updated_at",
        )
        read_only_fields = (
            "id",
            "last_failure_probability",
            "last_predicted_rul",
            "created_by",
            "created_by_username",
            "created_at",
            "updated_at",
        )


class MaintenanceRecordSerializer(serializers.ModelSerializer):
    """Serializer for Machine maintenance history records."""

    performed_by_username = serializers.CharField(
        source="performed_by.username", read_only=True, default=None
    )

    class Meta:
        model = MaintenanceRecord
        fields = (
            "id",
            "machine",
            "performed_by",
            "performed_by_username",
            "maintenance_type",
            "notes",
            "performed_at",
            "created_at",
        )
        read_only_fields = ("id", "machine", "performed_by", "performed_by_username", "created_at")
