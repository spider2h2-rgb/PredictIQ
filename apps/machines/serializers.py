"""Serializers for Machine and MaintenanceRecord endpoints."""

from rest_framework import serializers

from apps.machines.models import Machine, MaintenanceRecord
from apps.sensors.models import SensorReading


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
            "is_demo",
            "last_failure_probability",
            "last_predicted_rul",
            "created_by",
            "created_by_username",
            "created_at",
            "updated_at",
        )
        read_only_fields = (
            "id",
            "is_demo",
            "last_failure_probability",
            "last_predicted_rul",
            "created_by",
            "created_by_username",
            "created_at",
            "updated_at",
        )


class MaintenanceRecordSerializer(serializers.ModelSerializer):
    """Serializer for Machine maintenance and inspection records."""

    performed_by_username = serializers.CharField(
        source="performed_by.username", read_only=True, default=None
    )
    alert_title = serializers.CharField(source="alert.title", read_only=True, default=None)
    alert_severity = serializers.CharField(source="alert.severity", read_only=True, default=None)
    alert_is_resolved = serializers.BooleanField(
        source="alert.is_resolved", read_only=True, default=None
    )
    outcome_display = serializers.CharField(source="get_outcome_display", read_only=True)
    first_sensor_after_maintenance = serializers.SerializerMethodField()

    class Meta:
        model = MaintenanceRecord
        fields = (
            "id",
            "machine",
            "alert",
            "alert_title",
            "alert_severity",
            "alert_is_resolved",
            "performed_by",
            "performed_by_username",
            "maintenance_type",
            "notes",
            "outcome",
            "outcome_display",
            "performed_at",
            "completed_at",
            "first_sensor_after_maintenance",
            "created_at",
        )
        read_only_fields = (
            "id",
            "machine",
            "alert_title",
            "alert_severity",
            "alert_is_resolved",
            "performed_by",
            "performed_by_username",
            "outcome_display",
            "completed_at",
            "first_sensor_after_maintenance",
            "created_at",
        )

    def validate(self, attrs: dict) -> dict:
        alert = attrs.get("alert", getattr(self.instance, "alert", None))
        machine = self.context.get("machine") or (
            self.instance.machine if self.instance is not None else None
        )
        if alert is not None and machine is not None and alert.machine_id != machine.id:
            raise serializers.ValidationError(
                {"alert": "Inspection alert must belong to the same machine."}
            )
        return attrs

    def get_first_sensor_after_maintenance(self, obj: MaintenanceRecord) -> dict | None:
        cutoff = obj.completed_at or obj.performed_at
        if cutoff is None:
            return None
        sr = (
            SensorReading.objects.filter(machine_id=obj.machine_id, recorded_at__gt=cutoff)
            .order_by("recorded_at", "id")
            .first()
        )
        if sr is None:
            return None
        return {
            "id": sr.id,
            "recorded_at": sr.recorded_at,
            "air_temperature_k": sr.air_temperature_k,
            "process_temperature_k": sr.process_temperature_k,
            "rotational_speed_rpm": sr.rotational_speed_rpm,
            "torque_nm": sr.torque_nm,
            "tool_wear_min": sr.tool_wear_min,
            "data_source": sr.data_source,
        }
