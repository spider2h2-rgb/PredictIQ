"""Serializers for SensorReading ingestion and history."""

from rest_framework import serializers

from apps.sensors.models import SensorReading
from services.ml_service import validate_ai4i_sensor_payload


class SensorReadingSerializer(serializers.ModelSerializer):
    """Validates and serializes industrial sensor readings."""

    machine_code = serializers.CharField(source="machine.machine_code", read_only=True)
    machine_name = serializers.CharField(source="machine.name", read_only=True)
    is_demo_machine = serializers.BooleanField(source="machine.is_demo", read_only=True)

    class Meta:
        model = SensorReading
        fields = (
            "id",
            "machine",
            "machine_code",
            "machine_name",
            "is_demo_machine",
            "product_type",
            "air_temperature_k",
            "process_temperature_k",
            "rotational_speed_rpm",
            "torque_nm",
            "tool_wear_min",
            "data_source",
            "recorded_at",
            "created_at",
        )
        read_only_fields = (
            "id",
            "machine_code",
            "machine_name",
            "is_demo_machine",
            "data_source",
            "created_at",
        )

    def validate(self, attrs: dict) -> dict:
        try:
            validate_ai4i_sensor_payload(
                {
                    "product_type": attrs.get("product_type", "M"),
                    "air_temperature_k": attrs["air_temperature_k"],
                    "process_temperature_k": attrs["process_temperature_k"],
                    "rotational_speed_rpm": attrs["rotational_speed_rpm"],
                    "torque_nm": attrs["torque_nm"],
                    "tool_wear_min": attrs["tool_wear_min"],
                }
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise serializers.ValidationError(str(exc)) from exc
        attrs["product_type"] = str(attrs.get("product_type", "M")).strip().upper()
        return attrs
