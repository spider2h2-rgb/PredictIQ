"""SensorReading ORM model."""

from django.db import models
from django.utils import timezone

from apps.machines.models import Machine


class SensorReading(models.Model):
    """Industrial sensor telemetry reading linked to a Machine."""

    DATA_SOURCE_CHOICES = [
        ("production", "Production"),
        ("simulator", "Simulator"),
        ("seed", "Seed"),
        ("legacy", "Legacy"),
    ]

    machine = models.ForeignKey(
        Machine, on_delete=models.CASCADE, related_name="sensor_readings"
    )
    product_type = models.CharField(max_length=1, default="M")
    air_temperature_k = models.FloatField()
    process_temperature_k = models.FloatField()
    rotational_speed_rpm = models.IntegerField()
    torque_nm = models.FloatField()
    tool_wear_min = models.IntegerField()
    data_source = models.CharField(
        max_length=20, choices=DATA_SOURCE_CHOICES, default="legacy", db_index=True
    )
    recorded_at = models.DateTimeField(default=timezone.now)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "sensor_readings"
        ordering = ["-recorded_at", "-id"]

    def __str__(self) -> str:
        return f"{self.machine.machine_code} @ {self.recorded_at:%Y-%m-%d %H:%M}"
