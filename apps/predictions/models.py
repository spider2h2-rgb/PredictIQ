"""Prediction and PredictionExplanation ORM models."""

from django.db import models

from accounts.models import AppUser
from apps.machines.models import Machine
from apps.model_management.models import ModelVersion
from apps.sensors.models import SensorReading


class Prediction(models.Model):
    """Stores either an ML failure classification or DL RUL regression output."""

    TASK_CHOICES = [
        ("ML_FAILURE", "Failure Classification (AI4I)"),
        ("DL_RUL", "RUL Regression (C-MAPSS)"),
    ]
    HEALTH_CHOICES = [
        ("HEALTHY", "Healthy"),
        ("WARNING", "Warning"),
        ("CRITICAL", "Critical"),
    ]
    DATA_SOURCE_CHOICES = [
        ("production", "Production"),
        ("simulator", "Simulator"),
        ("seed", "Seed"),
        ("legacy", "Legacy"),
    ]

    machine = models.ForeignKey(
        Machine, on_delete=models.CASCADE, related_name="predictions"
    )
    sensor_reading = models.ForeignKey(
        SensorReading, on_delete=models.SET_NULL, null=True, blank=True, related_name="predictions"
    )
    model_version = models.ForeignKey(
        ModelVersion, on_delete=models.SET_NULL, null=True, blank=True, related_name="predictions"
    )
    task_type = models.CharField(max_length=20, choices=TASK_CHOICES)
    predicted_failure = models.BooleanField(null=True, blank=True)
    failure_probability = models.FloatField(null=True, blank=True)
    predicted_rul = models.FloatField(null=True, blank=True)
    rul_unit = models.CharField(max_length=20, blank=True, default="")
    health_status = models.CharField(max_length=20, choices=HEALTH_CHOICES, default="HEALTHY")
    data_source = models.CharField(
        max_length=20, choices=DATA_SOURCE_CHOICES, default="legacy", db_index=True
    )
    input_payload = models.JSONField(default=dict)
    created_by = models.ForeignKey(
        AppUser, on_delete=models.SET_NULL, null=True, blank=True, related_name="predictions"
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "predictions"
        ordering = ["-created_at", "-id"]

    def __str__(self) -> str:
        return f"{self.machine.machine_code} [{self.task_type}] -> {self.health_status}"


class PredictionExplanation(models.Model):
    """Stores local SHAP feature attributions for an ML failure prediction."""

    prediction = models.OneToOneField(
        Prediction, on_delete=models.CASCADE, related_name="explanation"
    )
    explainer_type = models.CharField(max_length=64)
    base_value = models.FloatField()
    contributions = models.JSONField(default=list)
    limitations_note = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "prediction_explanations"
        ordering = ["-created_at", "-id"]

    def __str__(self) -> str:
        return f"SHAP for Prediction #{self.prediction_id}"
