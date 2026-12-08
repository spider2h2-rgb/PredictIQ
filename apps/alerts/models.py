"""Alert ORM model."""

from django.db import models

from accounts.models import AppUser
from apps.machines.models import Machine
from apps.predictions.models import Prediction


class Alert(models.Model):
    """Maintenance alert triggered by threshold rules on ML/DL predictions."""

    SEVERITY_CHOICES = [
        ("WARNING", "Warning"),
        ("CRITICAL", "Critical"),
    ]
    TASK_CHOICES = [
        ("ML_FAILURE", "Failure Classification"),
        ("DL_RUL", "RUL Regression"),
    ]
    DATA_SOURCE_CHOICES = [
        ("production", "Production"),
        ("simulator", "Simulator"),
        ("seed", "Seed"),
        ("legacy", "Legacy"),
    ]

    machine = models.ForeignKey(Machine, on_delete=models.CASCADE, related_name="alerts")
    prediction = models.ForeignKey(
        Prediction, on_delete=models.SET_NULL, null=True, blank=True, related_name="alerts"
    )
    source_task = models.CharField(max_length=20, choices=TASK_CHOICES)
    severity = models.CharField(max_length=20, choices=SEVERITY_CHOICES)
    title = models.CharField(max_length=200)
    message = models.TextField()
    data_source = models.CharField(
        max_length=20, choices=DATA_SOURCE_CHOICES, default="legacy", db_index=True
    )
    is_resolved = models.BooleanField(default=False)
    resolved_by = models.ForeignKey(
        AppUser, on_delete=models.SET_NULL, null=True, blank=True, related_name="resolved_alerts"
    )
    resolved_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "alerts"
        ordering = ["is_resolved", "-created_at", "-id"]

    def __str__(self) -> str:
        return f"[{self.severity}] {self.machine.machine_code}: {self.title}"
