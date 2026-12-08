"""Machine and MaintenanceRecord ORM models."""

from django.core.exceptions import ValidationError
from django.db import models
from django.utils import timezone

from accounts.models import AppUser


class Machine(models.Model):
    """Industrial machine monitored by PredictIQ."""

    TYPE_CHOICES = [
        ("L", "Low Quality Variant (L)"),
        ("M", "Medium Quality Variant (M)"),
        ("H", "High Quality Variant (H)"),
    ]
    STATUS_CHOICES = [
        ("HEALTHY", "Healthy"),
        ("WARNING", "Warning"),
        ("CRITICAL", "Critical"),
        ("OFFLINE", "Offline"),
    ]

    machine_code = models.CharField(max_length=64, unique=True)
    name = models.CharField(max_length=150)
    machine_type = models.CharField(max_length=1, choices=TYPE_CHOICES, default="M")
    location = models.CharField(max_length=150, blank=True, default="Plant Floor")
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default="HEALTHY")
    is_demo = models.BooleanField(default=False, db_index=True)
    last_failure_probability = models.FloatField(null=True, blank=True)
    last_predicted_rul = models.FloatField(null=True, blank=True)
    created_by = models.ForeignKey(
        AppUser, on_delete=models.SET_NULL, null=True, blank=True, related_name="machines"
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "machines"
        ordering = ["-updated_at", "id"]

    def __str__(self) -> str:
        return f"{self.machine_code} - {self.name}"


class MaintenanceRecord(models.Model):
    """Maintenance activity and inspection record linked to a machine and optional alert."""

    OUTCOME_CHOICES = [
        ("PENDING", "Inspection in progress"),
        ("FAULT_FOUND", "Fault found"),
        ("NO_FAULT_FOUND", "No fault found"),
        ("FOLLOW_UP_NEEDED", "Follow-up needed"),
    ]

    machine = models.ForeignKey(
        Machine, on_delete=models.CASCADE, related_name="maintenance_records"
    )
    alert = models.ForeignKey(
        "alerts.Alert",
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="maintenance_records",
    )
    performed_by = models.ForeignKey(
        AppUser, on_delete=models.SET_NULL, null=True, blank=True, related_name="maintenance_logs"
    )
    maintenance_type = models.CharField(max_length=80)
    notes = models.TextField(blank=True)
    outcome = models.CharField(max_length=24, choices=OUTCOME_CHOICES, default="PENDING")
    performed_at = models.DateTimeField(default=timezone.now)
    completed_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "maintenance_records"
        ordering = ["-performed_at", "-id"]

    def clean(self) -> None:
        if self.alert_id and self.machine_id and self.alert.machine_id != self.machine_id:
            raise ValidationError({"alert": "Inspection alert must belong to the same machine."})

    def __str__(self) -> str:
        return f"{self.machine.machine_code}: {self.maintenance_type}"
