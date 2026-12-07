"""ModelVersion ORM model tracking trained Phase 1 ML and Phase 2 DL artifacts."""

from django.db import models


class ModelVersion(models.Model):
    """Metadata registry record for a saved ML or DL model bundle."""

    TASK_CHOICES = [
        ("ML_FAILURE", "AI4I Machine Failure Classification"),
        ("DL_RUL", "NASA C-MAPSS RUL Regression"),
    ]

    task_type = models.CharField(max_length=20, choices=TASK_CHOICES)
    model_name = models.CharField(max_length=100)
    version = models.CharField(max_length=40)
    artifact_path = models.CharField(max_length=255)
    metrics_json = models.JSONField(default=dict)
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "model_versions"
        unique_together = ("task_type", "version")
        ordering = ["-created_at", "id"]

    def __str__(self) -> str:
        return f"{self.task_type} - {self.model_name} ({self.version})"
