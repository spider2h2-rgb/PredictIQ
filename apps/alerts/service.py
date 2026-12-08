"""Alert generation service with duplicate suppression and data source tagging."""

from __future__ import annotations

from typing import Any

from django.conf import settings

from apps.alerts.models import Alert
from apps.machines.models import Machine
from apps.predictions.models import Prediction


def evaluate_and_create_alert(
    machine: Machine,
    prediction: Prediction,
    source_task: str,
    health_status: str,
    details: str,
    data_source: str = "production",
) -> Alert | None:
    """Create a WARNING/CRITICAL alert unless an identical unresolved alert already exists."""
    if health_status not in {"WARNING", "CRITICAL"}:
        return None

    existing = Alert.objects.filter(
        machine=machine,
        source_task=source_task,
        severity=health_status,
        is_resolved=False,
    ).first()
    if existing is not None:
        return existing

    task_label = "Failure Risk" if source_task == "ML_FAILURE" else "Low RUL"
    title = f"{health_status} {task_label} on {machine.machine_code}"
    return Alert.objects.create(
        machine=machine,
        prediction=prediction,
        source_task=source_task,
        severity=health_status,
        title=title,
        message=details,
        data_source=data_source,
    )


def get_alert_thresholds() -> dict[str, Any]:
    """Return active configured alert thresholds."""
    return dict(settings.ALERT_THRESHOLDS)
