"""Machine health aggregation and simulator machine isolation helpers."""

from __future__ import annotations

from itertools import chain, count

from django.db import IntegrityError, transaction

from apps.alerts.models import Alert
from apps.machines.models import Machine
from apps.predictions.models import Prediction

SIMULATOR_MACHINE_CODE = "PREDICTIQ-DEMO"
HEALTH_RANK = {"HEALTHY": 0, "WARNING": 1, "CRITICAL": 2}


def recalculate_machine_health(machine_id: int) -> Machine:
    """Recompute overall machine health from latest ML/DL predictions and unresolved alerts."""
    with transaction.atomic():
        machine = Machine.objects.select_for_update().get(pk=machine_id)

        latest_ml = (
            Prediction.objects.filter(machine=machine, task_type="ML_FAILURE")
            .order_by("-created_at", "-id")
            .first()
        )
        latest_dl = (
            Prediction.objects.filter(machine=machine, task_type="DL_RUL")
            .order_by("-created_at", "-id")
            .first()
        )
        open_severities = list(
            Alert.objects.filter(machine=machine, is_resolved=False).values_list(
                "severity", flat=True
            )
        )

        machine.last_failure_probability = (
            latest_ml.failure_probability if latest_ml is not None else None
        )
        machine.last_predicted_rul = (
            latest_dl.predicted_rul if latest_dl is not None else None
        )

        if machine.status != "OFFLINE":
            candidates: list[str] = []
            if latest_ml is not None and latest_ml.health_status in HEALTH_RANK:
                candidates.append(latest_ml.health_status)
            if latest_dl is not None and latest_dl.health_status in HEALTH_RANK:
                candidates.append(latest_dl.health_status)
            for sev in open_severities:
                if sev in HEALTH_RANK:
                    candidates.append(sev)

            machine.status = (
                max(candidates, key=lambda s: HEALTH_RANK.get(s, 0))
                if candidates
                else "HEALTHY"
            )

        machine.save(
            update_fields=[
                "status",
                "last_failure_probability",
                "last_predicted_rul",
                "updated_at",
            ]
        )
        return machine


def get_or_create_simulator_machine(created_by=None) -> Machine:
    """Return the dedicated demo simulator machine without ever repurposing production assets."""
    with transaction.atomic():
        demo = (
            Machine.objects.select_for_update()
            .filter(is_demo=True, machine_code=SIMULATOR_MACHINE_CODE)
            .first()
        )
        if demo is not None:
            return demo

        any_demo = Machine.objects.select_for_update().filter(is_demo=True).first()
        if any_demo is not None:
            return any_demo

        candidate_codes = chain(
            (SIMULATOR_MACHINE_CODE, f"{SIMULATOR_MACHINE_CODE}-SIM"),
            (f"{SIMULATOR_MACHINE_CODE}-SIM-{idx}" for idx in count(2)),
        )
        for code in candidate_codes:
            if Machine.objects.filter(machine_code=code).exists():
                continue
            try:
                return Machine.objects.create(
                    machine_code=code,
                    name="PredictIQ Live Simulator Demo",
                    machine_type="M",
                    location="Simulator Sandbox",
                    status="HEALTHY",
                    is_demo=True,
                    created_by=created_by,
                )
            except IntegrityError:
                existing_demo = Machine.objects.filter(machine_code=code, is_demo=True).first()
                if existing_demo is not None:
                    return existing_demo

    raise RuntimeError("Unable to provision dedicated simulator machine.")
