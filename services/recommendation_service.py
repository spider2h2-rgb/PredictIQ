"""Smart actionable maintenance recommendations derived from SHAP & AI predictions."""

from __future__ import annotations

import math
from typing import Any

_PRIORITY_RANK = {"CRITICAL": 0, "WARNING": 1, "INFO": 2}


def _num(payload: dict[str, Any], *keys: str, default: float = 0.0) -> float:
    for key in keys:
        if key in payload and payload[key] is not None:
            try:
                return float(payload[key])
            except (TypeError, ValueError):
                pass
    return default


def generate_ml_recommendations(
    payload: dict[str, Any] | None,
    contributions: list[dict[str, Any]] | None,
    health_status: str,
    failure_probability: float | None = None,
) -> list[dict[str, str]]:
    """Convert Phase 1 ML telemetry + SHAP feature attributions into engineer action plans."""
    payload = payload or {}
    contributions = contributions or []

    air_t = _num(payload, "air_temperature_k", "Air temperature [K]", default=298.0)
    proc_t = _num(payload, "process_temperature_k", "Process temperature [K]", default=309.0)
    rpm = _num(payload, "rotational_speed_rpm", "Rotational speed [rpm]", default=1500.0)
    torque = _num(payload, "torque_nm", "Torque [Nm]", default=40.0)
    wear = _num(payload, "tool_wear_min", "Tool wear [min]", default=0.0)

    overstrain = torque * wear
    temp_diff = proc_t - air_t
    power_w = torque * rpm * (2.0 * math.pi / 60.0)

    pos_shap = {
        str(item.get("feature", ""))
        for item in contributions
        if item.get("direction") == "increases_risk" and float(item.get("shap_value", 0.0)) > 0.01
    }

    recs: list[dict[str, str]] = []
    status_upper = str(health_status or "HEALTHY").upper()

    # 1. Tool Wear / Overstrain check
    if wear >= 200 or overstrain >= 11000 or "Tool wear [min]" in pos_shap or "overstrain_Nm_min" in pos_shap:
        is_crit = wear >= 220 or overstrain >= 12000 or status_upper == "CRITICAL"
        recs.append(
            {
                "priority": "CRITICAL" if is_crit else "WARNING",
                "category": "Tooling & Wear",
                "title": "Inspect or Replace Cutting Tool",
                "action": (
                    f"Tool wear is {int(wear)} min (overstrain {overstrain:,.0f} Nm·min). "
                    "Replace or re-index the cutting tool and reduce feed rate before next shift."
                ),
                "trigger": "Tool Wear / Overstrain (SHAP + Telemetry)",
            }
        )

    # 2. Mechanical Torque / Power Stress check
    power_out_of_band = rpm > 0 and (power_w < 3500.0 or power_w > 9000.0)
    if torque >= 55.0 or power_out_of_band or "Torque [Nm]" in pos_shap:
        is_crit = torque >= 62.0 or status_upper == "CRITICAL"
        recs.append(
            {
                "priority": "CRITICAL" if is_crit else "WARNING",
                "category": "Mechanical Load & Drive",
                "title": "Relieve Spindle Torque & Check Drive Train",
                "action": (
                    f"Torque measured at {torque:.1f} Nm (shaft power {power_w:,.0f} W). "
                    "Reduce cutting depth/load and inspect spindle bearings, coupling, and drive belt."
                ),
                "trigger": "Torque / Mechanical Power (SHAP + Telemetry)",
            }
        )

    # 3. Thermal / Heat Dissipation check
    thermal_shap = any(
        k in pos_shap for k in ("temp_diff_K", "Air temperature [K]", "Process temperature [K]")
    )
    if temp_diff < 8.6 or air_t >= 302.0 or thermal_shap:
        is_crit = (temp_diff < 8.2 and rpm < 1380) or status_upper == "CRITICAL"
        recs.append(
            {
                "priority": "CRITICAL" if is_crit else "WARNING",
                "category": "Thermal & Cooling",
                "title": "Inspect Coolant Flow & Heat Dissipation",
                "action": (
                    f"Process-to-air gradient is {temp_diff:.2f} K (Air {air_t:.1f} K, Process {proc_t:.1f} K). "
                    "Verify coolant circulation, clean heat-exchanger fins, and check lubrication viscosity."
                ),
                "trigger": "Thermal Gradient / Ambient Temp (SHAP + Telemetry)",
            }
        )

    # 4. Rotational Speed check
    if (rpm > 0 and (rpm < 1350 or rpm > 2400)) or "Rotational speed [rpm]" in pos_shap:
        recs.append(
            {
                "priority": "CRITICAL" if status_upper == "CRITICAL" else "WARNING",
                "category": "Spindle Speed & Calibration",
                "title": "Audit Spindle RPM & VFD Controller",
                "action": (
                    f"Rotational speed is {int(rpm)} RPM. "
                    "Inspect Variable Frequency Drive (VFD) command profile and tachometer calibration."
                ),
                "trigger": "Rotational Speed Anomaly (SHAP + Telemetry)",
            }
        )

    if not recs:
        if status_upper in ("CRITICAL", "WARNING"):
            prob_str = f"{failure_probability * 100:.1f}%" if failure_probability is not None else "elevated"
            recs.append(
                {
                    "priority": status_upper,
                    "category": "General Inspection",
                    "title": "Schedule Preventive Multi-Point Inspection",
                    "action": (
                        f"AI model flagged {status_upper} failure risk ({prob_str}). "
                        "Inspect tooling, spindle alignment, and thermal subsystems before extended operation."
                    ),
                    "trigger": "Model Risk Threshold",
                }
            )
        else:
            recs.append(
                {
                    "priority": "INFO",
                    "category": "Preventive Monitoring",
                    "title": "Continue Routine Operating Schedule",
                    "action": (
                        f"All telemetry parameters (Torque {torque:.1f} Nm, Wear {int(wear)} min, "
                        f"Speed {int(rpm)} RPM) are within nominal limits. Maintain standard periodic checks."
                    ),
                    "trigger": "Nominal Telemetry Baseline",
                }
            )

    recs.sort(key=lambda r: _PRIORITY_RANK.get(r["priority"], 9))
    return recs


def generate_dl_recommendations(
    predicted_rul: float,
    health_status: str,
    model_name: str = "LSTM",
) -> list[dict[str, str]]:
    """Convert Phase 2 DL Remaining Useful Life estimate into maintenance scheduling actions."""
    rul_val = float(predicted_rul)
    status_upper = str(health_status or "HEALTHY").upper()

    if rul_val <= 20.0 or status_upper == "CRITICAL":
        return [
            {
                "priority": "CRITICAL",
                "category": "RUL Emergency Scheduling",
                "title": "Schedule Immediate Maintenance Shutdown",
                "action": (
                    f"{model_name} estimates only {rul_val:.1f} remaining cycles. "
                    "Halt non-critical runs and schedule component overhaul within 10–15 cycles."
                ),
                "trigger": f"DL RUL <= 20 cycles ({rul_val:.1f} cycles)",
            }
        ]

    if rul_val <= 45.0 or status_upper == "WARNING":
        return [
            {
                "priority": "WARNING",
                "category": "RUL Planned Maintenance",
                "title": "Plan Maintenance Window & Stage Spares",
                "action": (
                    f"{model_name} estimates {rul_val:.1f} cycles remaining. "
                    "Reserve spare parts and schedule preventive servicing within the next 20–30 cycles."
                ),
                "trigger": f"DL RUL <= 45 cycles ({rul_val:.1f} cycles)",
            }
        ]

    return [
        {
            "priority": "INFO",
            "category": "RUL Fleet Monitoring",
            "title": "Healthy Remaining Useful Life Margin",
            "action": (
                f"{model_name} estimates {rul_val:.1f} operational cycles remaining. "
                "Continue routine sequential sensor ingestion and periodic trend verification."
            ),
            "trigger": f"DL RUL > 45 cycles ({rul_val:.1f} cycles)",
        }
    ]
