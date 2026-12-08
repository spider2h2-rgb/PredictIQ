"""PDF & CSV Plant / Machine Health Report generator."""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from typing import Any

from apps.alerts.models import Alert
from apps.machines.models import Machine
from apps.predictions.models import Prediction
from apps.sensors.models import SensorReading
from services.recommendation_service import (
    generate_dl_recommendations,
    generate_ml_recommendations,
)


def _collect_report_rows(machine_id: int | None = None) -> dict[str, Any]:
    if machine_id is not None:
        machines_qs = Machine.objects.filter(pk=machine_id).order_by("machine_code")
    else:
        machines_qs = Machine.objects.filter(is_demo=False).order_by("machine_code")

    machines = list(machines_qs)
    rows: list[dict[str, Any]] = []
    all_recommendations: list[dict[str, str]] = []

    for m in machines:
        latest_pred = (
            Prediction.objects.filter(machine=m)
            .select_related("model_version", "explanation")
            .first()
        )
        latest_sensor = SensorReading.objects.filter(machine=m).first()
        latest_ml = (
            Prediction.objects.filter(machine=m, task_type="ML_FAILURE")
            .select_related("model_version", "explanation")
            .first()
        )
        latest_dl = (
            Prediction.objects.filter(machine=m, task_type="DL_RUL")
            .select_related("model_version")
            .first()
        )
        open_alerts = Alert.objects.filter(machine=m, is_resolved=False).count()

        data_source = (
            latest_pred.data_source
            if latest_pred is not None
            else (
                latest_sensor.data_source
                if latest_sensor is not None
                else ("simulator" if m.is_demo else "legacy")
            )
        )

        top_rec_text = "Routine monitoring"
        recs: list[dict[str, str]] = []
        if latest_ml is not None:
            contribs = (
                latest_ml.explanation.contributions
                if hasattr(latest_ml, "explanation") and latest_ml.explanation
                else []
            )
            recs.extend(
                generate_ml_recommendations(
                    latest_ml.input_payload,
                    contribs,
                    latest_ml.health_status,
                    latest_ml.failure_probability,
                )
            )
        if latest_dl is not None and latest_dl.predicted_rul is not None:
            recs.extend(
                generate_dl_recommendations(
                    latest_dl.predicted_rul,
                    latest_dl.health_status,
                    latest_dl.model_version.model_name if latest_dl.model_version else "LSTM",
                )
            )

        if recs:
            top_rec_text = f"[{recs[0]['priority']}] {recs[0]['title']}"
            for rec in recs:
                all_recommendations.append({"machine_code": m.machine_code, **rec})

        prob_pct = (
            round(m.last_failure_probability * 100.0, 2)
            if m.last_failure_probability is not None
            else None
        )
        rows.append(
            {
                "machine_code": m.machine_code,
                "name": m.name,
                "machine_type": m.machine_type,
                "location": m.location,
                "status": m.status,
                "data_source": data_source,
                "open_alerts": open_alerts,
                "last_failure_prob_pct": prob_pct,
                "last_rul": round(m.last_predicted_rul, 2) if m.last_predicted_rul is not None else None,
                "latest_task": latest_pred.task_type if latest_pred else "N/A",
                "latest_model": (
                    f"{latest_pred.model_version.model_name} {latest_pred.model_version.version}".strip()
                    if latest_pred and latest_pred.model_version
                    else "N/A"
                ),
                "top_recommendation": top_rec_text,
                "timestamp": (
                    latest_pred.created_at.strftime("%Y-%m-%d %H:%M UTC")
                    if latest_pred
                    else m.updated_at.strftime("%Y-%m-%d %H:%M UTC")
                ),
            }
        )

    alerts_qs = Alert.objects.filter(is_resolved=False).select_related("machine")
    if machine_id is not None:
        alerts_qs = alerts_qs.filter(machine_id=machine_id)
    else:
        alerts_qs = alerts_qs.filter(machine__is_demo=False)
    active_alerts = list(alerts_qs[:10])

    sensors_qs = SensorReading.objects.select_related("machine")
    if machine_id is not None:
        sensors_qs = sensors_qs.filter(machine_id=machine_id)
    else:
        sensors_qs = sensors_qs.filter(machine__is_demo=False)
    recent_sensors = list(sensors_qs[:20])[::-1]

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "machine_id": machine_id,
        "rows": rows,
        "active_alerts": active_alerts,
        "recommendations": all_recommendations,
        "recent_sensors": recent_sensors,
        "summary": {
            "total": len(rows),
            "healthy": sum(1 for r in rows if r["status"] == "HEALTHY"),
            "warning": sum(1 for r in rows if r["status"] == "WARNING"),
            "critical": sum(1 for r in rows if r["status"] == "CRITICAL"),
            "open_alerts": alerts_qs.count(),
        },
    }


def build_health_csv(machine_id: int | None = None) -> str:
    """Build a structured CSV fleet/machine health & maintenance report."""
    report = _collect_report_rows(machine_id=machine_id)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Machine Code",
            "Machine Name",
            "Type",
            "Location",
            "Status",
            "Data Source",
            "Open Alerts",
            "Last Failure Prob (%)",
            "Last RUL (cycles)",
            "Latest Task",
            "Latest Model",
            "Top Recommendation",
            "Timestamp",
        ]
    )
    for row in report["rows"]:
        writer.writerow(
            [
                row["machine_code"],
                row["name"],
                row["machine_type"],
                row["location"],
                row["status"],
                row["data_source"],
                row["open_alerts"],
                f"{row['last_failure_prob_pct']:.2f}" if row["last_failure_prob_pct"] is not None else "N/A",
                f"{row['last_rul']:.2f}" if row["last_rul"] is not None else "N/A",
                row["latest_task"],
                row["latest_model"],
                row["top_recommendation"],
                row["timestamp"],
            ]
        )
    return buf.getvalue()


def build_health_pdf(machine_id: int | None = None) -> bytes:
    """Render a multi-page PDF maintenance report with KPIs, recommendations, and charts."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    report = _collect_report_rows(machine_id=machine_id)
    rows = report["rows"]
    summary = report["summary"]

    scope_label = (
        f"Machine: {rows[0]['machine_code']} — {rows[0]['name']}"
        if machine_id is not None and len(rows) == 1
        else "Full Plant Fleet Summary"
    )

    buf = io.BytesIO()
    try:
        with PdfPages(buf) as pdf:
            # Page 1: Executive Summary, Fleet Table, Active Alerts & Recommendations
            fig1 = plt.figure(figsize=(8.27, 11.69), facecolor="#ffffff")
            ax = fig1.add_axes([0.05, 0.04, 0.90, 0.92])
            ax.axis("off")

            # Header bar
            ax.add_patch(
                plt.Rectangle((0.0, 0.92), 1.0, 0.075, facecolor="#0f172a", edgecolor="none")
            )
            ax.text(
                0.025,
                0.962,
                "PredictIQ — Predictive Maintenance & Health Report",
                color="#10b981",
                fontsize=14,
                fontweight="bold",
                va="center",
            )
            ax.text(
                0.025,
                0.935,
                f"Scope: {scope_label}   |   Generated: {report['generated_at']}",
                color="#e2e8f0",
                fontsize=8.5,
                va="center",
            )

            # KPI Cards
            kpis = [
                ("TOTAL MACHINES", str(summary["total"]), "#0f172a"),
                ("HEALTHY", str(summary["healthy"]), "#059669"),
                ("WARNING", str(summary["warning"]), "#d97706"),
                ("CRITICAL", str(summary["critical"]), "#e11d48"),
                ("OPEN ALERTS", str(summary["open_alerts"]), "#0284c7"),
            ]
            card_w = 0.184
            gap = 0.02
            for idx, (label, val, col) in enumerate(kpis):
                x0 = idx * (card_w + gap)
                ax.add_patch(
                    plt.Rectangle(
                        (x0, 0.825),
                        card_w,
                        0.075,
                        facecolor="#f8fafc",
                        edgecolor="#cbd5e1",
                        linewidth=1.0,
                    )
                )
                ax.text(x0 + 0.012, 0.88, label, color="#64748b", fontsize=7, fontweight="bold")
                ax.text(x0 + 0.012, 0.84, val, color=col, fontsize=15, fontweight="bold")

            # Fleet Health Table
            y_cursor = 0.79
            ax.text(0.0, y_cursor, "1. Machine Fleet Health Overview", fontsize=11, fontweight="bold", color="#0f172a")
            y_cursor -= 0.025

            headers = ["Code", "Machine Name", "Status", "Source", "ML Prob", "DL RUL", "Alerts"]
            col_x = [0.0, 0.13, 0.40, 0.52, 0.65, 0.78, 0.91]
            ax.add_patch(plt.Rectangle((0.0, y_cursor - 0.008), 1.0, 0.028, facecolor="#e2e8f0", edgecolor="none"))
            for hx, htxt in zip(col_x, headers):
                ax.text(hx + 0.008, y_cursor + 0.003, htxt, fontsize=8, fontweight="bold", color="#1e293b")
            y_cursor -= 0.032

            if not rows:
                ax.text(0.01, y_cursor, "No machines matched the report filter.", fontsize=8.5, color="#64748b")
                y_cursor -= 0.03
            else:
                for row in rows[:12]:
                    prob_s = f"{row['last_failure_prob_pct']:.1f}%" if row["last_failure_prob_pct"] is not None else "—"
                    rul_s = f"{row['last_rul']:.1f} cyc" if row["last_rul"] is not None else "—"
                    vals = [
                        row["machine_code"],
                        row["name"][:24],
                        row["status"],
                        row["data_source"],
                        prob_s,
                        rul_s,
                        str(row["open_alerts"]),
                    ]
                    for vx, vtxt in zip(col_x, vals):
                        color = "#e11d48" if vtxt == "CRITICAL" else ("#d97706" if vtxt == "WARNING" else "#0f172a")
                        ax.text(vx + 0.008, y_cursor, vtxt, fontsize=7.8, color=color)
                    ax.plot([0.0, 1.0], [y_cursor - 0.008, y_cursor - 0.008], color="#e2e8f0", linewidth=0.6)
                    y_cursor -= 0.028

            # Active Alerts section
            y_cursor -= 0.025
            ax.text(0.0, y_cursor, "2. Active Unresolved Alerts", fontsize=11, fontweight="bold", color="#0f172a")
            y_cursor -= 0.028
            alerts = report["active_alerts"]
            if not alerts:
                ax.text(0.01, y_cursor, "No unresolved maintenance alerts.", fontsize=8.5, color="#059669")
                y_cursor -= 0.028
            else:
                for alert in alerts[:6]:
                    badge_col = "#e11d48" if alert.severity == "CRITICAL" else "#d97706"
                    ax.text(0.01, y_cursor, f"[{alert.severity}]", fontsize=8, fontweight="bold", color=badge_col)
                    ax.text(0.13, y_cursor, f"{alert.title}: {alert.message[:78]}", fontsize=8, color="#334155")
                    y_cursor -= 0.025

            # Actionable Recommendations section
            y_cursor -= 0.025
            ax.text(
                0.0,
                y_cursor,
                "3. Smart Actionable Maintenance Recommendations (AI + SHAP)",
                fontsize=11,
                fontweight="bold",
                color="#0f172a",
            )
            y_cursor -= 0.028
            recs = report["recommendations"]
            if not recs:
                ax.text(0.01, y_cursor, "Run an ML or DL prediction to generate recommendations.", fontsize=8.5, color="#64748b")
            else:
                for rec in recs[:7]:
                    if y_cursor < 0.07:
                        break
                    pcol = "#e11d48" if rec["priority"] == "CRITICAL" else ("#d97706" if rec["priority"] == "WARNING" else "#059669")
                    ax.text(0.01, y_cursor, f"[{rec['priority']}] {rec['machine_code']} — {rec['title']}", fontsize=8.2, fontweight="bold", color=pcol)
                    y_cursor -= 0.019
                    ax.text(0.03, y_cursor, rec["action"][:105], fontsize=7.6, color="#334155")
                    y_cursor -= 0.025

            ax.text(
                0.0,
                0.01,
                "PredictIQ — AI4I 2020 Failure Classification + NASA C-MAPSS RUL Regression",
                fontsize=7.5,
                color="#94a3b8",
            )
            pdf.savefig(fig1)
            plt.close(fig1)

            # Page 2: Visual Telemetry & Failure Risk Charts (if data exists)
            prob_rows = [r for r in rows if r["last_failure_prob_pct"] is not None]
            sensors = report["recent_sensors"]
            if prob_rows or sensors:
                fig2, axes = plt.subplots(2, 1, figsize=(8.27, 11.69), facecolor="#ffffff")
                fig2.subplots_adjust(hspace=0.35, top=0.92, bottom=0.08, left=0.14, right=0.94)
                fig2.suptitle("PredictIQ — Telemetry & Risk Analytics", fontsize=13, fontweight="bold", color="#0f172a")

                # Subplot 1: Machine Failure Risk Probability
                ax1 = axes[0]
                if prob_rows:
                    codes = [r["machine_code"] for r in prob_rows]
                    probs = [r["last_failure_prob_pct"] for r in prob_rows]
                    bar_colors = [
                        "#e11d48" if p >= 70.0 else ("#d97706" if p >= 40.0 else "#10b981")
                        for p in probs
                    ]
                    ax1.barh(codes, probs, color=bar_colors)
                    ax1.set_xlim(0, 105)
                    ax1.axvline(70.0, color="#e11d48", linestyle="--", linewidth=1, label="Critical Threshold (70%)")
                    ax1.axvline(40.0, color="#d97706", linestyle=":", linewidth=1, label="Warning Threshold (40%)")
                    ax1.set_xlabel("Failure Probability (%)")
                    ax1.set_title("Latest ML Failure Risk by Machine", fontsize=10.5, fontweight="bold")
                    ax1.legend(loc="lower right", fontsize=8)
                    ax1.grid(axis="x", linestyle="--", alpha=0.4)
                else:
                    ax1.text(0.5, 0.5, "No ML failure probability records yet.", ha="center", va="center")
                    ax1.set_axis_off()

                # Subplot 2: Recent Sensor Telemetry
                ax2 = axes[1]
                if sensors:
                    x_idx = list(range(1, len(sensors) + 1))
                    torques = [s.torque_nm for s in sensors]
                    wears = [s.tool_wear_min for s in sensors]
                    ax2.plot(x_idx, torques, marker="o", color="#10b981", linewidth=2, label="Torque (Nm)")
                    ax2.plot(x_idx, wears, marker="s", color="#0284c7", linewidth=2, label="Tool Wear (min)")
                    ax2.set_xlabel("Recent Telemetry Sample Sequence")
                    ax2.set_ylabel("Sensor Reading Value")
                    ax2.set_title("Recent Sensor Telemetry Trend (Torque & Tool Wear)", fontsize=10.5, fontweight="bold")
                    ax2.legend(loc="upper left", fontsize=8)
                    ax2.grid(True, linestyle="--", alpha=0.4)
                else:
                    ax2.text(0.5, 0.5, "No sensor telemetry readings yet.", ha="center", va="center")
                    ax2.set_axis_off()

                pdf.savefig(fig2)
                plt.close(fig2)
    finally:
        plt.close("all")

    return buf.getvalue()
