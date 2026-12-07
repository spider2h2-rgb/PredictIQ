"""Django template views for PredictIQ Tailwind CSS UI."""

from django.shortcuts import render


def home_page(request):
    return render(request, "home.html")


def login_page(request):
    return render(request, "auth/login.html")


def register_page(request):
    return render(request, "auth/register.html")


def dashboard_page(request):
    return render(request, "dashboard/index.html", {"active_nav": "dashboard"})


def machines_page(request):
    return render(request, "dashboard/machines.html", {"active_nav": "machines"})


def machine_detail_page(request, machine_id: int):
    return render(
        request,
        "dashboard/machine_detail.html",
        {"active_nav": "machines", "machine_id": machine_id},
    )


def sensors_page(request):
    return render(request, "dashboard/sensors.html", {"active_nav": "sensors"})


def predictions_page(request):
    return render(request, "dashboard/predictions.html", {"active_nav": "predictions"})


def explainability_page(request):
    return render(request, "dashboard/explainability.html", {"active_nav": "explainability"})


def alerts_page(request):
    return render(request, "dashboard/alerts.html", {"active_nav": "alerts"})


def models_page(request):
    return render(request, "dashboard/models.html", {"active_nav": "models"})
