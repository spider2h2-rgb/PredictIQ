"""UI page URL routes for Django Templates."""

from django.urls import path

from apps.dashboard import views

urlpatterns = [
    path("", views.home_page, name="ui-home"),
    path("dashboard/", views.dashboard_page, name="ui-dashboard"),
    path("login/", views.login_page, name="ui-login"),
    path("register/", views.register_page, name="ui-register"),
    path("machines/", views.machines_page, name="ui-machines"),
    path("machines/<int:machine_id>/", views.machine_detail_page, name="ui-machine-detail"),
    path("sensors/", views.sensors_page, name="ui-sensors"),
    path("predictions/", views.predictions_page, name="ui-predictions"),
    path("explainability/", views.explainability_page, name="ui-explainability"),
    path("alerts/", views.alerts_page, name="ui-alerts"),
    path("models/", views.models_page, name="ui-models"),
]
