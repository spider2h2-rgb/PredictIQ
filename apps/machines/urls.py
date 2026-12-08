"""URL routing for Machine Management API."""

from django.urls import path

from apps.machines.views import (
    MachineDetailView,
    MachineHealthView,
    MachineListCreateView,
    MachineMaintenanceDetailView,
    MachineMaintenanceListCreateView,
    MachineSummaryView,
)

urlpatterns = [
    path("", MachineListCreateView.as_view(), name="machine-list-create"),
    path("summary/", MachineSummaryView.as_view(), name="machine-summary"),
    path("<int:pk>/", MachineDetailView.as_view(), name="machine-detail"),
    path("<int:pk>/health/", MachineHealthView.as_view(), name="machine-health"),
    path("<int:pk>/maintenance/", MachineMaintenanceListCreateView.as_view(), name="machine-maintenance"),
    path(
        "<int:pk>/maintenance/<int:record_id>/",
        MachineMaintenanceDetailView.as_view(),
        name="machine-maintenance-detail",
    ),
]
