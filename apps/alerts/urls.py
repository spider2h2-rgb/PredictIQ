"""URL routing for Alert Management API."""

from django.urls import path

from apps.alerts.views import AlertListView, AlertResolveView, AlertStartInspectionView

urlpatterns = [
    path("", AlertListView.as_view(), name="alert-list"),
    path("<int:pk>/resolve/", AlertResolveView.as_view(), name="alert-resolve"),
    path("<int:pk>/start-inspection/", AlertStartInspectionView.as_view(), name="alert-start-inspection"),
]
