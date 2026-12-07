"""URL routing for Sensor Management API."""

from django.urls import path

from apps.sensors.views import SensorHistoryListView, SensorReadingCreateView

urlpatterns = [
    path("readings/", SensorReadingCreateView.as_view(), name="sensor-reading-create"),
    path("history/", SensorHistoryListView.as_view(), name="sensor-history"),
]
