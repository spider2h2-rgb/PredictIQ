"""Root URL configuration for PredictIQ REST APIs and Tailwind UI."""

from django.contrib import admin
from django.urls import include, path
from rest_framework.permissions import AllowAny
from rest_framework.response import Response
from rest_framework.views import APIView


class HealthCheckView(APIView):
    """GET /api/v1/health/ — Public API health check."""

    permission_classes = [AllowAny]

    def get(self, request):
        return Response({"status": "ok", "service": "PredictIQ API v1"})


urlpatterns = [
    path("admin/", admin.site.urls),
    path("api/v1/health/", HealthCheckView.as_view(), name="api-health"),
    path("api/v1/auth/", include("accounts.urls")),
    path("api/v1/machines/", include("apps.machines.urls")),
    path("api/v1/sensors/", include("apps.sensors.urls")),
    path("api/v1/predictions/", include("apps.predictions.urls")),
    path("api/v1/alerts/", include("apps.alerts.urls")),
    path("api/v1/models/", include("apps.model_management.urls")),
    path("", include("apps.dashboard.urls")),
]
