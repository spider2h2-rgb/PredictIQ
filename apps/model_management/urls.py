"""URL routing for Model Management API."""

from django.urls import path

from apps.model_management.views import ModelComparisonView, ModelVersionListView

urlpatterns = [
    path("versions/", ModelVersionListView.as_view(), name="model-versions"),
    path("comparison/", ModelComparisonView.as_view(), name="model-comparison"),
]
