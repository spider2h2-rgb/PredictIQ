"""URL routing for Predictions, Previews, Simulation, Batch & Reports API."""

from django.urls import path

from apps.predictions.views import (
    BatchFailurePredictionView,
    BatchSampleCsvView,
    CmapssSampleSequenceView,
    DashboardOverviewView,
    FailurePredictionView,
    HealthReportExportView,
    PredictionExplanationDetailView,
    PredictionExplanationsView,
    PredictionHistoryListView,
    RulPredictionView,
    RulSamplePreviewView,
    SimulateTelemetryTickView,
)

urlpatterns = [
    path("failure/", FailurePredictionView.as_view(), name="predict-failure"),
    path("failure/batch/", BatchFailurePredictionView.as_view(), name="predict-failure-batch"),
    path("failure/batch-sample/", BatchSampleCsvView.as_view(), name="predict-failure-batch-sample"),
    path("simulate-tick/", SimulateTelemetryTickView.as_view(), name="simulate-telemetry-tick"),
    path("reports/export/", HealthReportExportView.as_view(), name="export-health-report"),
    path("rul/", RulPredictionView.as_view(), name="predict-rul"),
    path("rul/preview/", RulSamplePreviewView.as_view(), name="predict-rul-preview"),
    path("history/", PredictionHistoryListView.as_view(), name="prediction-history"),
    path("explanations/", PredictionExplanationsView.as_view(), name="prediction-explanations"),
    path(
        "explanations/<int:prediction_id>/",
        PredictionExplanationDetailView.as_view(),
        name="prediction-explanation-detail",
    ),
    path(
        "cmapss-sample/<int:engine_id>/",
        CmapssSampleSequenceView.as_view(),
        name="cmapss-sample-sequence",
    ),
    path("dashboard/", DashboardOverviewView.as_view(), name="dashboard-overview"),
]
