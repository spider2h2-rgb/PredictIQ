"""Serializer and views for ModelVersion registry and saved benchmark comparisons."""

from __future__ import annotations

import json
from typing import Any

from rest_framework import generics, serializers
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from apps.model_management.models import ModelVersion
from src.utils.config import load_config, resolve_path


class ModelVersionSerializer(serializers.ModelSerializer):
    class Meta:
        model = ModelVersion
        fields = (
            "id",
            "task_type",
            "model_name",
            "version",
            "artifact_path",
            "metrics_json",
            "is_active",
            "created_at",
        )


class ModelVersionListView(generics.ListAPIView):
    """GET /api/v1/models/versions/ — List registered Phase 1 ML and Phase 2 DL versions."""

    queryset = ModelVersion.objects.all()
    serializer_class = ModelVersionSerializer


class ModelComparisonView(APIView):
    """GET /api/v1/models/comparison/ — Load saved Phase 1 ML & Phase 2 DL benchmark JSONs."""

    permission_classes = [IsAuthenticated]

    def get(self, request):
        config = load_config()
        results_dir = resolve_path(config["paths"]["experiment_results_dir"])

        ml_path = results_dir / "step12_model_comparison.json"
        dl_path = results_dir / "phase2" / "step9_ann_vs_lstm_comparison.json"

        ml_comparison: dict[str, Any] = {}
        dl_comparison: dict[str, Any] = {}

        if ml_path.is_file():
            ml_comparison = json.loads(ml_path.read_text(encoding="utf-8"))
        if dl_path.is_file():
            dl_comparison = json.loads(dl_path.read_text(encoding="utf-8"))

        versions = ModelVersionSerializer(ModelVersion.objects.all(), many=True).data

        return Response(
            {
                "phase1_ml": ml_comparison,
                "phase2_dl": dl_comparison,
                "registered_versions": versions,
            }
        )
