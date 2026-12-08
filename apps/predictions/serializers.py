"""Serializers for ML Failure Prediction, DL RUL Prediction, Previews, and SHAP."""

from rest_framework import serializers

from apps.predictions.models import Prediction, PredictionExplanation
from services.recommendation_service import generate_ml_recommendations


class SimulateTickRequestSerializer(serializers.Serializer):
    """Validates optional parameters for a live IoT telemetry simulation tick."""

    machine_id = serializers.IntegerField(required=False, allow_null=True)
    mode = serializers.ChoiceField(choices=["mixed", "normal", "stress"], default="mixed", required=False)


class FailurePredictionRequestSerializer(serializers.Serializer):
    """Validates AI4I sensor input for Phase 1 ML failure classification."""

    machine_id = serializers.IntegerField()
    product_type = serializers.ChoiceField(choices=["L", "M", "H"], required=False)
    air_temperature_k = serializers.FloatField()
    process_temperature_k = serializers.FloatField()
    rotational_speed_rpm = serializers.IntegerField()
    torque_nm = serializers.FloatField()
    tool_wear_min = serializers.IntegerField()
    save_reading = serializers.BooleanField(default=True, required=False)


class RulPredictionRequestSerializer(serializers.Serializer):
    """Validates C-MAPSS sequence payload or sample engine ID for Phase 2 DL RUL."""

    machine_id = serializers.IntegerField()
    model_type = serializers.ChoiceField(choices=["LSTM", "ANN"], required=False)
    sample_engine_id = serializers.IntegerField(min_value=1, max_value=100, required=False)
    sequence = serializers.ListField(
        child=serializers.DictField(),
        required=False,
    )

    def validate(self, attrs: dict) -> dict:
        if not attrs.get("sequence") and not attrs.get("sample_engine_id"):
            raise serializers.ValidationError(
                "Provide either 'sequence' (list of sensor cycles) or 'sample_engine_id' (1-100)."
            )
        return attrs


class RulPreviewRequestSerializer(serializers.Serializer):
    """Validates zero-persistence NASA C-MAPSS sample preview requests."""

    engine_id = serializers.IntegerField(min_value=1, max_value=100)
    model_type = serializers.ChoiceField(choices=["LSTM", "ANN"], default="LSTM", required=False)


class PredictionExplanationSerializer(serializers.ModelSerializer):
    """Serializer for local SHAP PredictionExplanation records."""

    machine_code = serializers.CharField(source="prediction.machine.machine_code", read_only=True)
    machine_name = serializers.CharField(source="prediction.machine.name", read_only=True)
    failure_probability = serializers.FloatField(
        source="prediction.failure_probability", read_only=True
    )
    predicted_failure = serializers.BooleanField(
        source="prediction.predicted_failure", read_only=True
    )
    health_status = serializers.CharField(source="prediction.health_status", read_only=True)
    input_payload = serializers.JSONField(source="prediction.input_payload", read_only=True)
    recommendations = serializers.SerializerMethodField()

    class Meta:
        model = PredictionExplanation
        fields = (
            "id",
            "prediction",
            "machine_code",
            "machine_name",
            "predicted_failure",
            "failure_probability",
            "health_status",
            "explainer_type",
            "base_value",
            "contributions",
            "limitations_note",
            "input_payload",
            "recommendations",
            "created_at",
        )

    def get_recommendations(self, obj: PredictionExplanation) -> list[dict[str, str]]:
        return generate_ml_recommendations(
            obj.prediction.input_payload,
            obj.contributions,
            obj.prediction.health_status,
            obj.prediction.failure_probability,
        )


class PredictionSerializer(serializers.ModelSerializer):
    """Serializer for Prediction history records."""

    machine_code = serializers.CharField(source="machine.machine_code", read_only=True)
    machine_name = serializers.CharField(source="machine.name", read_only=True)
    is_demo_machine = serializers.BooleanField(source="machine.is_demo", read_only=True)
    model_name = serializers.CharField(source="model_version.model_name", read_only=True, default="")
    model_version_str = serializers.CharField(
        source="model_version.version", read_only=True, default=""
    )
    has_explanation = serializers.SerializerMethodField()

    class Meta:
        model = Prediction
        fields = (
            "id",
            "machine",
            "machine_code",
            "machine_name",
            "is_demo_machine",
            "sensor_reading",
            "model_version",
            "model_name",
            "model_version_str",
            "task_type",
            "predicted_failure",
            "failure_probability",
            "predicted_rul",
            "rul_unit",
            "health_status",
            "data_source",
            "input_payload",
            "has_explanation",
            "created_at",
        )

    def get_has_explanation(self, obj: Prediction) -> bool:
        return hasattr(obj, "explanation")
