"""Sync saved Phase 1 ML and Phase 2 DL model bundles into model_versions."""

import json

from django.core.management.base import BaseCommand

from apps.model_management.models import ModelVersion
from src.utils.config import load_config, resolve_path


class Command(BaseCommand):
    help = "Register saved Phase 1 ML and Phase 2 DL model versions into MySQL."

    def handle(self, *args, **options):
        config = load_config()
        models_dir = resolve_path(config["paths"]["models_dir"])

        # Phase 1 ML model
        ml_ver = str(config["modeling"]["model_version"])
        ml_dir = models_dir / f"v{ml_ver}"
        if (ml_dir / "model_version.json").is_file():
            manifest = json.loads((ml_dir / "model_version.json").read_text(encoding="utf-8"))
            eval_res = json.loads((ml_dir / "evaluation_results.json").read_text(encoding="utf-8"))
            ModelVersion.objects.update_or_create(
                task_type="ML_FAILURE",
                version=manifest["model_version"],
                defaults={
                    "model_name": manifest["model_name"],
                    "artifact_path": str(ml_dir),
                    "metrics_json": eval_res.get("test_metrics", {}),
                    "is_active": True,
                },
            )
            self.stdout.write(self.style.SUCCESS(f"Synced ML_FAILURE {manifest['model_name']} v{manifest['model_version']}"))

        # Phase 2 DL model
        dl_ver = str(config["phase2"]["model_version"])
        dl_dir = models_dir / f"dl_v{dl_ver}"
        if (dl_dir / "model_version.json").is_file():
            manifest = json.loads((dl_dir / "model_version.json").read_text(encoding="utf-8"))
            eval_res = json.loads((dl_dir / "evaluation_results.json").read_text(encoding="utf-8"))
            selected = manifest["selected_model"]
            ModelVersion.objects.update_or_create(
                task_type="DL_RUL",
                version=manifest["model_version"],
                defaults={
                    "model_name": selected,
                    "artifact_path": str(dl_dir),
                    "metrics_json": eval_res.get("models", {}).get(selected, {}).get("test_metrics_clipped_125", {}),
                    "is_active": True,
                },
            )
            self.stdout.write(self.style.SUCCESS(f"Synced DL_RUL {selected} {manifest['model_version']}"))
