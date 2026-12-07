# PredictIQ — AI-Powered Predictive Maintenance System

PredictIQ is an end-to-end industrial predictive maintenance platform combining **Phase 1 Machine Learning (AI4I 2020 failure classification + SHAP)**, **Phase 2 Deep Learning (NASA C-MAPSS FD001 RUL regression)**, **Phase 3 Django REST Framework + XAMPP MySQL (`ai` DB)**, and a **Phase 4 Django Templates + Tailwind CSS v4 + Chart.js SaaS UI**.

## Project Architecture

```text
PredictIQ/
├── accounts/                    # AppUser (`ai.user`), JWT auth, role permissions, token revocation
├── apps/
│   ├── machines/                # Machine CRUD, fleet summary, health, maintenance records
│   ├── sensors/                 # Sensor telemetry ingestion & filtered history
│   ├── predictions/             # Failure & RUL prediction APIs, history, SHAP & dashboard APIs
│   ├── alerts/                  # Threshold alerts with duplicate suppression & resolution
│   ├── model_management/        # Registered Phase 1 ML & Phase 2 DL versions
│   └── dashboard/               # Django Template + Tailwind UI views
├── services/                    # Cached inference & SHAP services (ml_service, dl_service, shap_service)
├── config/                      # Django settings, MariaDB 10.4 adapter, URLs, exception handler
├── templates/                   # Tailwind CSS v4 HTML templates + Chart.js dashboards
├── static/                      # Tailwind v4 CSS bundle & Fetch API client (`static/js/api.js`)
├── src/                         # Phase 1 ML & Phase 2 DL training/evaluation/inference pipelines
├── artifacts/                   # Saved ML pipelines (`v1.0.0`), DL models (`dl_v1.0.0`), scalers, reports
├── data/                        # AI4I 2020 and NASA C-MAPSS FD001 datasets
├── notebooks/                   # Phase 1 & Phase 2 reproducible notebooks
├── deployment/                  # Deployment instructions
└── tests/                       # Phase 1, Phase 2, and Full-Stack API/UI pytest suite
```

## Quick Start (Windows PowerShell)

```powershell
# 1. Activate environment
.\venv\Scripts\Activate.ps1

# 2. Configure .env (optional; defaults target XAMPP MySQL `ai` on 127.0.0.1:3306)
Copy-Item .env.example .env

# 3. Build Tailwind CSS v4 bundle
npm run build:css

# 4. Run Django migrations & sync saved ML/DL model versions
.\venv\Scripts\python.exe manage.py migrate
.\venv\Scripts\python.exe manage.py sync_model_versions

# 5. Start PredictIQ Server
.\venv\Scripts\python.exe manage.py runserver 127.0.0.1:8000
```

## REST API v1 Endpoints

- **Auth**: `/api/v1/auth/register/`, `/api/v1/auth/login/`, `/api/v1/auth/refresh/`, `/api/v1/auth/logout/`, `/api/v1/auth/profile/`
- **Machines**: `/api/v1/machines/`, `/api/v1/machines/summary/`, `/api/v1/machines/{id}/`, `/api/v1/machines/{id}/health/`, `/api/v1/machines/{id}/maintenance/`
- **Sensors**: `/api/v1/sensors/readings/`, `/api/v1/sensors/history/`
- **Predictions & Explainability**: `/api/v1/predictions/failure/`, `/api/v1/predictions/rul/`, `/api/v1/predictions/history/`, `/api/v1/predictions/explanations/`, `/api/v1/predictions/dashboard/`
- **Alerts & Models**: `/api/v1/alerts/`, `/api/v1/alerts/{id}/resolve/`, `/api/v1/models/versions/`

## Running All Tests

```powershell
.\venv\Scripts\python.exe -m pytest -v
```
