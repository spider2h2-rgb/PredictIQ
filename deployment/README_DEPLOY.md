# PredictIQ Deployment & Run Guide

## Prerequisites
- Python 3.14+ with `venv/` configured (`pip install -r requirements.txt`)
- Node.js & npm (for Tailwind CSS v4 CLI build)
- XAMPP MySQL / MariaDB running on `127.0.0.1:3306` with database `ai`

## 1. Environment Setup
Copy `.env.example` to `.env` and customize secrets or DB credentials if needed:

```powershell
Copy-Item .env.example .env
```

## 2. Database Migration & Model Sync (XAMPP MySQL)

```powershell
.\venv\Scripts\python.exe manage.py migrate
.\venv\Scripts\python.exe manage.py sync_model_versions
```

## 3. Build Tailwind CSS v4 Bundle

```powershell
npm run build:css
```

## 4. Start the Full-Stack Application

```powershell
.\venv\Scripts\python.exe manage.py runserver 127.0.0.1:8000
```

Open `http://127.0.0.1:8000/` in your browser:
- Register/Login at `/register/` or `/login/`
- Monitor fleet health at `/`
- Manage machines at `/machines/`
- Ingest & visualize sensors at `/sensors/`
- Run Phase 1 ML & Phase 2 DL predictions at `/predictions/`
- Inspect SHAP global & local explanations at `/explainability/`
- Triage & resolve alerts at `/alerts/`

## 5. Run Full Test Suite

```powershell
.\venv\Scripts\python.exe -m pytest -v
```
