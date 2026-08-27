# AI-Powered Image Quality & Defect Detection

This repository contains a complete, minimal AI image-quality analyser with feature extraction, a Random Forest training pipeline, a FastAPI backend, a simple React frontend, and Docker support.

Quick start

1. Generate dataset (optional):

```bash
python training/generate_dataset.py
```

2. Train model:

```bash
python backend/app/ml/train.py
```

3. Run backend for development:

```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

4. Run frontend (dev):

```bash
cd frontend
npm install
npm run dev
```

Or bring up both with Docker Compose:

```bash
docker compose up --build
```

API endpoints

- `POST /api/analyze` - upload image multipart form `file`
- `GET /api/history` - recent analyses
- `GET /health` - health check

See code in `backend/app` for implementation details.

