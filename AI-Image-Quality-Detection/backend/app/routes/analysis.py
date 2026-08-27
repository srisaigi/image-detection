from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from fastapi.responses import JSONResponse
from ..services.feature_extraction import extract_features
from ..services.predictor import Predictor
from ..database import SessionLocal, init_db
from .. import models
import json
from sqlalchemy.orm import Session
import io
from PIL import Image

router = APIRouter()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

predictor = Predictor()

@router.post("/analyze")
async def analyze(file: UploadFile = File(...), db: Session = Depends(get_db)):
    if not file.filename.lower().endswith((".jpg", ".jpeg", ".png")):
        raise HTTPException(status_code=400, detail="Unsupported file type")
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Unable to decode uploaded image")

    img_np = predictor.pil_to_np(image)
    stats = extract_features(img_np)
    pred = predictor.predict(stats)

    # simple rule-based issues
    issues = []
    if stats["sharpness"] < 100:
        issues.append({"type": "blur", "severity": "HIGH" if stats["sharpness"] < 30 else "LOW", "confidence": pred["probability"]})
    if stats["brightness"] < 60:
        issues.append({"type": "underexposure", "severity": "HIGH" if stats["brightness"] < 30 else "LOW", "confidence": pred["probability"]})
    if stats["brightness"] > 220:
        issues.append({"type": "overexposure", "severity": "LOW", "confidence": pred["probability"]})
    if stats["noise"] > 20:
        issues.append({"type": "noise", "severity": "HIGH" if stats["noise"] > 40 else "LOW", "confidence": pred["probability"]})

    response = {
        "quality_score": pred["score"],
        "quality_label": pred["label"],
        "issues": issues,
        "statistics": stats,
        "confidence": pred["probability"],
    }

    # persist
    analysis = models.Analysis(
        filename=file.filename,
        quality_score=response["quality_score"],
        quality_label=response["quality_label"],
        issues=json.dumps(response["issues"]),
        statistics=json.dumps(response["statistics"]),
    )
    db.add(analysis)
    db.commit()
    db.refresh(analysis)

    return JSONResponse(response)
