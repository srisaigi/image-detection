from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from ..database import SessionLocal, init_db
from .. import models
from ..schemas import AnalysisSummary

router = APIRouter()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@router.get("/history")
def history(db: Session = Depends(get_db)):
    rows = db.query(models.Analysis).order_by(models.Analysis.created_at.desc()).limit(100).all()
    return [
        {"id": r.id, "filename": r.filename, "quality_score": r.quality_score, "quality_label": r.quality_label}
        for r in rows
    ]
