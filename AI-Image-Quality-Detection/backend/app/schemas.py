from pydantic import BaseModel
from typing import List, Optional, Dict, Any

class Issue(BaseModel):
    type: str
    severity: str
    confidence: float

class Statistics(BaseModel):
    brightness: float
    sharpness: float
    contrast: float
    noise: float
    entropy: float

class AnalyzeResponse(BaseModel):
    quality_score: float
    quality_label: str
    issues: List[Issue]
    statistics: Dict[str, Any]
    confidence: float

class AnalysisSummary(BaseModel):
    id: int
    filename: Optional[str]
    quality_score: float
    quality_label: str
