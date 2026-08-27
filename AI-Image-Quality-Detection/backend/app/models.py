from sqlalchemy import Column, Integer, String, Float, DateTime, Text
from sqlalchemy.sql import func
from .database import Base

class Analysis(Base):
    __tablename__ = "analysis"
    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, nullable=True)
    quality_score = Column(Float, nullable=False)
    quality_label = Column(String, nullable=False)
    issues = Column(Text, nullable=True)
    statistics = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    model_version = Column(String, default="v1")
