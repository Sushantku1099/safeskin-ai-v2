from sqlalchemy import Column, Integer, String, Float, DateTime
from database import Base
import datetime

class Report(Base):
    __tablename__ = "reports"

    id = Column(Integer, primary_key=True, index=True)
    report_id = Column(String, unique=True, index=True)

    # Patient Information
    patient_name = Column(String)
    age = Column(Integer)
    gender = Column(String)
    doctor_name = Column(String)

    # Clinical AI Results
    diagnosis = Column(String)
    cancer_status = Column(String)  # NEW: Tracks "YES (CANCER)", "PRE-CANCEROUS", etc.
    probability = Column(Float)
    risk = Column(String)

    # Image Paths
    original_path = Column(String)
    gradcam_path = Column(String)
    comparison_path = Column(String)
    
    # Audit Trail
    created_at = Column(DateTime, default=datetime.datetime.utcnow)