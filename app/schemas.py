from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class Detection(BaseModel):
    class_id: int
    class_name: str
    label: str
    confidence: float
    box: BoundingBox
    model_id: str = ''
    model_name: str = ''
    mapped_mo7_11: Optional[str] = None
    mask: Optional[Dict[str, Any]] = None
    label_ar: Optional[str] = None


class ModelStatus(BaseModel):
    model_id: str
    model_name: str
    status: str
    warning: Optional[str] = None
    detections: int = 0
    timings_ms: Optional[float] = None


class Timings(BaseModel):
    inference_ms: float
    total_ms: float
    per_model_ms: Dict[str, float] = {}


class AnalysisResponse(BaseModel):
    filename: str
    width: int
    height: int
    classes: List[str]
    detections: List[Detection]
    timings: Timings
    models: List[ModelStatus] = []


class PdfReportRequest(BaseModel):
    """Body of POST /report/pdf: the current analysis plus the annotated image."""
    filename: str = ''
    detections: List[Detection] = []
    models_used: List[ModelStatus] = []
    timings: Optional[Timings] = None
    image_base64: str = ''
