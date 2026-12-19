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
    original_image_base64: str = ''
    heatmap_image_base64: str = ''
    segmentation: Optional[Dict[str, Any]] = None
    chart: Optional[Dict[str, Any]] = None
    comparison: Optional[Dict[str, Any]] = None
    model_meta: Optional[List[Dict[str, Any]]] = None


class AnalysisPayload(BaseModel):
    """A stored/echoed analysis (compare, assistant, history)."""
    filename: str = ''
    width: int = 0
    height: int = 0
    classes: List[str] = []
    detections: List[Detection] = []
    timings: Optional[Timings] = None
    models: List[ModelStatus] = []


class XaiHeatmapRequest(BaseModel):
    image_base64: str
    detections: List[Detection] = []
    alpha: float = 0.45


class ChartRequest(BaseModel):
    detections: List[Detection] = []
    width: int
    height: int


class CompareRequest(BaseModel):
    baseline: AnalysisPayload
    follow_up: AnalysisPayload


class EvaluationRequest(BaseModel):
    """Ingest real metrics, or predictions + ground truth to compute them."""
    name: str = ''
    metrics: Optional[Dict[str, Any]] = None
    predictions: Optional[List[Dict[str, Any]]] = None
    ground_truth: Optional[List[Dict[str, Any]]] = None
    iou_threshold: float = 0.5


class AssistantRequest(BaseModel):
    question: str
    analysis: Optional[AnalysisPayload] = None
    comparison: Optional[Dict[str, Any]] = None
