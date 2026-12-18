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


class Timings(BaseModel):
    inference_ms: float
    total_ms: float


class AnalysisResponse(BaseModel):
    filename: str
    width: int
    height: int
    classes: list[str]
    detections: list[Detection]
    timings: Timings
