from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / 'model' / 'best.onnx'
STATIC_PATH = ROOT / 'app' / 'static' / 'index.html'
IMAGE_SIZE = 640
CONFIDENCE = 0.45
IOU = 0.35
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
# English model names are the stable keys; labels are presentation only.
CLASS_LABELS = dict(zip(
    ('caries', 'periapical_lesion', 'impacted_tooth', 'root_canal_treatment',
     'dental_crown', 'missing_tooth', 'fractured_tooth', 'dental_calculus',
     'bone_loss', 'cyst', 'supernumerary_tooth', 'retained_root', 'periodontal_disease'),
    ('تسوس', 'آفة حول الذروة', 'سن مطمور', 'علاج جذور', 'تاج سني', 'سن مفقود',
     'سن مكسور', 'جير الأسنان', 'فقدان العظم', 'كيس', 'سن زائد', 'جذر متبقٍ', 'مرض دواعم السن')
))
