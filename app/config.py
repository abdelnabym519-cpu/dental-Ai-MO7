import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / 'model'
MODEL_PATH = MODEL_DIR / 'best.onnx'
MODELS_MANIFEST = MODEL_DIR / 'models.json'
STATIC_PATH = ROOT / 'app' / 'static' / 'index.html'
IMAGE_SIZE = 640
CONFIDENCE = 0.45
IOU = 0.35
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
# Stable ids for the known model files, shared by the manifest and auto-discovery.
CANONICAL_MODEL_IDS = {'best.onnx': 'mo7_core', 'dental_002_refined.onnx': 'dental_002'}
# English model names are the stable keys; labels are presentation only.
CLASS_LABELS = dict(zip(
    ('caries', 'periapical_lesion', 'impacted_tooth', 'root_canal_treatment',
     'dental_crown', 'missing_tooth', 'fractured_tooth', 'dental_calculus',
     'bone_loss', 'cyst', 'supernumerary_tooth', 'retained_root', 'periodontal_disease',
     'dental_filling', 'root_resorption', 'deep_caries', 'impacted'),
    ('تسوس', 'آفة حول الذروة', 'سن مطمور', 'علاج جذور', 'تاج سني', 'سن مفقود',
     'سن مكسور', 'جير الأسنان', 'فقدان العظم', 'كيس', 'سن زائد', 'جذر متبقٍ', 'مرض دواعم السن',
     'حشوات الأسنان', 'امتصاص جذور الأسنان', 'تسوس عميق', 'سن مطمور')
))


def label_for(class_name):
    """Arabic presentation label for a class key, tolerating Case/Space variants."""
    for key in (class_name, class_name.lower().replace(' ', '_')):
        label = CLASS_LABELS.get(key)
        if label:
            return label
    return class_name


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    file: Path
    enabled: bool = True
    class_prefix: str = ''
    classes_override: Optional[Tuple[str, ...]] = None
    source: str = 'manifest'


def _override_names(value):
    """Normalize a manifest classes_override list or index mapping to a name tuple."""
    if isinstance(value, dict):
        pairs = sorted((int(k), v) for k, v in value.items())
        if [k for k, _ in pairs] != list(range(len(pairs))):
            raise ValueError('classes_override indices must be contiguous from zero.')
        value = [v for _, v in pairs]
    if not isinstance(value, list) or not value or not all(isinstance(n, str) and n for n in value):
        raise ValueError('classes_override must be a non-empty list of class names.')
    return tuple(value)


def _specs_from_manifest(entries, model_dir):
    specs, warnings, seen = [], [], set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or not isinstance(entry.get('file'), str) or not entry['file']:
            warnings.append(f'Ignoring models manifest entry {index}: a "file" is required.')
            continue
        file = Path(entry['file'])
        path = file if file.is_absolute() else model_dir / file
        model_id = str(entry.get('id') or file.stem)
        if model_id in seen:
            warnings.append(f'Ignoring models manifest entry {index}: duplicate id "{model_id}".')
            continue
        try:
            override = _override_names(entry['classes_override']) if entry.get('classes_override') is not None else None
        except (TypeError, ValueError) as exc:
            warnings.append(f'Ignoring classes_override on "{model_id}": {exc}')
            override = None
        prefix = entry.get('class_prefix') or ''
        if not isinstance(prefix, str):
            warnings.append(f'Ignoring class_prefix on "{model_id}": it must be a string.')
            prefix = ''
        seen.add(model_id)
        specs.append(ModelSpec(id=model_id, name=str(entry.get('name') or model_id), file=path,
                               enabled=bool(entry.get('enabled', True)), class_prefix=prefix,
                               classes_override=override, source='manifest'))
    return specs, warnings


def _specs_from_folder(model_dir):
    specs, seen = [], set()
    for path in sorted(model_dir.glob('*.onnx'), key=lambda p: p.name.lower()):
        base = CANONICAL_MODEL_IDS.get(path.name, path.stem)
        model_id, suffix = base, 1
        while model_id in seen:
            suffix += 1
            model_id = f'{base}_{suffix}'
        seen.add(model_id)
        specs.append(ModelSpec(id=model_id, name=model_id, file=path, source='auto'))
    return specs


def discover_models(model_dir=MODEL_DIR, models_manifest=MODELS_MANIFEST):
    """Find ONNX models: an explicit manifest wins, otherwise auto-discover model/*.onnx.

    The manifest lists models as {"models": [{"id", "name", "file", "enabled",
    "class_prefix"?, "classes_override"?}]} (a bare list is also accepted).
    Returns (specs, warnings); unusable entries are skipped with clear warnings.
    """
    model_dir, models_manifest = Path(model_dir), Path(models_manifest)
    if models_manifest.is_file():
        try:
            data = json.loads(models_manifest.read_text(encoding='utf-8'))
            entries = data.get('models') if isinstance(data, dict) else data
            if not isinstance(entries, list):
                raise ValueError('the manifest must contain a "models" list')
            return _specs_from_manifest(entries, model_dir)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            warnings = [f'Ignoring invalid models manifest {models_manifest.name}: {exc}']
            return _specs_from_folder(model_dir), warnings
    return _specs_from_folder(model_dir), []
