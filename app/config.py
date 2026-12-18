import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / 'model'
MODEL_PATH = MODEL_DIR / 'best.onnx'
MODELS_MANIFEST = MODEL_DIR / 'models.json'
CACHE_DIR = ROOT / 'cache'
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


# The MO7 specialized-class scheme targeted by mapped_mo7_11.
MO7_11_CLASSES = ('missing_tooth', 'fractured_tooth', 'bone_loss', 'cyst', 'supernumerary_tooth',
                  'retained_root', 'root_canal_treatment', 'dental_crown', 'dental_filling',
                  'root_resorption', 'dental_calculus')


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    file: Optional[Path] = None
    enabled: bool = True
    class_prefix: str = ''
    classes_override: Optional[Tuple[str, ...]] = None
    source: str = 'manifest'
    provider: str = 'CPUExecutionProvider'
    lazy_load: bool = False
    research_only: bool = False
    classes_file: Optional[Path] = None
    derived: bool = False
    source_model: Optional[str] = None
    class_filter: Tuple[int, ...] = ()
    no_weights: bool = False


def resolve_path(value, base_dir=MODEL_DIR):
    """Bare filenames resolve inside model/; explicit paths resolve from the repo root."""
    path = Path(value)
    if path.is_absolute():
        return path
    if '/' in value or '\\' in value:
        return ROOT / path
    return base_dir / path


def load_classes_file(path):
    """Read a classes JSON: {"classes": {"0": {"label_en", "label_ar", "mapped_mo7_11"}, ...}}.

    Returns (names, labels, mapping) in model-index order; labels and mapping are keyed
    by English name; mapping values are MO7_11 class ids or None.
    """
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    entries = data.get('classes') if isinstance(data, dict) else data
    if isinstance(entries, dict):
        order = sorted(entries, key=lambda key: int(key))
        if [int(key) for key in order] != list(range(len(order))):
            raise ValueError('classes indices must be contiguous from zero.')
        entries = [entries[key] for key in order]
    if not isinstance(entries, list) or not entries:
        raise ValueError('classes file must contain non-empty "classes".')
    names, labels, mapping = [], {}, {}
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or not isinstance(entry.get('label_en'), str) or not entry['label_en']:
            raise ValueError(f'classes file entry {index} needs a "label_en".')
        name = entry['label_en']
        if name in labels:
            raise ValueError(f'duplicate class name "{name}" in classes file.')
        names.append(name)
        label = entry.get('label_ar')
        if label is not None:
            if not isinstance(label, str) or not label:
                raise ValueError(f'classes file entry "{name}" has an invalid "label_ar".')
            labels[name] = label
        mapped = entry.get('mapped_mo7_11')
        if mapped is not None and mapped not in MO7_11_CLASSES:
            raise ValueError(f'classes file entry "{name}" maps to unknown mo7_11 class "{mapped}".')
        mapping[name] = mapped
    return names, labels, mapping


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
        if not isinstance(entry, dict):
            warnings.append(f'Ignoring models manifest entry {index}: it must be an object.')
            continue
        derived = bool(entry.get('derived', False))
        no_weights = bool(entry.get('no_weights', False))
        raw_file = entry.get('file')
        if (not isinstance(raw_file, str) or not raw_file) and not (derived or no_weights):
            warnings.append(f'Ignoring models manifest entry {index}: a "file" is required.')
            continue
        path = resolve_path(raw_file, model_dir) if isinstance(raw_file, str) and raw_file else None
        model_id = str(entry.get('id') or (Path(raw_file).stem if raw_file else entry.get('name') or ''))
        if not model_id:
            warnings.append(f'Ignoring models manifest entry {index}: an "id" is required.')
            continue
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
        provider = entry.get('provider') or 'CPUExecutionProvider'
        if not isinstance(provider, str) or not provider:
            warnings.append(f'Ignoring provider on "{model_id}": it must be a string.')
            provider = 'CPUExecutionProvider'
        classes_file = None
        if entry.get('classes_file') is not None:
            if isinstance(entry['classes_file'], str) and entry['classes_file']:
                classes_file = resolve_path(entry['classes_file'], model_dir)
            else:
                warnings.append(f'Ignoring classes_file on "{model_id}": it must be a path string.')
        source_model = entry.get('source_model')
        source_model = str(source_model) if isinstance(source_model, str) and source_model else None
        class_filter = ()
        if entry.get('class_filter') is not None:
            try:
                values = [int(value) for value in entry['class_filter']]
                if not values or any(value < 0 for value in values):
                    raise ValueError
                class_filter = tuple(sorted(set(values)))
            except (TypeError, ValueError):
                warnings.append(f'Ignoring class_filter on "{model_id}": it must be a list of class indices.')
        if derived and (source_model is None or not class_filter):
            warnings.append(f'Ignoring derived entry "{model_id}": source_model and class_filter are required.')
            continue
        seen.add(model_id)
        specs.append(ModelSpec(id=model_id, name=str(entry.get('name') or model_id), file=path,
                               enabled=bool(entry.get('enabled', True)), class_prefix=prefix,
                               classes_override=override, source='manifest', provider=provider,
                               lazy_load=bool(entry.get('lazy_load', False)),
                               research_only=bool(entry.get('research_only', False)),
                               classes_file=classes_file, derived=derived, source_model=source_model,
                               class_filter=class_filter, no_weights=no_weights))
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
            data = json.loads(models_manifest.read_text(encoding='utf-8-sig'))
            entries = data.get('models') if isinstance(data, dict) else data
            if not isinstance(entries, list):
                raise ValueError('the manifest must contain a "models" list')
            return _specs_from_manifest(entries, model_dir)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            warnings = [f'Ignoring invalid models manifest {models_manifest.name}: {exc}']
            return _specs_from_folder(model_dir), warnings
    return _specs_from_folder(model_dir), []
