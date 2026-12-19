"""Arabic localization for class names and detections - the single source of truth.

Free of web-framework imports: the transport (main.py /schemas), the PDF report
service (pdf_report.py), and the UI (via GET /labels) all resolve Arabic text
through translate_label_ar() and localize_detections().
"""
from functools import lru_cache

from .config import ROOT, label_for, load_classes_file

LOKI_CLASSES_FILE = ROOT / 'config' / 'loki_31_classes.json'


@lru_cache(maxsize=1)
def _loki_labels():
    """Arabic labels from the loki classes file, keyed by English name."""
    try:
        names, labels, mapping = load_classes_file(LOKI_CLASSES_FILE)
    except (OSError, ValueError):
        return {}
    return dict(labels)


def translate_label_ar(class_name):
    """Arabic label for a class name; tolerates model prefixes like 'mo7_'.

    Lookup order: loki classes file (exact name), the mo7_11 glossary
    (case/space tolerant), then the same pair with one model prefix stripped.
    Unknown names are returned unchanged.
    """
    name = (class_name or '').strip()
    if not name:
        return name

    def lookup(key):
        label = _loki_labels().get(key)
        if label:
            return label
        label = label_for(key)
        return label if label != key else None

    label = lookup(name)
    if label:
        return label
    if '_' in name:  # 'mo7_periapical_lesion' -> 'periapical_lesion'
        label = lookup(name.split('_', 1)[1])
        if label:
            return label
    return name


def localize_detections(detections):
    """Return copies of detection dicts with label_ar filled in.

    A label_ar already present on a detection is kept; all other keys are
    preserved untouched and the inputs are never mutated.
    """
    localized = []
    for detection in detections:
        item = dict(detection)
        if not item.get('label_ar'):
            item['label_ar'] = translate_label_ar(item.get('class_name') or item.get('label') or '')
        localized.append(item)
    return localized


@lru_cache(maxsize=1)
def label_map():
    """Known class-name -> Arabic label entries (base names; the UI strips prefixes)."""
    from .config import CLASS_LABELS

    mapping = {key: translate_label_ar(key) for key in CLASS_LABELS}
    mapping.update({name: label for name, label in _loki_labels().items()})
    return mapping
