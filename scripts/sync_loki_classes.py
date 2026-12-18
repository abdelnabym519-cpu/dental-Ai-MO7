#!/usr/bin/env python3
"""Regenerate config/loki_31_classes.json from the ONNX metadata of the loki weights.

The ONNX metadata "names" entry is the single source of truth for class names and
order. Existing Arabic labels (label_ar) and mapped_mo7_11 mappings are preserved
by English name match - by name, not by index - so a re-export with a different
order cannot silently mislabel classes.

Usage:
    python scripts/sync_loki_classes.py [path/to/loki.onnx] [path/to/classes.json]
"""
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / 'models' / 'loki_31_seg.onnx'
DEFAULT_CONFIG = ROOT / 'config' / 'loki_31_classes.json'


def read_model_names(onnx_path):
    """Read class names from ONNX custom metadata ("names"); raise ValueError if unusable."""
    import onnxruntime as ort  # optional dependency, only needed to read a real .onnx
    session = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    raw = session.get_modelmeta().custom_metadata_map.get('names')
    if not raw:
        raise ValueError(f'{onnx_path} has no "names" entry in its ONNX metadata.')
    try:
        names = ast.literal_eval(raw)
    except (ValueError, SyntaxError) as exc:
        raise ValueError(f'{onnx_path} has invalid "names" metadata: {exc}') from exc
    if not isinstance(names, (list, tuple)) or not all(isinstance(n, str) and n for n in names):
        raise ValueError(f'{onnx_path}: "names" metadata must be a list of non-empty strings.')
    return list(names)


def build(names, existing=None):
    """Build the classes config from names; preserve label_ar/mapped_mo7_11 by name."""
    old = ((existing or {}).get('classes') or {})
    by_name = {}
    for entry in old.values() if isinstance(old, dict) else old:
        if isinstance(entry, dict) and isinstance(entry.get('label_en'), str):
            by_name[entry['label_en']] = entry
    classes, needs_arabic = {}, []
    for index, name in enumerate(names):
        previous = by_name.get(name, {})
        label_ar = previous.get('label_ar')
        if not isinstance(label_ar, str) or not label_ar:
            label_ar = name  # placeholder; review and replace with the Arabic term
            needs_arabic.append(name)
        classes[str(index)] = {
            'label_en': name,
            'label_ar': label_ar,
            'mapped_mo7_11': previous.get('mapped_mo7_11'),
        }
    return {'model_id': 'loki_31_seg', 'classes': classes}, needs_arabic


def main(argv):
    weights = Path(argv[1]) if len(argv) > 1 else DEFAULT_WEIGHTS
    config = Path(argv[2]) if len(argv) > 2 else DEFAULT_CONFIG
    if not weights.is_file():
        print(f'Weights not found: {weights}', file=sys.stderr)
        return 1
    names = read_model_names(weights)
    existing = None
    if config.is_file():
        try:
            existing = json.loads(config.read_text(encoding='utf-8-sig'))
        except ValueError:
            print(f'Existing {config} is not valid JSON; it will be rebuilt.', file=sys.stderr)
    data, needs_arabic = build(names, existing)
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote {len(names)} classes to {config}')
    if needs_arabic:
        print('Classes still using the English placeholder in label_ar (edit the JSON):')
        for name in needs_arabic:
            print(f'  - {name}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
