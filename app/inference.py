import ast
import gc
import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from .config import (CACHE_DIR, CANONICAL_MODEL_IDS, IMAGE_SIZE, MODEL_PATH, ROOT,
                     discover_models, label_for, load_classes_file)


def read_names(metadata):
    raw = metadata.get('names')
    if not raw:
        raise ValueError('ONNX model metadata must contain class names in "names".')
    try:
        try:
            names = json.loads(raw)
        except json.JSONDecodeError:
            names = ast.literal_eval(raw)
        if isinstance(names, dict):
            pairs = sorted((int(k), v) for k, v in names.items())
            if [k for k, _ in pairs] != list(range(len(pairs))):
                raise ValueError('Class indices must be contiguous from zero.')
            names = [v for _, v in pairs]
        if not isinstance(names, list) or not names or not all(isinstance(n, str) and n for n in names):
            raise ValueError('Invalid class names.')
        return names
    except (SyntaxError, TypeError, ValueError) as exc:
        raise ValueError('Invalid ONNX class names metadata.') from exc


def resolve_names(names, count):
    """Fit class names to the dynamic class count from the output shape, padding gaps."""
    names = list(names or [])
    return (names + [f'class_{i}' for i in range(len(names), count)])[:count]


def class_count_from_shape(shape, extra_channels=0):
    """Dynamic YOLO class count: output [1, 4 + classes (+ mask coeffs), anchors] -> classes."""
    dims = [d for d in shape[-2:] if isinstance(d, int)]
    return min(dims) - 4 - extra_channels if len(dims) == 2 and min(dims) > 4 + extra_channels else None


def letterbox(image, size=IMAGE_SIZE):
    """size: square side or (width, height) of the model input."""
    tw, th = (size, size) if isinstance(size, int) else size
    w, h = image.size
    scale = min(tw / w, th / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = image.resize((nw, nh), Image.Resampling.BILINEAR)
    left, top = (tw - nw) // 2, (th - nh) // 2
    canvas = Image.new('RGB', (tw, th), (114, 114, 114))
    canvas.paste(resized, (left, top))
    tensor = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    return tensor, (left, top, nw / w, nh / h)


def nms(boxes, scores, threshold):
    """Greedy NMS; ties preserve input order, suppression is strictly above IoU."""
    order = np.argsort(-scores, kind='stable')
    kept = []
    while order.size:
        i = int(order[0]); kept.append(i)
        rest = order[1:]
        if not rest.size:
            break
        lt = np.maximum(boxes[i, :2], boxes[rest, :2])
        rb = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        wh = np.maximum(rb - lt, 0)
        inter = wh[:, 0] * wh[:, 1]
        a = np.prod(np.maximum(boxes[i, 2:] - boxes[i, :2], 0))
        b = np.prod(np.maximum(boxes[rest, 2:] - boxes[rest, :2], 0), axis=1)
        iou = inter / np.maximum(a + b - inter, 1e-9)
        order = rest[iou <= threshold]
    return kept


def rle_encode(mask):
    """COCO-style row-major RLE: {"size": [h, w], "counts": runs starting with a zero run}."""
    flat = np.asarray(mask, dtype=np.uint8).ravel()
    h, w = np.asarray(mask).shape[:2]
    counts = []
    if flat.size:
        boundaries = np.flatnonzero(np.diff(flat)) + 1
        runs = np.diff(np.concatenate(([0], boundaries, [flat.size])))
        counts = [int(value) for value in runs]
        if int(flat[0]) == 1:
            counts = [0] + counts
    return {'size': [int(h), int(w)], 'counts': counts}


def unletterbox_mask(mask, transform, input_wh, orig_wh):
    """Map a proto-resolution mask back to the original image size (undo the letterbox)."""
    tw, th = input_wh
    width, height = orig_wh
    left, top, sx, sy = transform
    nw, nh = max(1, round(width * sx)), max(1, round(height * sy))
    canvas = Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255).resize((tw, th), Image.Resampling.NEAREST)
    crop = canvas.crop((left, top, left + nw, top + nh)).resize((width, height), Image.Resampling.NEAREST)
    return np.asarray(crop) > 127


def _detection_masks(proto, coeffs, transform, input_wh, orig_wh):
    """Combine mask coefficients with the proto output; return one RLE mask per detection."""
    p = np.asarray(proto)
    if p.ndim == 4:
        p = p[0]
    flat = p.reshape(p.shape[0], -1)
    logits = np.clip(np.asarray(coeffs) @ flat, -30.0, 30.0)
    probs = 1.0 / (1.0 + np.exp(-logits))
    masks = []
    for row in probs:
        proto_mask = row.reshape(p.shape[1], p.shape[2]) > 0.5
        masks.append(rle_encode(unletterbox_mask(proto_mask, transform, input_wh, orig_wh)))
    return masks


def postprocess(output, names, width, height, transform, confidence, iou,
                proto=None, mask_channels=32, input_wh=None):
    pred = np.asarray(output)
    if pred.ndim == 3 and pred.shape[0] == 1:
        pred = pred[0]
    if pred.ndim != 2:
        raise ValueError('Expected a YOLO detection output with batch size 1.')
    extra = mask_channels if proto is not None else 0
    # Orient to [anchors, 4 + classes + mask coefficients]; the class count comes from the shape.
    expected = 4 + len(names) + extra if names is not None else None
    if expected is not None and pred.shape[0] == expected and pred.shape[1] != expected:
        pred = pred.T
    elif expected is None or (pred.shape[0] != expected and pred.shape[1] != expected):
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T
    count = pred.shape[1] - 4 - extra
    if count < 1:
        raise ValueError('Output shape does not match a YOLO detection output.')
    names = resolve_names(names, count)
    pred = pred[np.isfinite(pred).all(axis=1)]
    if not len(pred):
        return []
    coeffs_all = pred[:, 4 + count:4 + count + extra] if extra else None
    ids = np.argmax(pred[:, 4:4 + count], axis=1)
    scores = pred[np.arange(len(pred)), ids + 4]
    keep = scores >= confidence
    pred, ids, scores = pred[keep], ids[keep], scores[keep]
    if extra:
        coeffs_all = coeffs_all[keep]
    if not len(pred):
        return []
    xywh = pred[:, :4]
    boxes = np.concatenate((xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2), axis=1)
    left, top, sx, sy = transform
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - left) / sx, 0, width)
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - top) / sy, 0, height)
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes, ids, scores = boxes[valid], ids[valid], scores[valid]
    if extra:
        coeffs_all = coeffs_all[valid]
    selected = []
    for cls in np.unique(ids):
        indices = np.flatnonzero(ids == cls)
        selected.extend(indices[nms(boxes[indices], scores[indices], iou)])
    selected.sort(key=lambda i: (-float(scores[i]), int(i)))
    masks = None
    if extra:
        masks = _detection_masks(proto, coeffs_all[selected], transform,
                                 input_wh or (width, height), (width, height))
    results = []
    for j, i in enumerate(selected):
        results.append(dict(class_id=int(ids[i]), class_name=names[ids[i]],
                            label=label_for(names[ids[i]]),
                            confidence=float(scores[i]),
                            box=dict(zip(('x1', 'y1', 'x2', 'y2'), map(float, boxes[i]))),
                            **({'mask': masks[j]} if masks is not None else {})))
    return results


class Detector:
    """One YOLO ONNX detection model on CPUExecutionProvider."""

    def __init__(self, path=MODEL_PATH, *, model_id=None, model_name=None, class_prefix='',
                 classes_override=None, classes_file=None, session=None):
        self.path = Path(path)
        self.model_id = model_id or CANONICAL_MODEL_IDS.get(self.path.name, self.path.stem)
        self.model_name = model_name or self.model_id
        self.class_prefix = class_prefix or ''
        if self.class_prefix and self.class_prefix[-1].isalnum():
            self.class_prefix += '_'  # keep namespacing readable: 'mo7' -> 'mo7_caries'
        self.warnings = []
        if session is None:
            if not self.path.is_file():
                raise FileNotFoundError(f'Model not found: {self.path}. Place best.onnx in the model folder.')
            session = ort.InferenceSession(str(self.path), providers=['CPUExecutionProvider'])
        self.session = session
        inputs = session.get_inputs()
        if len(inputs) != 1 or inputs[0].type != 'tensor(float)':
            raise ValueError('Expected one float32 YOLO image input.')
        shape = inputs[0].shape
        if len(shape) != 4 or (isinstance(shape[0], int) and shape[0] != 1) or (isinstance(shape[1], int) and shape[1] != 3):
            raise ValueError('Expected NCHW image input [1, 3, height, width].')
        self.input_size = (shape[3] if isinstance(shape[3], int) and shape[3] > 0 else IMAGE_SIZE,
                           shape[2] if isinstance(shape[2], int) and shape[2] > 0 else IMAGE_SIZE)
        self.input_name = inputs[0].name
        outputs = session.get_outputs()
        if not outputs or len(outputs[0].shape) != 3:
            raise ValueError('Expected one YOLO detection output shaped [1, 4 + classes, anchors].')
        self.output_shape = tuple(outputs[0].shape)
        self.seg = len(outputs) >= 2 and len(outputs[1].shape) == 4
        self.mask_channels = (outputs[1].shape[1] if self.seg and isinstance(outputs[1].shape[1], int) else 32)
        self.proto_name = outputs[1].name if self.seg else None
        self.classes_override = tuple(classes_override) if classes_override is not None else None
        self.file_names, self.file_labels, self.file_mapping = None, {}, None
        if classes_file is not None:
            self.file_names, self.file_labels, self.file_mapping = load_classes_file(classes_file)
        try:
            self.metadata_names = read_names(session.get_modelmeta().custom_metadata_map)
        except ValueError as exc:
            self.metadata_names = None
            self._warn(str(exc))
        self.names_verified = self.metadata_names is not None and (
            self.file_names is None or self.metadata_names == self.file_names)
        if self.file_names is not None and self.metadata_names is not None and not self.names_verified:
            self._warn(f'"{self.model_id}": config class names differ from ONNX metadata; '
                       'ONNX names are used for labels.')
        self.names = self._resolve_names(
            class_count_from_shape(self.output_shape, self.mask_channels if self.seg else 0))

    def _warn(self, message):
        if message not in self.warnings:
            self.warnings.append(message)

    def _resolve_names(self, count):
        base = self.classes_override if self.classes_override is not None else (
            self.metadata_names if self.metadata_names is not None else self.file_names)
        if count is None:
            names = list(base or [])
        elif base is not None and len(base) == count:
            names = list(base)
        elif base is not None:
            self._warn(f'"{self.model_id}" provides {len(base)} class names but the output has '
                       f'{count} classes; names were adjusted to fit.')
            names = resolve_names(base, count)
        else:
            self._warn(f'"{self.model_id}" has no usable class names; generated names are used.')
            names = resolve_names((), count)
        return [self.class_prefix + name for name in names]

    def analyze(self, image, confidence, iou):
        tensor, transform = letterbox(image, self.input_size)
        start = time.perf_counter()
        outputs = self.session.run(None, {self.input_name: tensor})
        elapsed = (time.perf_counter() - start) * 1000
        output = outputs[0]
        proto = outputs[1] if self.seg and len(outputs) > 1 else None
        self.names = self._resolve_names(
            class_count_from_shape(np.asarray(output).shape, self.mask_channels if proto is not None else 0))
        detections = postprocess(output, self.names, *image.size, transform, confidence, iou,
                                 proto=proto, mask_channels=self.mask_channels, input_wh=self.input_size)
        for detection in detections:
            raw = detection['class_name'][len(self.class_prefix):] if self.class_prefix else detection['class_name']
            label = self.file_labels.get(raw) or label_for(raw)
            if label != raw:
                detection['label'] = label
            if self.file_mapping is not None:
                detection['mapped_mo7_11'] = self.file_mapping.get(raw)
        return detections, elapsed


def _cpu_session(path, providers=None):
    return ort.InferenceSession(path, providers=['CPUExecutionProvider'])


class MultiModelDetector:
    """Runs several YOLO ONNX models on one image, caching each InferenceSession per model file.

    Lazy specs load their session on first use and release it again when the runner
    switches to another lazy model (max_lazy_sessions is the tight-memory policy).
    """

    def __init__(self, specs=None, session_factory=None, discovery_warnings=None,
                 cache_dir=None, max_lazy_sessions=1):
        if specs is None:
            specs, discovery_warnings = discover_models()
        self.specs = list(specs)
        self.discovery_warnings = list(discovery_warnings or ())
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.max_lazy_sessions = max(1, int(max_lazy_sessions))
        self._factory = session_factory or _cpu_session
        self._sessions, self._units, self._status = {}, {}, {}
        self._lazy_loaded = []
        self._by_id = {spec.id: spec for spec in self.specs}
        for spec in self.specs:
            self._load(spec)

    @staticmethod
    def _display(path):
        if path is None:
            return '(none)'
        try:
            return str(Path(path).relative_to(ROOT))
        except ValueError:
            return str(path)

    def _load(self, spec):
        if spec.no_weights:
            self._status[spec.id] = ('no_weights', 'No trained weights; needs a dedicated model')
            return
        if not spec.enabled:
            self._status[spec.id] = ('disabled', None)
            return
        if spec.derived:
            source = self._by_id.get(spec.source_model)
            if source is None:
                self._status[spec.id] = ('error', f'Unknown source model "{spec.source_model}".')
                return
            if source.file is None or not source.file.is_file():
                self._status[spec.id] = ('missing', f'Model file not found: {self._display(source.file)}')
                return
            self._status[spec.id] = ('lazy', None)  # runs through the source model's session
            return
        if spec.file is None or not spec.file.is_file():
            self._status[spec.id] = ('missing', f'Model file not found: {self._display(spec.file)}')
            return
        if spec.lazy_load:
            self._status[spec.id] = ('lazy', None)  # session loads on first use
            return
        error = self._load_session(spec)
        self._status[spec.id] = ('error', error) if error else ('loaded', None)

    def _load_session(self, spec):
        if spec.file is None:
            return 'no model file'
        try:
            key = spec.file.resolve()
            if key not in self._sessions:
                self._sessions[key] = self._factory(str(spec.file), providers=[spec.provider])
            self._units[spec.id] = Detector(spec.file, model_id=spec.id, model_name=spec.name,
                                            class_prefix=spec.class_prefix,
                                            classes_override=spec.classes_override,
                                            classes_file=spec.classes_file,
                                            session=self._sessions[key])
            return None
        except Exception as exc:  # skip incompatible models gracefully
            return f'{type(exc).__name__}: {exc}'

    def _ensure_loaded(self, spec):
        error = self._load_session(spec)
        if error:
            self._status[spec.id] = ('error', error)
            return False
        self._status[spec.id] = ('loaded', None)
        self._lazy_loaded.append(spec.id)
        self._release_lazy(keep=self.max_lazy_sessions)
        return True

    def _release_lazy(self, keep):
        evicted = []
        while len(self._lazy_loaded) > keep:
            victim = self._lazy_loaded.pop(0)
            self._units.pop(victim, None)
            self._status[victim] = ('lazy', None)
            evicted.append(victim)
        if evicted:
            for key in [k for k in list(self._sessions)
                        if not any(u.path.resolve() == k for u in self._units.values())]:
                self._sessions.pop(key, None)
            gc.collect()

    def _select(self, model_ids):
        if model_ids is None:
            return [spec for spec in self.specs if spec.enabled
                    and self._status.get(spec.id, ('',))[0] not in ('missing', 'disabled', 'no_weights')]
        wanted = list(dict.fromkeys(model_ids))
        unknown = [model_id for model_id in wanted if model_id not in self._by_id]
        if unknown:
            raise ValueError('Unknown model id(s): ' + ', '.join(unknown))
        return [self._by_id[model_id] for model_id in wanted]

    def analyze(self, image, confidence, iou, model_ids=None):
        selection = self._select(model_ids)
        ctx = {'parts': {}}
        detections, classes, reports, per_model_ms = [], [], [], {}
        for spec in selection:
            part = self._run_spec(spec, image, confidence, iou, ctx)
            report = part['report']
            reports.append(report)
            if report['status'] == 'ok':
                detections.extend(part['detections'])
                for name in part['names']:
                    if name not in classes:
                        classes.append(name)
            if part['elapsed'] is not None:
                per_model_ms[spec.id] = part['elapsed']
        return dict(classes=classes, detections=detections, models=reports,
                    timings_ms=sum(per_model_ms.values()), per_model_ms=per_model_ms)

    @staticmethod
    def _part(detections, names, spec, status, warning, elapsed):
        return dict(detections=detections, names=names, elapsed=elapsed,
                    report=dict(model_id=spec.id, model_name=spec.name, status=status,
                                warning=warning, detections=len(detections), timings_ms=elapsed))

    def _run_spec(self, spec, image, confidence, iou, ctx):
        if spec.derived:
            return self._run_derived(spec, image, confidence, iou, ctx)
        cached_part = ctx['parts'].get(spec.id)
        if cached_part is not None:  # already ran this request (e.g. via a derived model)
            return self._part(cached_part['detections'], cached_part['names'], spec,
                              cached_part['report']['status'], cached_part['report']['warning'], 0.0)
        status, warning = self._status.get(spec.id, ('error', 'unknown model'))
        if spec.id not in self._units and status == 'lazy':
            self._ensure_loaded(spec)
            status, warning = self._status[spec.id]
        if spec.id not in self._units:
            return self._part([], [], spec, status, warning, None)
        if spec.lazy_load and spec.id in self._lazy_loaded:
            self._lazy_loaded.remove(spec.id)
            self._lazy_loaded.append(spec.id)  # most recently used
        key = self._cache_key(image, spec, confidence, iou)
        cached = self._cache_get(key) if self.cache_dir is not None else None
        if cached is not None:
            return cached
        unit = self._units[spec.id]
        try:
            found, elapsed = unit.analyze(image, confidence, iou)
        except Exception as exc:
            return self._part([], [], spec, 'error', f'{type(exc).__name__}: {exc}', None)
        for detection in found:
            detection['model_id'], detection['model_name'] = spec.id, spec.name
        part = self._part(found, list(unit.names), spec, 'ok', '; '.join(unit.warnings) or None, elapsed)
        if self.cache_dir is not None:
            self._cache_put(key, part)
        ctx['parts'][spec.id] = part
        return part

    def _run_derived(self, spec, image, confidence, iou, ctx):
        source = self._by_id.get(spec.source_model)
        if source is None:
            return self._part([], [], spec, 'error', f'Unknown source model "{spec.source_model}".', None)
        source_part = self._run_spec(source, image, confidence, iou, ctx)
        if source_part['report']['status'] != 'ok':
            return self._part([], [], spec, source_part['report']['status'],
                              source_part['report']['warning'], None)
        key = self._cache_key(image, spec, confidence, iou)
        cached = self._cache_get(key) if self.cache_dir is not None else None
        if cached is not None:
            return cached
        keep = set(spec.class_filter)
        found = [dict(detection, model_id=spec.id, model_name=spec.name)
                 for detection in source_part['detections'] if detection['class_id'] in keep]
        part = self._part(found, source_part['names'], spec, 'ok', None, source_part['elapsed'])
        if self.cache_dir is not None:
            self._cache_put(key, part)
        ctx['parts'][spec.id] = part
        return part

    def _cache_key(self, image, spec, confidence, iou):
        digest = hashlib.sha256()
        digest.update(f'{image.mode}{image.size}'.encode('utf-8'))
        digest.update(image.tobytes())
        if spec.derived:
            fingerprint = f'source:{spec.source_model}:{spec.class_filter}'
        else:
            stat = spec.file.stat() if spec.file is not None and spec.file.is_file() else None
            fingerprint = f'{stat.st_size}:{stat.st_mtime_ns}' if stat else 'missing'
        digest.update(f'|{spec.id}:{fingerprint}'.encode('utf-8'))
        digest.update(f'|{confidence:.6f}|{iou:.6f}'.encode('utf-8'))
        return digest.hexdigest()

    def _cache_get(self, key):
        try:
            part = json.loads((self.cache_dir / f'{key}.json').read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return None
        if not isinstance(part, dict) or 'detections' not in part or 'report' not in part:
            return None
        part['elapsed'] = 0.0
        part['report']['timings_ms'] = 0.0
        return part

    def _cache_put(self, key, part):
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            (self.cache_dir / f'{key}.json').write_text(json.dumps(part, ensure_ascii=False), encoding='utf-8')
        except OSError:
            pass

    def report(self):
        items = []
        for spec in self.specs:
            unit = self._units.get(spec.id)
            if unit is not None:
                status, warning = 'loaded', ('; '.join(unit.warnings) or None)
                names = list(unit.names)
                count = class_count_from_shape(unit.output_shape, unit.mask_channels if unit.seg else 0)
                names_verified = bool(unit.names_verified)
            else:
                status, warning = self._status[spec.id]
                names, count, names_verified = self._names_for_report(spec), None, False
            if spec.derived:
                count = len(spec.class_filter)
            elif spec.no_weights:
                count = 0
            item = dict(id=spec.id, name=spec.name,
                        file=spec.file.name if spec.file is not None else '',
                        enabled=spec.enabled and status not in ('missing', 'disabled', 'no_weights'),
                        status=status, warning=warning, classes=names,
                        class_count=count if count is not None else len(names),
                        provider=spec.provider, lazy_load=spec.lazy_load,
                        research_only=spec.research_only, derived=spec.derived,
                        names_verified=names_verified)
            if spec.derived:
                item['source_model'] = spec.source_model
            items.append(item)
        return dict(models=items, warnings=list(self.discovery_warnings))

    def _names_for_report(self, spec):
        """Best-effort class names before the session loads (config, manifest, or source)."""
        if spec.derived:
            source = self._by_id.get(spec.source_model)
            if source is None:
                return []
            unit = self._units.get(source.id)
            names = list(unit.names) if unit is not None else self._names_for_report(source)
            keep = set(spec.class_filter)
            return [name for i, name in enumerate(names) if i in keep]
        if spec.classes_file is not None:
            try:
                return list(load_classes_file(spec.classes_file)[0])
            except (OSError, ValueError):
                return []
        return list(spec.classes_override or ())


@lru_cache(maxsize=1)
def get_detector():
    return Detector()


@lru_cache(maxsize=1)
def get_multi_detector():
    return MultiModelDetector(cache_dir=CACHE_DIR)
