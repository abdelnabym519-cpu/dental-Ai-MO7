import ast
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from .config import (CANONICAL_MODEL_IDS, IMAGE_SIZE, MODEL_PATH,
                     discover_models, label_for)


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


def class_count_from_shape(shape):
    """Dynamic YOLO class count: output [1, 4 + classes, anchors] -> classes."""
    dims = [d for d in shape[-2:] if isinstance(d, int)]
    return min(dims) - 4 if len(dims) == 2 and min(dims) > 4 else None


def letterbox(image):
    w, h = image.size
    scale = min(IMAGE_SIZE / w, IMAGE_SIZE / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = image.resize((nw, nh), Image.Resampling.BILINEAR)
    left, top = (IMAGE_SIZE - nw) // 2, (IMAGE_SIZE - nh) // 2
    canvas = Image.new('RGB', (IMAGE_SIZE, IMAGE_SIZE), (114, 114, 114))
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


def postprocess(output, names, width, height, transform, confidence, iou):
    pred = np.asarray(output)
    if pred.ndim == 3 and pred.shape[0] == 1:
        pred = pred[0]
    if pred.ndim != 2:
        raise ValueError('Expected a YOLO detection output with batch size 1.')
    # Orient to [anchors, 4 + classes]; the class count comes from the output shape.
    expected = 4 + len(names) if names is not None else None
    if expected is not None and pred.shape[0] == expected and pred.shape[1] != expected:
        pred = pred.T
    elif expected is None or (pred.shape[0] != expected and pred.shape[1] != expected):
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T
    count = pred.shape[1] - 4
    if count < 1:
        raise ValueError('Output shape does not match a YOLO detection output.')
    names = resolve_names(names, count)
    pred = pred[np.isfinite(pred).all(axis=1)]
    if not len(pred):
        return []
    ids = np.argmax(pred[:, 4:], axis=1)
    scores = pred[np.arange(len(pred)), ids + 4]
    mask = scores >= confidence
    pred, ids, scores = pred[mask], ids[mask], scores[mask]
    if not len(pred):
        return []
    xywh = pred[:, :4]
    boxes = np.concatenate((xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2), axis=1)
    left, top, sx, sy = transform
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - left) / sx, 0, width)
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - top) / sy, 0, height)
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes, ids, scores = boxes[valid], ids[valid], scores[valid]
    selected = []
    for cls in np.unique(ids):
        indices = np.flatnonzero(ids == cls)
        selected.extend(indices[nms(boxes[indices], scores[indices], iou)])
    selected.sort(key=lambda i: (-float(scores[i]), int(i)))
    return [dict(class_id=int(ids[i]), class_name=names[ids[i]],
                 label=label_for(names[ids[i]]),
                 confidence=float(scores[i]),
                 box=dict(zip(('x1', 'y1', 'x2', 'y2'), map(float, boxes[i])))) for i in selected]


class Detector:
    """One YOLO ONNX detection model on CPUExecutionProvider."""

    def __init__(self, path=MODEL_PATH, *, model_id=None, model_name=None, class_prefix='',
                 classes_override=None, session=None):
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
        if len(shape) != 4 or any(isinstance(v, int) and v != expected for v, expected in zip(shape, (1, 3, 640, 640))):
            raise ValueError('Expected NCHW input shape [1, 3, 640, 640].')
        self.input_name = inputs[0].name
        outputs = session.get_outputs()
        if not outputs or len(outputs[0].shape) != 3:
            raise ValueError('Expected one YOLO detection output shaped [1, 4 + classes, anchors].')
        self.output_shape = tuple(outputs[0].shape)
        self.classes_override = tuple(classes_override) if classes_override is not None else None
        try:
            self.metadata_names = read_names(session.get_modelmeta().custom_metadata_map)
        except ValueError as exc:
            self.metadata_names = None
            self._warn(str(exc))
        self.names = self._resolve_names(class_count_from_shape(self.output_shape))

    def _warn(self, message):
        if message not in self.warnings:
            self.warnings.append(message)

    def _resolve_names(self, count):
        base = self.classes_override if self.classes_override is not None else self.metadata_names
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
        tensor, transform = letterbox(image)
        start = time.perf_counter()
        output = self.session.run(None, {self.input_name: tensor})[0]
        elapsed = (time.perf_counter() - start) * 1000
        self.names = self._resolve_names(class_count_from_shape(np.asarray(output).shape))
        detections = postprocess(output, self.names, *image.size, transform, confidence, iou)
        if self.class_prefix:
            for detection in detections:
                raw = detection['class_name'][len(self.class_prefix):]
                label = label_for(raw)
                if label != raw:
                    detection['label'] = label
        return detections, elapsed


def _cpu_session(path, providers=None):
    return ort.InferenceSession(path, providers=['CPUExecutionProvider'])


class MultiModelDetector:
    """Runs several YOLO ONNX models on one image, caching each InferenceSession per model file."""

    def __init__(self, specs=None, session_factory=None, discovery_warnings=None):
        if specs is None:
            specs, discovery_warnings = discover_models()
        self.specs = list(specs)
        self.discovery_warnings = list(discovery_warnings or ())
        self._factory = session_factory or _cpu_session
        self._sessions, self._units, self._status = {}, {}, {}
        for spec in self.specs:
            self._load(spec)

    def _load(self, spec):
        if not spec.enabled:
            self._status[spec.id] = ('disabled', None)
            return
        if not spec.file.is_file():
            self._status[spec.id] = ('missing', f'Model file not found: {spec.file.name}')
            return
        try:
            key = spec.file.resolve()
            if key not in self._sessions:
                self._sessions[key] = self._factory(str(spec.file), providers=['CPUExecutionProvider'])
            self._units[spec.id] = Detector(spec.file, model_id=spec.id, model_name=spec.name,
                                            class_prefix=spec.class_prefix,
                                            classes_override=spec.classes_override,
                                            session=self._sessions[key])
        except Exception as exc:  # skip incompatible models gracefully
            self._status[spec.id] = ('error', f'{type(exc).__name__}: {exc}')

    def _select(self, model_ids):
        if model_ids is None:
            return [spec for spec in self.specs if spec.enabled]
        by_id = {spec.id: spec for spec in self.specs}
        wanted = list(dict.fromkeys(model_ids))
        unknown = [model_id for model_id in wanted if model_id not in by_id]
        if unknown:
            raise ValueError('Unknown model id(s): ' + ', '.join(unknown))
        return [by_id[model_id] for model_id in wanted]

    def analyze(self, image, confidence, iou, model_ids=None):
        detections, classes, reports, per_model_ms = [], [], [], {}
        for spec in self._select(model_ids):
            unit = self._units.get(spec.id)
            if unit is None:
                status, warning = self._status[spec.id]
                reports.append(dict(model_id=spec.id, model_name=spec.name, status=status,
                                    warning=warning, detections=0, timings_ms=None))
                continue
            try:
                found, elapsed = unit.analyze(image, confidence, iou)
            except Exception as exc:
                reports.append(dict(model_id=spec.id, model_name=spec.name, status='error',
                                    warning=f'{type(exc).__name__}: {exc}', detections=0, timings_ms=None))
                continue
            for detection in found:
                detection['model_id'], detection['model_name'] = spec.id, spec.name
            detections.extend(found)
            for name in unit.names:
                if name not in classes:
                    classes.append(name)
            per_model_ms[spec.id] = elapsed
            reports.append(dict(model_id=spec.id, model_name=spec.name, status='ok',
                                warning='; '.join(unit.warnings) or None,
                                detections=len(found), timings_ms=elapsed))
        return dict(classes=classes, detections=detections, models=reports,
                    timings_ms=sum(per_model_ms.values()), per_model_ms=per_model_ms)

    def report(self):
        items = []
        for spec in self.specs:
            unit = self._units.get(spec.id)
            if unit is not None:
                status, warning = 'loaded', ('; '.join(unit.warnings) or None)
                names, count = list(unit.names), class_count_from_shape(unit.output_shape)
            else:
                status, warning = self._status[spec.id]
                names, count = [], None
            items.append(dict(id=spec.id, name=spec.name, file=spec.file.name, enabled=spec.enabled,
                              status=status, warning=warning, classes=names,
                              class_count=count if count is not None else len(names)))
        return dict(models=items, warnings=list(self.discovery_warnings))


@lru_cache(maxsize=1)
def get_detector():
    return Detector()


@lru_cache(maxsize=1)
def get_multi_detector():
    return MultiModelDetector()
