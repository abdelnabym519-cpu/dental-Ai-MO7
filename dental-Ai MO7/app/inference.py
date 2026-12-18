import ast
import json
import time
from functools import lru_cache

import numpy as np
import onnxruntime as ort
from PIL import Image

from .config import CLASS_LABELS, IMAGE_SIZE, MODEL_PATH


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
    channels = 4 + len(names)
    if pred.ndim != 2:
        raise ValueError('Expected a YOLO detection output with batch size 1.')
    if pred.shape[0] == channels:
        pred = pred.T
    elif pred.shape[1] != channels:
        raise ValueError('Output shape does not match YOLO11 detection and model class metadata.')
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
                 label=CLASS_LABELS.get(names[ids[i]], names[ids[i]]),
                 confidence=float(scores[i]),
                 box=dict(zip(('x1', 'y1', 'x2', 'y2'), map(float, boxes[i])))) for i in selected]


class Detector:
    def __init__(self, path=MODEL_PATH):
        if not path.is_file():
            raise FileNotFoundError(f'Model not found: {path}. Place best.onnx in the model folder.')
        self.session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
        self.names = read_names(self.session.get_modelmeta().custom_metadata_map)
        inputs = self.session.get_inputs()
        if len(inputs) != 1 or inputs[0].type != 'tensor(float)':
            raise ValueError('Expected one float32 YOLO image input.')
        shape = inputs[0].shape
        if len(shape) != 4 or any(isinstance(v, int) and v != expected for v, expected in zip(shape, (1, 3, 640, 640))):
            raise ValueError('Expected NCHW input shape [1, 3, 640, 640].')
        self.input_name = inputs[0].name

    def analyze(self, image, confidence, iou):
        tensor, transform = letterbox(image)
        start = time.perf_counter()
        output = self.session.run(None, {self.input_name: tensor})[0]
        elapsed = (time.perf_counter() - start) * 1000
        return postprocess(output, self.names, *image.size, transform, confidence, iou), elapsed


@lru_cache(maxsize=1)
def get_detector():
    return Detector()
