"""Tests for the new MO7 platform API endpoints (quality, xai, chart, compare,
batch, analytics, history, dashboard, evaluations, assistant, extended PDF)."""
import base64
import io
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app.main as main
from app.analytics_store import AnalyticsStore
from app.config import ModelSpec
from app.inference import MultiModelDetector

ROOT = Path(__file__).resolve().parents[1]
app = main.app
client = TestClient(app, headers={'x-api-key': 'key'})


class FakeValue:
    def __init__(self, shape, name='images', type='tensor(float)'):
        self.shape, self.name, self.type = shape, name, type


class FakeMeta:
    def __init__(self, custom_metadata_map):
        self.custom_metadata_map = custom_metadata_map


class FakeSession:
    """Canned YOLO session: one confident box per class, output [1, 4 + nc, 8400]."""

    def __init__(self, names, conf=0.9):
        self.names = list(names)
        self.nc = len(self.names)
        self.conf = conf

    def get_modelmeta(self):
        return FakeMeta({'names': json.dumps({str(i): n for i, n in enumerate(self.names)})})

    def get_inputs(self):
        return [FakeValue([1, 3, 640, 640])]

    def get_outputs(self):
        return [FakeValue([1, 4 + self.nc, 8400], name='output0')]

    def run(self, output_names, feed):
        out = np.zeros((1, 4 + self.nc, 8400), dtype=np.float32)
        for i in range(self.nc):
            out[0, :, i] = [320, 320, 100, 100] + [self.conf if j == i else 0.0 for j in range(self.nc)]
        return [out]


def build_multi(tmp_path, names=('caries',), conf=0.9):
    (tmp_path / 'best.onnx').touch()
    specs = [ModelSpec('mo7_core', 'MO7 Core', tmp_path / 'best.onnx')]
    session = FakeSession(names, conf=conf)
    return MultiModelDetector(specs, session_factory=lambda p, providers=None: session)


def _png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, 'PNG')
    return buf.getvalue()


def _detection(name='caries', confidence=0.9, box=(4, 4, 24, 24), **extra):
    d = {'class_id': 0, 'class_name': name, 'label': name, 'confidence': confidence,
         'box': dict(x1=box[0], y1=box[1], x2=box[2], y2=box[3]),
         'model_id': 'mo7_core', 'model_name': 'MO7 Core'}
    d.update(extra)
    return d


@pytest.fixture()
def isolated_store(tmp_path, monkeypatch):
    store = AnalyticsStore(tmp_path / 'platform.db')
    monkeypatch.setattr(main, '_store', store)
    return store


def test_post_quality_returns_score_and_guidance():
    response = client.post('/quality', files={
        'file': ('q.png', _png_bytes(Image.new('RGB', (300, 300), (128, 128, 128))), 'image/png')})
    assert response.status_code == 200
    data = response.json()
    assert set(data) == {'score', 'blur_variance', 'brightness', 'contrast', 'width', 'height',
                         'warnings', 'guidance'}
    assert data['width'] == 300 and 0 <= data['score'] <= 100
    assert isinstance(data['guidance'], list)


def test_post_quality_rejects_garbage():
    response = client.post('/quality', files={'file': ('bad.png', b'A' * 200 + b'GARBAGE', 'image/png')})
    assert response.status_code == 400


def test_post_xai_heatmap_returns_overlay_and_anomalies():
    image = _png_bytes(Image.new('RGB', (64, 64), (200, 200, 200)))
    body = {'image_base64': 'data:image/png;base64,' + base64.b64encode(image).decode(),
            'detections': [_detection(confidence=0.2)]}
    response = client.post('/xai/heatmap', json=body)
    assert response.status_code == 200
    data = response.json()
    assert set(data) == {'overlay_base64', 'width', 'height', 'detections_covered', 'anomalies'}
    assert data['overlay_base64'].startswith('data:image/png;base64,')
    assert data['width'] == 64 and data['detections_covered'] == 1
    assert isinstance(data['anomalies'], list)


def test_post_chart_fdi_maps_tooth():
    body = {'detections': [_detection(box=(40, 30, 140, 130))], 'width': 320, 'height': 240}
    response = client.post('/chart/fdi', json=body)
    assert response.status_code == 200
    data = response.json()
    assert data['approximate'] is True
    assert '14' in data['teeth']
    assert data['teeth']['14']['status'] == 'needs_review'


def test_post_compare_identical_unchanged():
    payload = {'filename': 'a.png', 'width': 100, 'height': 100,
               'detections': [_detection(confidence=0.8, box=(10, 10, 30, 30))]}
    response = client.post('/compare', json={'baseline': payload, 'follow_up': payload})
    assert response.status_code == 200
    data = response.json()
    assert len(data['unchanged_findings']) == 1 and data['new_findings'] == []
    assert 'ثابت' in data['summary_ar']


def test_post_batch_processes_images(tmp_path, monkeypatch):
    store = AnalyticsStore(tmp_path / 'batch.db')
    monkeypatch.setattr(main, '_store', store)
    monkeypatch.setattr(main, '_batch_queue',
                        __import__('app.batch_queue', fromlist=['BatchQueue']).BatchQueue(
                            store, main._analyze_batch_item))
    monkeypatch.setattr(main, 'get_multi_detector', lambda: build_multi(tmp_path))
    files = [('files', ('a.png', _png_bytes(Image.new('RGB', (16, 16), (200, 200, 200))), 'image/png')),
             ('files', ('b.png', _png_bytes(Image.new('RGB', (16, 16), (50, 50, 50))), 'image/png'))]
    response = client.post('/batch', files=files, data={'models': 'mo7_core'})
    assert response.status_code == 200
    job_id = response.json()['job_id']
    assert response.json()['total'] == 2
    job = {}
    for _ in range(50):
        job = client.get(f'/batch/{job_id}').json()
        if job['status'] != 'running':
            break
        time.sleep(0.1)
    assert job['status'] == 'done' and job['done'] == 2
    assert all(item['status'] == 'done' for item in job['items'])
    assert job['items'][0]['result']['detections'][0]['class_name'] == 'caries'
    assert len(client.get(f'/batch/{job_id}').json()['items']) == 2


def test_post_batch_limits_files(tmp_path, monkeypatch):
    monkeypatch.setattr(main, '_store', AnalyticsStore(tmp_path / 'batch.db'))
    files = [('files', (f'{i}.png', _png_bytes(Image.new('RGB', (8, 8), (i, i, i))), 'image/png'))
             for i in range(21)]
    response = client.post('/batch', files=files)
    assert response.status_code == 413 and '20' in response.json()['detail']


def test_history_and_analytics_record_analyze(tmp_path, monkeypatch, isolated_store):
    monkeypatch.setattr(main, 'get_multi_detector', lambda: build_multi(tmp_path, conf=0.06))
    response = client.post('/analyze', files={
        'file': ('t.png', _png_bytes(Image.new('RGB', (32, 32), (200, 200, 200))), 'image/png')},
        data={'models': 'mo7_core', 'confidence': 0.05})
    assert response.status_code == 200
    history = client.get('/history').json()
    assert len(history) == 1
    assert history[0]['width'] == 32 and history[0]['filename'] == 't.png'
    analytics = client.get('/analytics').json()
    assert analytics['total_analyses'] == 1 and analytics['total_detections'] == 1
    assert analytics['requiring_review'] == 1  # low-confidence anomaly flag


def test_models_dashboard_shape():
    data = client.get('/models/dashboard').json()
    assert set(data) == {'models', 'warnings', 'runtime'}
    assert data['runtime']['provider'] == 'CPUExecutionProvider'
    assert len(data['models']) >= 14
    core = next(m for m in data['models'] if m['id'] == 'mo7_core')
    assert core['status'] in ('loaded', 'ok', 'missing') and core['class_count'] >= 1
    assert set(core) >= {'id', 'name', 'status', 'fingerprint', 'avg_latency_ms'}


def test_evaluations_empty_honest_note():
    response = client.get('/evaluations')
    assert response.status_code == 200
    data = response.json()
    if not data['ready']:
        assert data['note'] == 'لا توجد بيانات تقييم مرفوعة بعد'


def test_evaluations_compute_from_predictions(tmp_path, monkeypatch):
    monkeypatch.setattr(main, '_store', AnalyticsStore(tmp_path / 'eval.db'))
    body = {'name': 'unit-run', 'iou_threshold': 0.5,
            'predictions': [{'class_name': 'caries', 'confidence': 0.9,
                             'box': dict(x1=10, y1=10, x2=30, y2=30)}],
            'ground_truth': [{'class_name': 'caries', 'box': dict(x1=10, y1=10, x2=30, y2=30)}]}
    response = client.post('/evaluations', json=body)
    assert response.status_code == 200
    metrics = response.json()['metrics']
    assert metrics['precision'] == 1.0 and metrics['recall'] == 1.0
    assert metrics['mAP'] == 1.0


def test_evaluations_reject_invalid_json_payload():
    response = client.post('/evaluations', json={'name': 'bad', 'metrics': 'not-a-dict'})
    assert response.status_code == 422


def test_assistant_ask_grounded():
    analysis = {'detections': [_detection(confidence=0.8)],
                'timings': {'inference_ms': 5, 'total_ms': 6}}
    response = client.post('/assistant/ask', json={'question': 'ما هي الحالات المكتشفة؟',
                                                   'analysis': analysis})
    assert response.status_code == 200
    data = response.json()
    assert data['grounded'] is True
    assert 'caries' in data['answer']
    assert 'تشخيصاً' in data['disclaimer']


def test_report_pdf_extended_sections():
    image_b64 = 'data:image/png;base64,' + base64.b64encode(
        _png_bytes(Image.new('RGB', (40, 30), (180, 180, 180)))).decode()
    body = {'filename': 'extended.png', 'detections': [_detection(confidence=0.91)],
            'models_used': [{'model_id': 'mo7_core', 'model_name': 'MO7 Core', 'status': 'ok'}],
            'timings': {'inference_ms': 1, 'per_model_ms': {'mo7_core': 1}, 'total_ms': 3},
            'image_base64': image_b64, 'original_image_base64': image_b64,
            'model_meta': [{'id': 'mo7_core', 'name': 'MO7 Core', 'version': 'v1',
                            'classes': ['caries']}],
            'chart': {'approximate': True, 'note': 'تقريبي', 'timestamp': 'now', 'teeth': {},
                      'healthy_teeth': []},
            'comparison': {'summary_ar': 'لا تغييرات', 'new_findings': [], 'changed_findings': [],
                           'unchanged_findings': [], 'resolved_findings': []}}
    response = client.post('/report/pdf', json=body)
    assert response.status_code == 200 and response.content.startswith(b'%PDF')
    assert len(response.content) > 1000
