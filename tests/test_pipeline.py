import io
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app import main
from app.config import (MODEL_DIR, MODELS_MANIFEST, MO7_11_CLASSES, ROOT,
                        ModelSpec, discover_models, load_classes_file)
from app.inference import MultiModelDetector, nms, postprocess, read_names

client = TestClient(app)


class FakeValue:
    def __init__(self, shape, name='images', type='tensor(float)'):
        self.shape, self.name, self.type = shape, name, type


class FakeMeta:
    def __init__(self, custom_metadata_map):
        self.custom_metadata_map = custom_metadata_map


class FakeSession:
    """Canned YOLO session: confident box on anchor 0 (or one per class), output [1, 4 + classes, 8400]."""

    def __init__(self, names, nc=None, score_class=0, all_classes=False, input_hw=(640, 640)):
        self.names = list(names) if names is not None else None
        self.nc = nc if nc is not None else len(self.names or [])
        self.score_class = score_class
        self.all_classes = all_classes
        self.input_hw = input_hw
        self.last_feed = None

    def get_modelmeta(self):
        if self.names is None:
            return FakeMeta({})
        return FakeMeta({'names': json.dumps({str(i): n for i, n in enumerate(self.names)})})

    def get_inputs(self):
        return [FakeValue([1, 3, self.input_hw[0], self.input_hw[1]])]

    def get_outputs(self):
        return [FakeValue([1, 4 + self.nc, 8400], name='output0')]

    def run(self, output_names, feed):
        self.last_feed = feed
        out = np.zeros((1, 4 + self.nc, 8400), dtype=np.float32)
        if self.all_classes:
            for i in range(self.nc):
                out[0, :, i] = [320, 320, 100, 100] + [0.9 if j == i else 0.0 for j in range(self.nc)]
        else:
            out[0, :, 0] = [320, 320, 100, 100] + [0.9 if j == self.score_class else 0.0 for j in range(self.nc)]
        return [out]


def png_bytes(size=(64, 64)):
    buffer = io.BytesIO()
    Image.new('RGB', size).save(buffer, 'PNG')
    return buffer.getvalue()


def build_two(tmp_path):
    """Two working models: a 3-class mo7_core and a 4-class dental_002 with a name prefix."""
    (tmp_path / 'best.onnx').touch()
    (tmp_path / 'dental_002_refined.onnx').touch()
    specs = [ModelSpec('mo7_core', 'MO7 Core', tmp_path / 'best.onnx'),
             ModelSpec('dental_002', 'dental_002', tmp_path / 'dental_002_refined.onnx', class_prefix='d2_')]
    sessions = {'best.onnx': FakeSession(['caries', 'lesion', 'impacted']),
                'dental_002_refined.onnx': FakeSession(['caries', 'cyst', 'bone_loss', 'calculus'])}
    return MultiModelDetector(specs, session_factory=lambda p, providers=None: sessions[Path(p).name])


def test_index():
    response = client.get('/')
    assert response.status_code == 200
    assert 'text/html' in response.headers['content-type']


def test_utf8_filename(tmp_path, monkeypatch):
    (tmp_path / 'best.onnx').touch()
    specs = [ModelSpec('mo7_core', 'mo7_core', tmp_path / 'best.onnx')]
    multi = MultiModelDetector(specs, session_factory=lambda p, providers=None: FakeSession(['caries', 'other', 'third']))
    monkeypatch.setattr(main, 'get_multi_detector', lambda: multi)
    response = client.post('/analyze', files={'file': ('أشعة.png', png_bytes((8, 6)), 'image/png')})
    assert response.status_code == 200
    body = response.json()
    assert body['filename'] == 'أشعة.png'
    assert body['classes'] == ['caries', 'other', 'third']
    assert body['detections'][0]['model_id'] == 'mo7_core'
    assert body['timings']['per_model_ms'].keys() == {'mo7_core'}


def test_nms_is_greedy_per_class_and_scales():
    assert nms(np.array([[0, 0, 10, 10], [1, 1, 9, 9], [20, 20, 30, 30]]),
               np.array([.9, .8, .7]), .35) == [0, 2]
    # Three overlapping predictions: same-class lower confidence suppressed;
    # another class survives, and padding is removed.
    pred = np.array([[320, 320, 200, 100, .9, .1, .0],
                     [320, 320, 200, 100, .8, .1, .0],
                     [320, 320, 200, 100, .1, .95, .0]], dtype=np.float32)
    result = postprocess(pred[None], ['caries', 'cyst', 'other'], 640, 320, (0, 160, 1, 1), .45, .35)
    assert [d['class_name'] for d in result] == ['cyst', 'caries']
    assert result[0]['box'] == {'x1': 220., 'y1': 110., 'x2': 420., 'y2': 210.}


def test_metadata_and_invalid_upload():
    assert read_names({'names': "{0: 'one', 1: 'اثنان', 2: 'three'}"}) == ['one', 'اثنان', 'three']
    assert client.post('/analyze', files={'file': ('bad.png', b'not an image', 'image/png')}).status_code == 400


def test_models_manifest_discovery(tmp_path):
    (tmp_path / 'best.onnx').touch()
    (tmp_path / 'dental_002_refined.onnx').touch()
    manifest = {'models': [
        {'id': 'mo7_core', 'name': 'MO7 الأساسي', 'file': 'best.onnx', 'enabled': True},
        {'id': 'dental_002', 'name': 'النموذج الثاني', 'file': 'dental_002_refined.onnx',
         'enabled': False, 'class_prefix': 'd2_', 'classes_override': ['تسوس', 'كيس']},
        {'id': 'ghost', 'file': 'missing.onnx'},
        {'id': 'mo7_core', 'file': 'best.onnx'},
        {'name': 'no file'},
    ]}
    (tmp_path / 'models.json').write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf-8')
    specs, warnings = discover_models(tmp_path, tmp_path / 'models.json')
    assert [(s.id, s.name) for s in specs] == [('mo7_core', 'MO7 الأساسي'), ('dental_002', 'النموذج الثاني'), ('ghost', 'ghost')]
    assert [s.enabled for s in specs] == [True, False, True]
    assert specs[1].class_prefix == 'd2_' and specs[1].classes_override == ('تسوس', 'كيس')
    assert specs[0].file == tmp_path / 'best.onnx' and all(s.source == 'manifest' for s in specs)
    assert len(warnings) == 2 and any('duplicate' in w for w in warnings) and any('"file"' in w for w in warnings)


def test_auto_discovery_fallback(tmp_path):
    for name in ('best.onnx', 'dental_002_refined.onnx', 'zz_extra.onnx', 'notes.txt'):
        (tmp_path / name).touch()
    specs, warnings = discover_models(tmp_path, tmp_path / 'models.json')
    assert warnings == []
    assert [(s.id, s.source) for s in specs] == [('mo7_core', 'auto'), ('dental_002', 'auto'), ('zz_extra', 'auto')]
    assert all(s.enabled for s in specs)
    (tmp_path / 'models.json').write_text('{broken', encoding='utf-8')
    specs, warnings = discover_models(tmp_path, tmp_path / 'models.json')
    assert [s.id for s in specs] == ['mo7_core', 'dental_002', 'zz_extra']
    assert len(warnings) == 1 and 'manifest' in warnings[0]


def test_dynamic_class_counts():
    def synth(channels, score_class=0):
        out = np.zeros((1, channels, 8400), dtype=np.float32)
        out[0, :, 0] = [320, 320, 100, 100] + [0.9 if i == score_class else 0.0 for i in range(channels - 4)]
        return out

    three = postprocess(synth(7), ['caries', 'lesion', 'impacted'], 640, 640, (0, 0, 1, 1), .45, .35)
    assert [(d['class_id'], d['class_name']) for d in three] == [(0, 'caries')]
    four = postprocess(synth(8), ['a', 'b', 'c', 'd'], 640, 640, (0, 0, 1, 1), .45, .35)
    assert [(d['class_id'], d['class_name']) for d in four] == [(0, 'a')]
    # The class count follows the output shape ([1, 8, 8400] -> 4), not the name list.
    padded = postprocess(synth(8, score_class=3), ['a', 'b', 'c'], 640, 640, (0, 0, 1, 1), .45, .35)
    assert [(d['class_id'], d['class_name']) for d in padded] == [(3, 'class_3')]
    generated = postprocess(synth(7, score_class=2), None, 640, 640, (0, 0, 1, 1), .45, .35)
    assert [(d['class_id'], d['class_name']) for d in generated] == [(2, 'class_2')]


def test_name_collision_avoidance(tmp_path):
    (tmp_path / 'best.onnx').touch()
    (tmp_path / 'dental_002_refined.onnx').touch()
    specs = [ModelSpec('mo7_core', 'MO7', tmp_path / 'best.onnx'),
             ModelSpec('dental_002', 'dental_002', tmp_path / 'dental_002_refined.onnx', class_prefix='d2_')]
    sessions = {'best.onnx': FakeSession(['caries', 'cyst']),
                'dental_002_refined.onnx': FakeSession(['caries', 'cyst'])}
    multi = MultiModelDetector(specs, session_factory=lambda p, providers=None: sessions[Path(p).name])
    outcome = multi.analyze(Image.new('RGB', (640, 640)), .45, .35)
    tagged = [(d['model_id'], d['model_name'], d['class_name'], d['label']) for d in outcome['detections']]
    assert tagged == [('mo7_core', 'MO7', 'caries', 'تسوس'), ('dental_002', 'dental_002', 'd2_caries', 'تسوس')]
    assert outcome['classes'] == ['caries', 'cyst', 'd2_caries', 'd2_cyst']
    assert outcome['detections'][0]['box'] == {'x1': 270.0, 'y1': 270.0, 'x2': 370.0, 'y2': 370.0}


def test_classes_override_and_missing_names(tmp_path):
    (tmp_path / 'best.onnx').touch()
    (tmp_path / 'extra.onnx').touch()
    specs = [ModelSpec('override', 'override', tmp_path / 'best.onnx', classes_override=('تسوس', 'كيس')),
             ModelSpec('bare', 'bare', tmp_path / 'extra.onnx')]
    sessions = {'best.onnx': FakeSession(['meta_a', 'meta_b']), 'extra.onnx': FakeSession(None, nc=2)}
    multi = MultiModelDetector(specs, session_factory=lambda p, providers=None: sessions[Path(p).name])
    outcome = multi.analyze(Image.new('RGB', (64, 64)), .45, .35)
    assert outcome['classes'] == ['تسوس', 'كيس', 'class_0', 'class_1']
    assert outcome['detections'][0]['class_name'] == 'تسوس'
    assert outcome['detections'][1]['class_name'] == 'class_0'
    assert outcome['models'][1]['warning'] and 'names' in outcome['models'][1]['warning']


def test_session_cache_per_model_file(tmp_path):
    (tmp_path / 'best.onnx').touch()
    calls = []

    def factory(path, providers=None):
        calls.append(Path(path).name)
        return FakeSession(['caries'])

    specs = [ModelSpec('a', 'a', tmp_path / 'best.onnx'), ModelSpec('b', 'b', tmp_path / 'best.onnx')]
    multi = MultiModelDetector(specs, session_factory=factory)
    assert calls == ['best.onnx']
    outcome = multi.analyze(Image.new('RGB', (64, 64)), .45, .35)
    assert [d['model_id'] for d in outcome['detections']] == ['a', 'b']
    assert outcome['classes'] == ['caries']


def test_partial_model_failure_resilience(tmp_path):
    for name in ('best.onnx', 'dental_002_refined.onnx', 'third.onnx'):
        (tmp_path / name).touch()
    specs = [ModelSpec('mo7_core', 'mo7_core', tmp_path / 'best.onnx'),
             ModelSpec('dental_002', 'dental_002', tmp_path / 'dental_002_refined.onnx'),
             ModelSpec('ghost', 'ghost', tmp_path / 'ghost.onnx'),
             ModelSpec('off', 'off', tmp_path / 'third.onnx', enabled=False)]

    def factory(path, providers=None):
        if Path(path).name == 'dental_002_refined.onnx':
            raise RuntimeError('incompatible model')
        return FakeSession(['caries', 'cyst'])

    multi = MultiModelDetector(specs, session_factory=factory)
    outcome = multi.analyze(Image.new('RGB', (64, 64)), .45, .35, ['mo7_core', 'dental_002', 'ghost', 'off'])
    assert [d['model_id'] for d in outcome['detections']] == ['mo7_core']
    status = {m['model_id']: m for m in outcome['models']}
    assert status['mo7_core']['status'] == 'ok'
    assert status['dental_002']['status'] == 'error' and 'incompatible' in status['dental_002']['warning']
    assert status['ghost']['status'] == 'missing'
    assert status['off']['status'] == 'disabled'
    assert list(outcome['per_model_ms']) == ['mo7_core']
    report = {m['id']: m for m in multi.report()['models']}
    assert report['mo7_core']['status'] == 'loaded'
    assert report['dental_002']['status'] == 'error'
    assert report['ghost']['status'] == 'missing'
    assert report['off']['status'] == 'disabled'


def test_analyze_with_model_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(main, 'get_multi_detector', lambda: build_two(tmp_path))
    payload = png_bytes()

    def post(models):
        return client.post('/analyze', files={'file': ('أشعة.png', payload, 'image/png')}, data={'models': models})

    single = post('mo7_core')
    assert single.status_code == 200
    body = single.json()
    assert [m['model_id'] for m in body['models']] == ['mo7_core']
    assert [d['model_id'] for d in body['detections']] == ['mo7_core']
    assert body['classes'] == ['caries', 'lesion', 'impacted']
    assert set(body['timings']['per_model_ms']) == {'mo7_core'}

    body = post('mo7_core,dental_002').json()
    assert [m['model_id'] for m in body['models']] == ['mo7_core', 'dental_002']
    assert body['classes'] == ['caries', 'lesion', 'impacted', 'd2_caries', 'd2_cyst', 'd2_bone_loss', 'd2_calculus']
    assert body['timings']['per_model_ms'].keys() == {'mo7_core', 'dental_002'}
    assert body['timings']['inference_ms'] >= max(body['timings']['per_model_ms'].values())
    assert all(d['model_id'] in ('mo7_core', 'dental_002') for d in body['detections'])

    assert [m['model_id'] for m in post('all').json()['models']] == ['mo7_core', 'dental_002']
    assert [m['model_id'] for m in post(' dental_002 , ').json()['models']] == ['dental_002']
    missing = client.post('/analyze', files={'file': ('x.png', payload, 'image/png')})
    assert [m['model_id'] for m in missing.json()['models']] == ['mo7_core', 'dental_002']
    unknown = post('ghost')
    assert unknown.status_code == 422 and 'ghost' in unknown.json()['detail']


def test_models_and_health_endpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(main, 'get_multi_detector', lambda: build_two(tmp_path))
    models = client.get('/models')
    assert models.status_code == 200
    by_id = {m['id']: m for m in models.json()['models']}
    assert by_id['mo7_core']['status'] == 'loaded' and by_id['mo7_core']['class_count'] == 3
    assert by_id['dental_002']['status'] == 'loaded' and by_id['dental_002']['class_count'] == 4
    assert by_id['mo7_core']['classes'] == ['caries', 'lesion', 'impacted']
    health = client.get('/health')
    assert health.status_code == 200
    assert health.json() == {'status': 'ok', 'models': 2}


def test_class_prefix_keeps_export_contract(tmp_path, monkeypatch):
    (tmp_path / 'best.onnx').touch()
    specs = [ModelSpec('mo7_core', 'MO7 Core (3-class)', tmp_path / 'best.onnx', class_prefix='mo7')]
    multi = MultiModelDetector(specs, session_factory=lambda p, providers=None: FakeSession(['caries', 'cyst']))
    monkeypatch.setattr(main, 'get_multi_detector', lambda: multi)
    response = client.post('/analyze', files={'file': ('x-ray.png', png_bytes(), 'image/png')})
    body = response.json()
    detection = body['detections'][0]
    assert set(detection) == {'class_id', 'class_name', 'label', 'confidence', 'box', 'model_id', 'model_name'}
    assert set(detection['box']) == {'x1', 'y1', 'x2', 'y2'}
    assert detection['class_name'] == 'mo7_caries'
    assert detection['label'] == 'تسوس'
    assert body['classes'] == ['mo7_caries', 'mo7_cyst']
    assert body['classes'][detection['class_id']] == detection['class_name']


def test_analyze_all_models_failed_returns_503(tmp_path, monkeypatch):
    (tmp_path / 'best.onnx').touch()
    specs = [ModelSpec('mo7_core', 'mo7_core', tmp_path / 'best.onnx')]

    def factory(path, providers=None):
        raise RuntimeError('bad model')

    monkeypatch.setattr(main, 'get_multi_detector', lambda: MultiModelDetector(specs, session_factory=factory))
    response = client.post('/analyze', files={'file': ('x.png', png_bytes(), 'image/png')})
    assert response.status_code == 503
    assert 'bad model' in response.json()['detail']


def test_shipped_manifest_parses_cleanly():
    specs, warnings = discover_models(MODEL_DIR, MODELS_MANIFEST)
    assert warnings == []
    assert len(specs) == 14
    assert [(s.id, s.name, s.enabled) for s in specs[:2]] == [
        ('mo7_core', 'MO7 Core (3-class)', True),
        ('dental_002', 'Dental 002 Refined', True)]
    assert [s.class_prefix for s in specs[:2]] == ['mo7', 'd002']
    assert not any(s.enabled for s in specs[2:13])
    assert [s.name for s in specs[2:13]] == ['فقدان الأسنان', 'كسور الأسنان', 'فقدان عظام الفك',
                                            'الأكياس الفكية', 'الأسنان الزائدة', 'بقايا جذور الأسنان',
                                            'علاج العصب', 'تيجان الأسنان', 'حشوات الأسنان',
                                            'امتصاص جذور الأسنان', 'جير الأسنان']
    assert [s.class_prefix for s in specs[2:13]] == ['mt', 'ft', 'bl', 'cy', 'st', 'rr', 'rct', 'dc', 'df', 'rres', 'dcalc']
    assert [s.classes_override for s in specs[2:13]] == [
        ('missing_tooth',), ('fractured_tooth',), ('bone_loss',), ('cyst',), ('supernumerary_tooth',),
        ('retained_root',), ('root_canal_treatment',), ('dental_crown',), ('dental_filling',),
        ('root_resorption',), ('dental_calculus',)]
    loki = specs[13]
    assert (loki.id, loki.name, loki.enabled) == ('loki_31_seg', 'Loki 31-class Seg', True)
    assert loki.file == ROOT / 'models' / 'loki_31_seg.onnx'
    assert loki.classes_file == ROOT / 'config' / 'loki_31_classes.json'
    assert loki.provider == 'CPUExecutionProvider'
    assert loki.lazy_load is True and loki.research_only is True
    assert all(s.source == 'manifest' for s in specs)


def test_dental_002_arabic_labels(tmp_path):
    (tmp_path / 'dental_002_refined.onnx').touch()
    specs = [ModelSpec('dental_002', 'Dental 002 Refined', tmp_path / 'dental_002_refined.onnx', class_prefix='d002')]
    names = ['Impacted', 'Caries', 'Periapical Lesion', 'Deep Caries']
    multi = MultiModelDetector(specs, session_factory=lambda p, providers=None: FakeSession(names, all_classes=True))
    outcome = multi.analyze(Image.new('RGB', (64, 64)), .45, .35)
    assert [d['class_name'] for d in outcome['detections']] == [
        'd002_Impacted', 'd002_Caries', 'd002_Periapical Lesion', 'd002_Deep Caries']
    assert [d['label'] for d in outcome['detections']] == ['سن مطمور', 'تسوس', 'آفة حول الذروة', 'تسوس عميق']
    assert outcome['classes'][outcome['detections'][1]['class_id']] == 'd002_Caries'


def test_eleven_specialized_models_arabic_labels(tmp_path):
    manifest_specs, _ = discover_models(MODEL_DIR, MODELS_MANIFEST)
    expected = {'missing_tooth': 'سن مفقود', 'fractured_tooth': 'سن مكسور', 'bone_loss': 'فقدان العظم',
                'cyst': 'كيس', 'supernumerary_tooth': 'سن زائد', 'retained_root': 'جذر متبقٍ',
                'root_canal_treatment': 'علاج جذور', 'dental_crown': 'تاج سني',
                'dental_filling': 'حشوات الأسنان', 'root_resorption': 'امتصاص جذور الأسنان',
                'dental_calculus': 'جير الأسنان'}
    specialized = [replace(s, enabled=True, file=tmp_path / s.file.name) for s in manifest_specs if not s.enabled]
    for spec in specialized:
        spec.file.touch()
    sessions = {spec.file.name: FakeSession(list(spec.classes_override)) for spec in specialized}
    multi = MultiModelDetector(specialized, session_factory=lambda p, providers=None: sessions[Path(p).name])
    outcome = multi.analyze(Image.new('RGB', (64, 64)), .45, .35)
    by_model = {d['model_id']: (d['class_name'], d['label']) for d in outcome['detections']}
    assert set(by_model) == set(expected)
    for spec in specialized:
        class_name, label = by_model[spec.id]
        assert class_name == f'{spec.class_prefix}_{spec.classes_override[0]}'
        assert label == expected[spec.id] and label != class_name


def test_manifest_skips_disabled_models(tmp_path, monkeypatch):
    manifest_specs, _ = discover_models(MODEL_DIR, MODELS_MANIFEST)
    specs = [replace(s, file=tmp_path / s.file.name) for s in manifest_specs]
    for spec in specs:
        spec.file.touch()
    sessions = {spec.file.name: FakeSession(['caries']) for spec in specs}
    multi = MultiModelDetector(specs, session_factory=lambda p, providers=None: sessions[Path(p).name])
    outcome = multi.analyze(Image.new('RGB', (64, 64)), .45, .35)
    assert [m['model_id'] for m in outcome['models']] == ['mo7_core', 'dental_002', 'loki_31_seg']
    assert all(m['status'] == 'ok' for m in outcome['models'])
    outcome = multi.analyze(Image.new('RGB', (64, 64)), .45, .35, ['missing_tooth', 'dental_calculus'])
    assert [(m['model_id'], m['status']) for m in outcome['models']] == [
        ('missing_tooth', 'disabled'), ('dental_calculus', 'disabled')]
    assert outcome['detections'] == []
    report = multi.report()['models']
    assert len(report) == 14 and sum(1 for m in report if m['status'] == 'disabled') == 11
    monkeypatch.setattr(main, 'get_multi_detector', lambda: multi)
    assert client.get('/health').json() == {'status': 'ok', 'models': 3}
    models = client.get('/models')
    assert models.status_code == 200 and len(models.json()['models']) == 14
    response = client.post('/analyze', files={'file': ('x.png', png_bytes(), 'image/png')})
    assert response.status_code == 200


def test_loki_classes_file_contract():
    raw = (ROOT / 'config' / 'loki_31_classes.json').read_bytes()
    assert not raw.startswith(b'\xef\xbb\xbf')  # UTF-8 without BOM
    names, labels, mapping = load_classes_file(ROOT / 'config' / 'loki_31_classes.json')
    assert len(names) == 31 and len(set(names)) == 31
    assert len(labels) == 31 and all(label != name for name, label in labels.items())
    assert set(mapping) == set(names)
    assert all(value is None or value in MO7_11_CLASSES for value in mapping.values())
    assert set(MO7_11_CLASSES) <= {value for value in mapping.values() if value}


def test_loki_runner_labels_and_mapping(tmp_path, monkeypatch):
    (tmp_path / 'best.onnx').touch()
    (tmp_path / 'loki_31_seg.onnx').touch()
    specs = [ModelSpec('mo7_core', 'mo7_core', tmp_path / 'best.onnx'),
             ModelSpec('loki_31_seg', 'Loki 31-class Seg', tmp_path / 'loki_31_seg.onnx',
                       lazy_load=True, research_only=True,
                       classes_file=ROOT / 'config' / 'loki_31_classes.json')]
    sessions = {'best.onnx': FakeSession(['caries', 'cyst']),
                'loki_31_seg.onnx': FakeSession(None, nc=31, all_classes=True)}
    multi = MultiModelDetector(specs, session_factory=lambda p, providers=None: sessions[Path(p).name])
    monkeypatch.setattr(main, 'get_multi_detector', lambda: multi)
    body = client.post('/analyze', files={'file': ('x-ray.png', png_bytes(), 'image/png')}).json()
    loki = [d for d in body['detections'] if d['model_id'] == 'loki_31_seg']
    mo7 = [d for d in body['detections'] if d['model_id'] == 'mo7_core']
    assert len(loki) == 31 and mo7
    by_name = {d['class_name']: d for d in loki}
    assert by_name['caries']['label'] == 'تسوس' and by_name['caries']['mapped_mo7_11'] == 'dental_filling'
    assert by_name['deep_caries']['label'] == 'تسوس عميق'
    assert by_name['impacted_tooth']['label'] == 'سن مطمور' and by_name['impacted_tooth']['mapped_mo7_11'] is None
    assert by_name['retained_root']['mapped_mo7_11'] == 'retained_root'
    assert all(d['mapped_mo7_11'] is None or d['mapped_mo7_11'] in MO7_11_CLASSES for d in loki)
    assert 'deep_caries' in body['classes'] and 'cyst' in body['classes']
    assert 'mapped_mo7_11' not in mo7[0]  # unset fields stay out of detections.json


def test_lazy_load_and_release(tmp_path):
    (tmp_path / 'a.onnx').touch()
    (tmp_path / 'b.onnx').touch()
    specs = [ModelSpec('a', 'a', tmp_path / 'a.onnx', lazy_load=True, research_only=True),
             ModelSpec('b', 'b', tmp_path / 'b.onnx', lazy_load=True, research_only=True)]
    calls = []

    def factory(path, providers=None):
        calls.append((Path(path).name, tuple(providers or ())))
        return FakeSession(['caries'])

    multi = MultiModelDetector(specs, session_factory=factory)
    assert calls == []  # lazy: no session at startup
    assert {m['status'] for m in multi.report()['models']} == {'lazy'}
    image = Image.new('RGB', (64, 64))
    assert multi.analyze(image, .45, .35, ['a'])['models'][0]['status'] == 'ok'
    assert calls[0] == ('a.onnx', ('CPUExecutionProvider',))
    assert multi.analyze(image, .45, .35, ['b'])['models'][0]['status'] == 'ok'
    assert set(multi._units) == {'b'}  # switching released the previous lazy session
    assert {m['id']: m['status'] for m in multi.report()['models']} == {'a': 'lazy', 'b': 'loaded'}
    assert multi.analyze(image, .45, .35, ['a'])['models'][0]['status'] == 'ok'
    assert [name for name, _ in calls] == ['a.onnx', 'b.onnx', 'a.onnx']  # reloaded on demand


def test_image_result_cache(tmp_path):
    (tmp_path / 'best.onnx').touch()
    specs = [ModelSpec('mo7_core', 'mo7_core', tmp_path / 'best.onnx')]
    session = FakeSession(['caries'])
    calls = []
    original_run = session.run

    def counting_run(output_names, feed):
        calls.append(1)
        return original_run(output_names, feed)

    session.run = counting_run
    multi = MultiModelDetector(specs, session_factory=lambda p, providers=None: session,
                               cache_dir=tmp_path / 'cache')
    image = Image.new('RGB', (64, 64), (10, 20, 30))
    first = multi.analyze(image, .45, .35)
    second = multi.analyze(image, .45, .35)
    assert len(calls) == 1  # second run served from cache/
    assert second['detections'] == first['detections']
    assert second['timings_ms'] == 0.0 and second['per_model_ms'] == {'mo7_core': 0.0}
    assert list((tmp_path / 'cache').glob('*.json'))
    multi.analyze(image, .9, .35)  # different confidence -> different SHA-256 key
    assert len(calls) == 2


def test_letterbox_matches_model_input(tmp_path):
    (tmp_path / 'loki_31_seg.onnx').touch()
    specs = [ModelSpec('loki_31_seg', 'loki_31_seg', tmp_path / 'loki_31_seg.onnx', lazy_load=True)]
    session = FakeSession(None, nc=31, input_hw=(320, 320))
    multi = MultiModelDetector(specs, session_factory=lambda p, providers=None: session)
    multi.analyze(Image.new('RGB', (800, 600)), .45, .35)
    assert session.last_feed['images'].shape == (1, 3, 320, 320)
