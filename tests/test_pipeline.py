import io
import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app import main
from app.config import (MODEL_DIR, MODELS_MANIFEST, MO7_11_CLASSES, ROOT,
                        ModelSpec, discover_models, load_classes_file)
from app.inference import Detector, MultiModelDetector, nms, postprocess, read_names

client = TestClient(app)

# Authoritative YOLOv8x-seg 31-class names by index (the real loki_31_seg metadata).
REAL_LO31 = ['Caries', 'Crown', 'Filling', 'Implant', 'Malaligned', 'Mandibular Canal', 'Missing teeth',
             'Periapical lesion', 'Retained root', 'Root Canal Treatment', 'Root Piece', 'impacted tooth',
             'maxillary sinus', 'Bone Loss', 'Fracture teeth', 'Permanent Teeth', 'Supra Eruption', 'TAD',
             'abutment', 'attrition', 'bone defect', 'gingival former', 'metal band', 'orthodontic brackets',
             'permanent retainer', 'post - core', 'plating', 'wire', 'Cyst', 'Root resorption', 'Primary teeth']
LO31_NAMES, LO31_LABELS, LO31_MAPPING = load_classes_file(ROOT / 'config' / 'loki_31_classes.json')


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


class FakeSegSession(FakeSession):
    """YOLOv8-seg style session: detections plus a 32-channel proto/mask output."""

    def __init__(self, names, nc=None, score_class=0, all_classes=False, input_hw=(640, 640), mask_hw=(160, 160)):
        super().__init__(names, nc=nc, score_class=score_class, all_classes=all_classes, input_hw=input_hw)
        self.mask_hw = mask_hw

    def get_outputs(self):
        return [FakeValue([1, 4 + self.nc + 32, 8400], name='output0'),
                FakeValue([1, 32, self.mask_hw[0], self.mask_hw[1]], name='output1')]

    def run(self, output_names, feed):
        self.last_feed = feed
        out = np.zeros((1, 4 + self.nc + 32, 8400), dtype=np.float32)
        rows = range(self.nc) if self.all_classes else [0]
        for anchor, i in enumerate(rows):
            cls = i if self.all_classes else self.score_class
            out[0, :, anchor] = ([320, 320, 100, 100]
                                 + [0.9 if j == cls else 0.0 for j in range(self.nc)]
                                 + [1.0] + [0.0] * 31)  # mask coefficient 0 -> the proto region
        proto = np.zeros((1, 32, *self.mask_hw), dtype=np.float32)
        proto[0, 0, self.mask_hw[0] // 4:self.mask_hw[0] * 3 // 4,
              self.mask_hw[1] // 4:self.mask_hw[1] * 3 // 4] = 4.0  # sigmoid -> ~1
        return [out, proto]


def rle_decode(mask):
    flat, value = [], 0
    for run in mask['counts']:
        flat.extend([value] * run)
        value ^= 1
    return np.array(flat, dtype=np.uint8).reshape(mask['size'])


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
    assert unknown.status_code == 404 and 'ghost' in unknown.json()['detail']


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
    assert health.json()['status'] == 'ok' and health.json()['models'] == 2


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
    specialized = specs[2:13]
    assert [s.name for s in specialized] == ['فقدان الأسنان', 'كسور الأسنان', 'فقدان عظام الفك',
                                            'الأكياس الفكية', 'الأسنان الزائدة', 'بقايا جذور الأسنان',
                                            'علاج العصب', 'تيجان الأسنان', 'حشوات الأسنان',
                                            'امتصاص جذور الأسنان', 'جير الأسنان']
    derived = [s for s in specialized if s.derived]
    assert [s.id for s in derived] == ['missing_tooth', 'fractured_tooth', 'bone_loss', 'cyst',
                                       'retained_root', 'root_canal_treatment', 'dental_crown',
                                       'dental_filling', 'root_resorption']
    assert [s.class_filter for s in derived] == [(6,), (14,), (13,), (28,), (8,), (9,), (1,), (2,), (29,)]
    assert all(s.source_model == 'loki_31_seg' and s.file is None and s.enabled for s in derived)
    no_weights = [s for s in specialized if s.no_weights]
    assert [s.id for s in no_weights] == ['supernumerary_tooth', 'dental_calculus']
    assert all(not s.enabled and s.file is None for s in no_weights)
    assert all(s.class_prefix == '' and s.classes_override is None for s in specialized)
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


def test_eleven_specialized_models_arabic_labels():
    manifest_specs, _ = discover_models(MODEL_DIR, MODELS_MANIFEST)
    by_id = {s.id: s for s in manifest_specs}
    mapped_ids = {'missing_tooth', 'fractured_tooth', 'bone_loss', 'cyst', 'retained_root',
                  'root_canal_treatment', 'dental_crown', 'dental_filling', 'root_resorption'}
    for model_id in mapped_ids:
        spec = by_id[model_id]
        assert spec.derived and spec.source_model == 'loki_31_seg'
        source_name = [name for name, value in LO31_MAPPING.items() if value == model_id]
        assert len(source_name) == 1  # exactly one loki class feeds each derived model
        assert source_name[0] in LO31_NAMES
        assert LO31_LABELS[source_name[0]] != source_name[0]  # Arabic label present
    for model_id in ('supernumerary_tooth', 'dental_calculus'):
        assert by_id[model_id].no_weights and not by_id[model_id].enabled
        assert not [name for name, value in LO31_MAPPING.items() if value == model_id]  # no invented mapping
    assert set(LO31_MAPPING.values()) - {None} == mapped_ids


def test_manifest_skips_disabled_missing_and_no_weights(tmp_path, monkeypatch):
    for name in ('best.onnx', 'third.onnx', 'loki_31_seg.onnx'):
        (tmp_path / name).touch()
    manifest = {'models': [
        {'id': 'mo7_core', 'name': 'MO7', 'file': 'best.onnx'},
        {'id': 'off', 'name': 'Off', 'file': 'third.onnx', 'enabled': False},
        {'id': 'ghost', 'name': 'Ghost', 'file': 'missing.onnx'},
        {'id': 'supernumerary_tooth', 'name': 'الأسنان الزائدة', 'enabled': False, 'no_weights': True},
        {'id': 'loki_31_seg', 'name': 'Loki', 'file': 'loki_31_seg.onnx', 'lazy_load': True},
        {'id': 'missing_tooth', 'name': 'فقدان الأسنان', 'derived': True,
         'source_model': 'loki_31_seg', 'class_filter': [6]},
    ]}
    (tmp_path / 'models.json').write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf-8')
    specs, warnings = discover_models(tmp_path, tmp_path / 'models.json')
    assert warnings == []
    sessions = {'best.onnx': FakeSession(['caries']), 'third.onnx': FakeSession(['caries']),
                'loki_31_seg.onnx': FakeSegSession(LO31_NAMES, all_classes=True)}
    multi = MultiModelDetector(specs, session_factory=lambda p, providers=None: sessions[Path(p).name])
    outcome = multi.analyze(Image.new('RGB', (64, 64)), .45, .35)
    assert [m['model_id'] for m in outcome['models']] == ['mo7_core', 'loki_31_seg', 'missing_tooth']
    assert all(m['status'] == 'ok' for m in outcome['models'])
    assert [d['class_id'] for d in outcome['detections'] if d['model_id'] == 'missing_tooth'] == [6]
    outcome = multi.analyze(Image.new('RGB', (64, 64)), .45, .35,
                            ['off', 'ghost', 'supernumerary_tooth'])
    assert [(m['model_id'], m['status']) for m in outcome['models']] == [
        ('off', 'disabled'), ('ghost', 'missing'), ('supernumerary_tooth', 'no_weights')]
    assert outcome['detections'] == []
    report = {m['id']: m for m in multi.report()['models']}
    assert report['off']['status'] == 'disabled' and report['off']['enabled'] is False
    assert report['ghost']['status'] == 'missing' and report['ghost']['enabled'] is False
    assert report['ghost']['warning'].startswith('Model file not found')
    assert report['supernumerary_tooth']['status'] == 'no_weights' and report['supernumerary_tooth']['enabled'] is False
    assert report['missing_tooth']['derived'] is True and report['missing_tooth']['source_model'] == 'loki_31_seg'
    assert report['missing_tooth']['class_count'] == 1
    assert len(report) == 6
    monkeypatch.setattr(main, 'get_multi_detector', lambda: multi)
    assert client.get('/health').json()['models'] == 2  # mo7_core + loki (derived shares loki's session)
    response = client.post('/analyze', files={'file': ('x.png', png_bytes(), 'image/png')})
    assert response.status_code == 200


def test_loki_classes_file_contract():
    raw = (ROOT / 'config' / 'loki_31_classes.json').read_bytes()
    assert not raw.startswith(b'\xef\xbb\xbf')  # UTF-8 without BOM
    data = json.loads(raw.decode('utf-8-sig'))
    assert data['model_id'] == 'loki_31_seg'
    classes = data['classes']
    assert [classes[str(i)]['label_en'] for i in range(31)] == REAL_LO31  # authoritative order
    names, labels, mapping = load_classes_file(ROOT / 'config' / 'loki_31_classes.json')
    assert names == REAL_LO31 and len(set(names)) == 31
    assert len(labels) == 31 and all(label != name for name, label in labels.items())
    assert set(mapping) == set(names)
    assert all(value is None or value in MO7_11_CLASSES for value in mapping.values())
    mapped = {name: value for name, value in mapping.items() if value}
    assert mapped == {'Crown': 'dental_crown', 'Filling': 'dental_filling',
                      'Missing teeth': 'missing_tooth', 'Retained root': 'retained_root',
                      'Root Canal Treatment': 'root_canal_treatment', 'Bone Loss': 'bone_loss',
                      'Fracture teeth': 'fractured_tooth', 'Cyst': 'cyst',
                      'Root resorption': 'root_resorption'}
    # Only the two no-weights models stay unmapped (nothing in loki represents them).
    assert set(MO7_11_CLASSES) - set(mapped.values()) == {'supernumerary_tooth', 'dental_calculus'}


def test_loki_runner_labels_and_mapping(tmp_path, monkeypatch):
    (tmp_path / 'best.onnx').touch()
    (tmp_path / 'loki_31_seg.onnx').touch()
    specs = [ModelSpec('mo7_core', 'mo7_core', tmp_path / 'best.onnx'),
             ModelSpec('loki_31_seg', 'Loki 31-class Seg', tmp_path / 'loki_31_seg.onnx',
                       lazy_load=True, research_only=True,
                       classes_file=ROOT / 'config' / 'loki_31_classes.json')]
    sessions = {'best.onnx': FakeSession(['caries', 'cyst']),
                'loki_31_seg.onnx': FakeSegSession(LO31_NAMES, all_classes=True)}
    multi = MultiModelDetector(specs, session_factory=lambda p, providers=None: sessions[Path(p).name])
    monkeypatch.setattr(main, 'get_multi_detector', lambda: multi)
    body = client.post('/analyze', files={'file': ('x-ray.png', png_bytes(), 'image/png')}).json()
    loki = [d for d in body['detections'] if d['model_id'] == 'loki_31_seg']
    mo7 = [d for d in body['detections'] if d['model_id'] == 'mo7_core']
    assert len(loki) == 31 and mo7
    by_name = {d['class_name']: d for d in loki}
    assert by_name['Missing teeth']['label'] == 'أسنان مفقودة'
    assert by_name['Missing teeth']['mapped_mo7_11'] == 'missing_tooth'
    assert by_name['Caries']['label'] == 'تسوس' and by_name['Caries']['mapped_mo7_11'] is None
    assert by_name['Cyst']['mapped_mo7_11'] == 'cyst'
    assert by_name['Root resorption']['mapped_mo7_11'] == 'root_resorption'
    assert all(d['mapped_mo7_11'] is None or d['mapped_mo7_11'] in MO7_11_CLASSES for d in loki)
    assert all(d['mask']['size'] == [64, 64] for d in loki)  # masks un-letterboxed to the original size
    assert 'Missing teeth' in body['classes'] and 'Cyst' in body['classes']
    assert 'mapped_mo7_11' not in mo7[0]  # unset fields stay out of detections.json
    report = {m['id']: m for m in multi.report()['models']}
    assert report['loki_31_seg']['names_verified'] is True  # metadata matches the config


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


def test_names_verified_metadata_vs_config(tmp_path):
    (tmp_path / 'm.onnx').touch()
    classes_file = tmp_path / 'classes.json'
    classes_file.write_text(json.dumps({'model_id': 'loki_31_seg', 'classes': {
        '0': {'label_en': 'Alpha', 'label_ar': 'ألفا', 'mapped_mo7_11': 'cyst'},
        '1': {'label_en': 'Beta', 'label_ar': 'بيتا', 'mapped_mo7_11': None}}}, ensure_ascii=False),
        encoding='utf-8')
    # Metadata matches the config -> verified, labels/mappings used.
    detector = Detector(tmp_path / 'm.onnx', model_id='m', session=FakeSession(['Alpha', 'Beta']),
                        classes_file=classes_file)
    assert detector.names_verified is True
    assert detector.names == ['Alpha', 'Beta']
    found, _ = detector.analyze(Image.new('RGB', (64, 64)), .45, .35)
    assert found[0]['label'] == 'ألفا' and found[0]['mapped_mo7_11'] == 'cyst'
    # Metadata differs -> ONNX names win, Arabic kept only where the English name matches.
    detector = Detector(tmp_path / 'm.onnx', model_id='m',
                        session=FakeSession(['Alpha', 'Gamma'], all_classes=True),
                        classes_file=classes_file)
    assert detector.names_verified is False
    assert detector.names == ['Alpha', 'Gamma']
    assert any('metadata' in warning for warning in detector.warnings)
    found, _ = detector.analyze(Image.new('RGB', (64, 64)), .45, .35)
    by_name = {d['class_name']: d for d in found}
    assert by_name['Alpha']['label'] == 'ألفا' and by_name['Alpha']['mapped_mo7_11'] == 'cyst'
    assert by_name['Gamma']['label'] == 'Gamma' and by_name['Gamma']['mapped_mo7_11'] is None


def test_missing_model_effective_disabled_and_503(tmp_path, monkeypatch):
    (tmp_path / 'best.onnx').touch()
    specs = [ModelSpec('mo7_core', 'MO7', tmp_path / 'best.onnx'),
             ModelSpec('ghost', 'Ghost', tmp_path / 'ghost.onnx')]
    multi = MultiModelDetector(specs, session_factory=lambda p, providers=None: FakeSession(['caries']))
    report = {m['id']: m for m in multi.report()['models']}
    assert report['ghost']['status'] == 'missing' and report['ghost']['enabled'] is False
    assert report['ghost']['warning'].startswith('Model file not found') and 'ghost.onnx' in report['ghost']['warning']
    assert report['mo7_core']['enabled'] is True
    outcome = multi.analyze(Image.new('RGB', (64, 64)), .45, .35)
    assert [m['model_id'] for m in outcome['models']] == ['mo7_core']  # 'all' skips missing
    monkeypatch.setattr(main, 'get_multi_detector', lambda: multi)
    ok = client.post('/analyze', files={'file': ('x.png', png_bytes(), 'image/png')})
    assert ok.status_code == 200
    missing = client.post('/analyze', files={'file': ('x.png', png_bytes(), 'image/png')},
                          data={'models': 'ghost'})
    assert missing.status_code == 503
    assert 'Model file not found' in missing.json()['detail']


def test_json_responses_utf8_charset(tmp_path, monkeypatch):
    monkeypatch.setattr(main, 'get_multi_detector', lambda: build_two(tmp_path))
    responses = [client.get('/health'), client.get('/models'),
                 client.post('/analyze', files={'file': ('x.png', png_bytes(), 'image/png')}),
                 client.post('/analyze', files={'file': ('x.png', png_bytes(), 'image/png')},
                             data={'models': 'ghost'})]
    for response in responses:
        assert response.status_code in (200, 404)
        assert response.headers['content-type'] == 'application/json; charset=utf-8'
    raw = MODELS_MANIFEST.read_bytes()
    assert not raw.startswith(b'\xef\xbb\xbf')  # UTF-8 without BOM
    assert json.loads(raw.decode('utf-8-sig'))['models']


def test_seg_mask_rle_matches_original_size(tmp_path):
    (tmp_path / 'loki_31_seg.onnx').touch()
    specs = [ModelSpec('loki_31_seg', 'Loki', tmp_path / 'loki_31_seg.onnx', lazy_load=True)]
    session = FakeSegSession(['tooth', 'other'], input_hw=(640, 640), mask_hw=(160, 160))
    multi = MultiModelDetector(specs, session_factory=lambda p, providers=None: session)
    outcome = multi.analyze(Image.new('RGB', (800, 600)), .45, .35)
    detection = outcome['detections'][0]
    assert detection['class_name'] == 'tooth'
    mask = detection['mask']
    assert mask['size'] == [600, 800]  # RLE size is (height, width) of the ORIGINAL image
    assert sum(mask['counts']) == 600 * 800
    set_pixels = int(rle_decode(mask).sum())
    assert 150000 < set_pixels < 170000  # ~160000 pixels from the proto region after un-letterbox
    box = detection['box']
    assert 0 <= box['x1'] < box['x2'] <= 800 and 0 <= box['y1'] < box['y2'] <= 600


def test_nine_derived_models_filter_to_their_class(tmp_path):
    (tmp_path / 'loki_31_seg.onnx').touch()
    loki = ModelSpec('loki_31_seg', 'Loki', tmp_path / 'loki_31_seg.onnx', lazy_load=True,
                     classes_file=ROOT / 'config' / 'loki_31_classes.json')
    filters = {'missing_tooth': 6, 'fractured_tooth': 14, 'bone_loss': 13, 'cyst': 28,
               'retained_root': 8, 'root_canal_treatment': 9, 'dental_crown': 1,
               'dental_filling': 2, 'root_resorption': 29}
    derived = [ModelSpec(model_id, model_id, derived=True, source_model='loki_31_seg',
                         class_filter=(class_index,))
               for model_id, class_index in filters.items()]
    session = FakeSegSession(LO31_NAMES, all_classes=True)
    multi = MultiModelDetector([loki] + derived, session_factory=lambda p, providers=None: session)
    image = Image.new('RGB', (64, 64))
    for spec in derived:
        outcome = multi.analyze(image, .45, .35, [spec.id])
        assert [d['class_id'] for d in outcome['detections']] == [spec.class_filter[0]]
        detection = outcome['detections'][0]
        assert detection['model_id'] == spec.id
        name = LO31_NAMES[spec.class_filter[0]]
        assert detection['class_name'] == name
        assert detection['label'] == LO31_LABELS[name]
        assert detection['mapped_mo7_11'] == LO31_MAPPING[name]
        assert detection['mask']['size'] == [64, 64]
        assert outcome['classes'] == LO31_NAMES  # full source names keep classes[class_id] == class_name
        assert outcome['classes'][detection['class_id']] == name


def test_no_weights_models_are_clear_and_safe(tmp_path, monkeypatch):
    (tmp_path / 'best.onnx').touch()
    specs = [ModelSpec('mo7_core', 'MO7', tmp_path / 'best.onnx'),
             ModelSpec('supernumerary_tooth', 'الأسنان الزائدة', no_weights=True),
             ModelSpec('dental_calculus', 'جير الأسنان', no_weights=True)]
    multi = MultiModelDetector(specs, session_factory=lambda p, providers=None: FakeSession(['caries']))
    report = {m['id']: m for m in multi.report()['models']}
    for model_id in ('supernumerary_tooth', 'dental_calculus'):
        assert report[model_id]['status'] == 'no_weights' and report[model_id]['enabled'] is False
        assert report[model_id]['warning'] == 'No trained weights; needs a dedicated model'
        assert report[model_id]['class_count'] == 0
    outcome = multi.analyze(Image.new('RGB', (64, 64)), .45, .35)  # 'all' skips them
    assert [m['model_id'] for m in outcome['models']] == ['mo7_core']
    monkeypatch.setattr(main, 'get_multi_detector', lambda: multi)
    response = client.post('/analyze', files={'file': ('x.png', png_bytes(), 'image/png')},
                           data={'models': 'supernumerary_tooth'})
    assert response.status_code == 503
    assert 'No trained weights' in response.json()['detail']


def test_derived_cache_reuses_loki_inference(tmp_path):
    (tmp_path / 'loki_31_seg.onnx').touch()
    loki = ModelSpec('loki_31_seg', 'Loki', tmp_path / 'loki_31_seg.onnx', lazy_load=True)
    derived_a = ModelSpec('missing_tooth', 'A', derived=True, source_model='loki_31_seg', class_filter=(6,))
    derived_b = ModelSpec('cyst', 'B', derived=True, source_model='loki_31_seg', class_filter=(28,))
    session = FakeSegSession(LO31_NAMES, all_classes=True)
    calls = []
    original_run = session.run

    def counting_run(output_names, feed):
        calls.append(1)
        return original_run(output_names, feed)

    session.run = counting_run
    multi = MultiModelDetector([loki, derived_a, derived_b],
                               session_factory=lambda p, providers=None: session,
                               cache_dir=tmp_path / 'cache')
    image = Image.new('RGB', (64, 64), (5, 5, 5))
    first = multi.analyze(image, .45, .35, ['missing_tooth'])
    assert [d['class_id'] for d in first['detections']] == [6]
    assert len(calls) == 1
    second = multi.analyze(image, .45, .35, ['cyst'])
    assert [d['class_id'] for d in second['detections']] == [28]
    assert len(calls) == 1  # cross-derived: reused the cached loki inference
    third = multi.analyze(image, .45, .35, ['missing_tooth', 'cyst', 'loki_31_seg'])
    assert len(calls) == 1  # loki itself also reuses the cache
    assert len(third['detections']) == 33  # 31 loki + 1 derived + 1 derived
    assert sorted({d['model_id'] for d in third['detections']}) == ['cyst', 'loki_31_seg', 'missing_tooth']
    assert third['timings_ms'] == 0.0
    multi.analyze(Image.new('RGB', (64, 64), (6, 6, 6)), .45, .35, ['missing_tooth'])
    assert len(calls) == 2  # a new image runs the source again


def test_derived_missing_source_reports_missing(tmp_path, monkeypatch):
    specs = [ModelSpec('missing_tooth', 'فقدان الأسنان', derived=True,
                       source_model='loki_31_seg', class_filter=(6,)),
             ModelSpec('loki_31_seg', 'Loki', tmp_path / 'models' / 'loki_31_seg.onnx', lazy_load=True)]
    multi = MultiModelDetector(specs, session_factory=lambda p, providers=None: FakeSession(['x']))
    report = {m['id']: m for m in multi.report()['models']}
    assert report['missing_tooth']['status'] == 'missing' and report['missing_tooth']['enabled'] is False
    assert 'loki_31_seg.onnx' in report['missing_tooth']['warning']
    assert report['missing_tooth']['derived'] is True and report['missing_tooth']['source_model'] == 'loki_31_seg'
    assert report['missing_tooth']['class_count'] == 1
    monkeypatch.setattr(main, 'get_multi_detector', lambda: multi)
    response = client.post('/analyze', files={'file': ('x.png', png_bytes(), 'image/png')},
                           data={'models': 'missing_tooth'})
    assert response.status_code == 503
    assert 'Model file not found' in response.json()['detail']


def test_sync_loki_classes_build_preserves_by_name():
    from scripts.sync_loki_classes import build
    existing = {'model_id': 'loki_31_seg', 'classes': {
        '0': {'label_en': 'Caries', 'label_ar': 'تسوس', 'mapped_mo7_11': None},
        '1': {'label_en': 'Crown', 'label_ar': 'تاج سني', 'mapped_mo7_11': 'dental_crown'}}}
    data, needs_arabic = build(['Crown', 'Caries', 'Brand new'], existing)
    classes = data['classes']
    assert classes['0'] == {'label_en': 'Crown', 'label_ar': 'تاج سني', 'mapped_mo7_11': 'dental_crown'}
    assert classes['1'] == {'label_en': 'Caries', 'label_ar': 'تسوس', 'mapped_mo7_11': None}
    assert classes['2'] == {'label_en': 'Brand new', 'label_ar': 'Brand new', 'mapped_mo7_11': None}
    assert needs_arabic == ['Brand new']


def test_ultralytics_dict_metadata_through_fake_session(tmp_path):
    """Real exports store names as "{0: 'Caries', ...}"; labels and names_verified must work."""
    (tmp_path / 'loki_31_seg.onnx').touch()
    ultralytics_names = '{' + ', '.join(f"{i}: '{name}'" for i, name in enumerate(LO31_NAMES)) + '}'
    session = FakeSegSession(LO31_NAMES, all_classes=True)
    session.get_modelmeta = lambda: FakeMeta({'names': ultralytics_names})
    specs = [ModelSpec('loki_31_seg', 'Loki', tmp_path / 'loki_31_seg.onnx', lazy_load=True,
                       classes_file=ROOT / 'config' / 'loki_31_classes.json')]
    multi = MultiModelDetector(specs, session_factory=lambda p, providers=None: session)
    outcome = multi.analyze(Image.new('RGB', (64, 64)), .45, .35)
    assert len(outcome['detections']) == 31
    by_name = {d['class_name']: d for d in outcome['detections']}
    assert by_name['Missing teeth']['label'] == 'أسنان مفقودة'
    assert by_name['Missing teeth']['mapped_mo7_11'] == 'missing_tooth'
    report = multi.report()['models'][0]
    assert report['names_verified'] is True and report['classes'] == LO31_NAMES


def test_list_metadata_and_invalid_metadata_through_fake_session(tmp_path):
    (tmp_path / 'a.onnx').touch()
    (tmp_path / 'b.onnx').touch()
    list_session = FakeSession(['Alpha', 'Beta'])
    list_session.get_modelmeta = lambda: FakeMeta({'names': "['Alpha', 'Beta']"})
    detector = Detector(tmp_path / 'a.onnx', model_id='a', session=list_session)
    assert detector.names == ['Alpha', 'Beta'] and detector.names_verified is True

    bad_session = FakeSession(['Alpha'])
    bad_session.get_modelmeta = lambda: FakeMeta({'names': 'definitely not names'})
    detector = Detector(tmp_path / 'b.onnx', model_id='b', session=bad_session)
    assert detector.names == ['class_0']  # metadata unusable -> generated names
    assert detector.names_verified is False
    assert any('definitely not names' in warning for warning in detector.warnings)
