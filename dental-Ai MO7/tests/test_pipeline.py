import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app import main
from app.inference import nms, postprocess, read_names

client = TestClient(app)


def test_index():
    response = client.get('/')
    assert response.status_code == 200
    assert 'text/html' in response.headers['content-type']


def test_utf8_filename(monkeypatch):
    class FakeDetector:
        names = ['caries', 'other', 'third']
        def analyze(self, image, confidence, iou):
            assert image.size == (8, 6)
            return [], 1.2
    monkeypatch.setattr(main, 'get_detector', lambda: FakeDetector())
    image = io.BytesIO()
    Image.new('RGB', (8, 6)).save(image, 'PNG')
    response = client.post('/analyze', files={'file': ('أشعة.png', image.getvalue(), 'image/png')})
    assert response.status_code == 200
    assert response.json()['filename'] == 'أشعة.png'
    assert response.json()['classes'] == FakeDetector.names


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
