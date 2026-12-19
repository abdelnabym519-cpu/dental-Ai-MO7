import base64
import io

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

client = TestClient(app)


def png_data_url(size=(64, 48)):
    buffer = io.BytesIO()
    Image.new('RGB', size, (20, 40, 60)).save(buffer, 'PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')


def pdf_payload(**overrides):
    payload = {
        'filename': 'panoramic.png',
        'detections': [{'class_id': 0, 'class_name': 'mo7_caries', 'label': 'تسوس',
                        'confidence': 0.91, 'box': {'x1': 1, 'y1': 2, 'x2': 3, 'y2': 4},
                        'model_id': 'mo7_core', 'model_name': 'MO7 Core (3-class)'}],
        'models_used': [{'model_id': 'mo7_core', 'model_name': 'MO7 Core (3-class)',
                         'status': 'ok', 'detections': 1, 'timings_ms': 12.3}],
        'timings': {'inference_ms': 12.3, 'total_ms': 20.5, 'per_model_ms': {'mo7_core': 12.3}},
        'image_base64': png_data_url(),
    }
    payload.update(overrides)
    return payload


def test_report_pdf_returns_pdf_bytes():
    response = client.post('/report/pdf', json=pdf_payload())
    assert response.status_code == 200
    assert response.headers['content-type'] == 'application/pdf'
    assert 'dental_report.pdf' in response.headers.get('content-disposition', '')
    body = response.content
    assert body.startswith(b'%PDF') and len(body) > 400


def test_report_pdf_accepts_label_ar_and_loki_detections():
    payload = pdf_payload(detections=[
        {'class_id': 6, 'class_name': 'Missing teeth', 'label': 'أسنان مفقودة',
         'label_ar': 'أسنان مفقودة', 'confidence': 0.8, 'mapped_mo7_11': 'missing_tooth',
         'box': {'x1': 0, 'y1': 0, 'x2': 10, 'y2': 10}, 'model_id': 'loki_31_seg',
         'model_name': 'Loki 31-class Seg'}])
    response = client.post('/report/pdf', json=payload)
    assert response.status_code == 200
    assert response.content.startswith(b'%PDF')


def test_report_pdf_without_image_or_results():
    response = client.post('/report/pdf', json={'filename': 'x.png'})
    assert response.status_code == 200
    assert response.headers['content-type'] == 'application/pdf'
    assert response.content.startswith(b'%PDF') and len(response.content) > 200


def test_report_pdf_rejects_invalid_base64_image():
    response = client.post('/report/pdf', json=pdf_payload(image_base64='!!!not base64!!!'))
    assert response.status_code == 400


def test_report_pdf_rejects_non_image_payload():
    response = client.post('/report/pdf', json=pdf_payload(image_base64=base64.b64encode(b'nope').decode()))
    assert response.status_code == 400


def test_report_pdf_validates_with_pydantic():
    response = client.post('/report/pdf', json={'detections': [{'class_id': 'not-an-int'}]})
    assert response.status_code == 422


def test_labels_endpoint_serves_resolver_map():
    response = client.get('/labels')
    assert response.status_code == 200
    labels = response.json()
    assert labels['caries'] == 'تسوس'
    assert labels['Missing teeth'] == 'أسنان مفقودة'
