#!/usr/bin/env python3
"""Local end-to-end smoke check for Windows with real loki weights.

Runs against a live server (start it first in another terminal):
    uvicorn app.main:app --host 127.0.0.1 --port 8000
Then:
    python scripts\smoke_local.py path\to\panoramic.png [http://127.0.0.1:8000]

Standard library only (no requests). Prints for /health, /models and two
/analyze runs with loki_31_seg: status codes, classes found, latencies,
whether the second call hit the result cache, and process memory in MB.
"""
import json
import mimetypes
import sys
import time
import urllib.request
import uuid
from pathlib import Path


def rss_mb():
    """Current process RSS in MB (Windows process counters; resource elsewhere)."""
    try:
        import ctypes
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong),
                        ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                        ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                        ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        return counters.WorkingSetSize / (1024 * 1024)
    except Exception:
        try:
            import resource
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        except Exception:
            return float('nan')


def get(url):
    start = time.perf_counter()
    with urllib.request.urlopen(url, timeout=120) as response:
        body = response.read()
        status = response.status
    return status, body, (time.perf_counter() - start) * 1000


def post_analyze(base, image_path, models='loki_31_seg', confidence=0.25, iou=0.45):
    boundary = uuid.uuid4().hex
    filename = image_path.name
    mime = mimetypes.guess_type(filename)[0] or 'application/octet-stream'
    parts = []
    for name, value in (('confidence', str(confidence)), ('iou', str(iou)), ('models', models)):
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
                 f'Content-Type: {mime}\r\n\r\n'.encode())
    parts.append(image_path.read_bytes())
    parts.append(f'\r\n--{boundary}--\r\n'.encode())
    request = urllib.request.Request(f'{base}/analyze', data=b''.join(parts), method='POST')
    request.add_header('Content-Type', f'multipart/form-data; boundary={boundary}')
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=600) as response:
        body = response.read()
        status = response.status
    return status, body, (time.perf_counter() - start) * 1000


def describe(body):
    data = json.loads(body)
    detections = data.get('detections', [])
    classes = sorted({f'{d["class_name"]} / {d.get("label", "")}' for d in detections})
    mask_sizes = [d['mask']['size'] for d in detections if d.get('mask')]
    return data, detections, classes, mask_sizes


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    image_path = Path(argv[1])
    base = (argv[2] if len(argv) > 2 else 'http://127.0.0.1:8000').rstrip('/')
    if not image_path.is_file():
        print(f'Image not found (pass the path to an existing image file): {image_path}', file=sys.stderr)
        return 1

    print(f'server: {base}')
    print(f'client RSS before: {rss_mb():.1f} MB')
    status, body, wall = get(f'{base}/health')
    health = json.loads(body)
    print(f'/health  -> {status} in {wall:.1f} ms: {health}')
    status, body, wall = get(f'{base}/models')
    report = json.loads(body)
    print(f'/models  -> {status} in {wall:.1f} ms')
    for model in report.get('models', []):
        if model.get('derived') or model.get('status') in ('missing', 'no_weights', 'lazy', 'loaded'):
            note = f" (derived from {model['source_model']})" if model.get('derived') else ''
            print(f"  - {model['id']}: status={model['status']} classes={model['class_count']}"
                  f" names_verified={model.get('names_verified')}{note}")
    loki = next((m for m in report.get('models', []) if m['id'] == 'loki_31_seg'), {})
    print(f"loki_31_seg names_verified: {loki.get('names_verified')}")

    for run in (1, 2):
        status, body, wall = post_analyze(base, image_path)
        if status != 200:
            print(f'/analyze run {run} -> {status} in {wall:.1f} ms: {body[:400].decode("utf-8", "replace")}')
            return 1
        data, detections, classes, mask_sizes = describe(body)
        inference_ms = data['timings']['inference_ms']
        cache_hit = run == 2 and inference_ms == 0.0
        print(f'/analyze run {run} -> 200 in {wall:.1f} ms (inference {inference_ms} ms, '
              f'{len(detections)} detections){" - CACHE HIT" if cache_hit else ""}')
        for name in classes:
            print(f'    found: {name}')
        if mask_sizes:
            print(f'    masks: {len(mask_sizes)} with size {mask_sizes[0]} '
                  f'(image is {data["width"]}x{data["height"]})')
        if run == 2 and not cache_hit:
            print('    note: expected the second call to be a cache hit (inference 0.0 ms)')
    print(f'client RSS after: {rss_mb():.1f} MB')
    print(f'server RSS (from /health): {health.get("rss_mb", "n/a")} MB')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
