"""Sequential CPU batch queue - infrastructure module (no FastAPI imports).

One daemon worker thread processes submitted jobs one image at a time
(CPU-friendly on 16 GB / no CUDA). Job and per-image status live in the
AnalyticsStore so GET /batch/{job_id} can poll progress.
"""
import queue
import threading
import time
import uuid


class BatchQueue:
    """Lightweight local background queue for multi-image analysis."""

    def __init__(self, store, analyze_item):
        self.store = store
        self.analyze_item = analyze_item  # callable((filename, raw), confidence, iou, models) -> dict
        self._queue = queue.Queue()
        self._worker = None
        self._lock = threading.Lock()

    def submit(self, files, confidence, iou, models):
        """files: list of (filename, raw_bytes). Returns the job id."""
        job_id = uuid.uuid4().hex[:12]
        self.store.create_batch_job(job_id, [name for name, _ in files])
        self._queue.put((job_id, files, confidence, iou, models))
        self._ensure_worker()
        return job_id

    def _ensure_worker(self):
        with self._lock:
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._run, daemon=True)
                self._worker.start()

    def _run(self):
        while True:
            job_id, files, confidence, iou, models = self._queue.get()
            try:
                for index, item in enumerate(files):
                    self.store.update_batch_item(job_id, index, 'processing')
                    try:
                        result = self.analyze_item(item, confidence, iou, models)
                        self.store.update_batch_item(job_id, index, 'done', result)
                    except Exception as exc:  # keep the job going on per-image failures
                        self.store.update_batch_item(job_id, index, 'error',
                                                     {'error': f'{type(exc).__name__}: {exc}',
                                                      'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')})
                self.store.finish_batch_job(job_id, 'done')
            except Exception:
                self.store.finish_batch_job(job_id, 'error')
            finally:
                self._queue.task_done()
