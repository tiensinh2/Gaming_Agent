"""Optional per-run JSONL profiling. No model or GPU dependencies."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
from threading import Lock
from time import monotonic, perf_counter_ns
from uuid import uuid4


class Profiler:
    """Buffer scalar request records; flush in batches or at episode boundaries.

    Use one instance per run/process. Call close after all request workers join.
    File I/O at flush is synchronous; call flush outside the decision path when
    possible. A logging failure disables further writes, not gameplay.
    """

    def __init__(self, path: str | Path, *, enabled: bool = True,
                 batch_size: int = 64, flush_interval_s: float = 5.0):
        if batch_size < 1 or flush_interval_s <= 0:
            raise ValueError("Invalid profiling buffer settings")
        self.path = Path(path)
        self.enabled = enabled
        self.batch_size = batch_size
        self.flush_interval_s = flush_interval_s
        self._buffer = []
        self._lock = Lock()
        self._last_flush = monotonic()
        self.error = None
        self._closed = False
        self.written = 0

    @contextmanager
    def request(self, *, role: str, episode_id=None, frame_id=None,
                variant=None, request_id=None):
        """Yield a timing dict accepted by perception and ModelServer.request.

        Include failed requests; never record image bytes, prompts or replies.
        request_id is local unless explicitly propagated through the backend.
        """
        if not self.enabled or self._closed:
            yield None
            return
        record = dict(request_id=request_id or uuid4().hex, role=role,
                      episode_id=episode_id, frame_id=frame_id, variant=variant)
        start = perf_counter_ns()
        record["started_ns"] = start
        try:
            yield record
        except BaseException as exc:
            record["status"] = "error"
            record["error_type"] = type(exc).__name__
            raise
        else:
            record["status"] = "ok"
        finally:
            record["pipeline_total_ms"] = (perf_counter_ns() - start) / 1e6
            self.record(record)

    def record(self, record: dict) -> None:
        if not self.enabled:
            return
        with self._lock:
            if self._closed or not self.enabled:
                return
            # Caller supplies only JSON-compatible metrics, never raw payloads.
            self._buffer.append(dict(record))
            if (len(self._buffer) >= self.batch_size
                    or monotonic() - self._last_flush >= self.flush_interval_s):
                self._flush_locked()

    def _flush_locked(self) -> None:
        if not self._buffer:
            return
        try:
            data = "".join(json.dumps(row, allow_nan=False, separators=(",", ":"))
                           + "\n" for row in self._buffer)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(data)
            self.written += len(self._buffer)
        except (OSError, ValueError, TypeError) as exc:
            self.error = type(exc).__name__
            self.enabled = False
        finally:
            self._buffer.clear()
            self._last_flush = monotonic()

    def flush(self) -> None:
        with self._lock:
            self._flush_locked()

    def close(self) -> None:
        with self._lock:
            self._flush_locked()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
