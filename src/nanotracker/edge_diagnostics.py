"""Nonblocking JSON Lines diagnostics for edge tracking."""

import json
from queue import Full, Queue
from threading import Lock, Thread
from time import monotonic
from uuid import uuid4

from . import edge_config


class EdgeLog:
    """Open a new local log. Close after stopping all log producers."""

    def __init__(self, path, *, backend, models):
        self._file = open(path, "x", encoding="utf-8")
        self._queue = Queue(maxsize=edge_config.LOG_QUEUE_CAPACITY)
        self._lock = Lock()
        self._run = uuid4().hex
        self._start = monotonic()
        self._sequence = self._dropped = 0
        self.error = None
        self._thread = Thread(target=self._write, name="edge-diagnostics")
        self._thread.start()
        constants = {name: value for name, value in vars(edge_config).items() if name.isupper()}
        self.emit("run_started", backend=backend, models=models, constants=constants)

    def emit(self, event, **fields):
        with self._lock:
            self._sequence += 1
            record = dict(schema_version=edge_config.LOG_SCHEMA_VERSION, run_id=self._run,
                          sequence=self._sequence, event=event,
                          elapsed_ms=(monotonic() - self._start) * 1000, **fields)
            if self._dropped:
                record["dropped_records"] = self._dropped
            try:
                self._queue.put_nowait(record)
            except Full:
                self._dropped += 1
            else:
                self._dropped = 0

    def _write(self):
        with self._file:
            while (record := self._queue.get()) is not None:
                if self.error is None:
                    try:
                        self._file.write(json.dumps(record, allow_nan=False) + "\n")
                        self._file.flush()
                    except (OSError, ValueError, TypeError) as error:
                        self.error = error

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._queue.put(None)
        self._thread.join()
        if self.error is not None and exc[0] is None:
            raise self.error
