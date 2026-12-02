"""Run native inference outside the edge scheduler so it can be restarted."""

from multiprocessing import get_context
from time import monotonic

from . import edge_config


def _serve(pipe, factory):
    with pipe:
        try:
            tracker = detector = None
            pipe.send(None)
            while True:
                method, args, kwargs = pipe.recv()
                try:
                    if tracker is None:
                        tracker, detector = factory()
                    result = list(detector(*args)) if method == "detect" else getattr(tracker, method)(*args, **kwargs)
                    pipe.send((True, result))
                except Exception as error:
                    pipe.send((False, f"{type(error).__name__}: {error}"))
        except (EOFError, BrokenPipeError):
            pass


class InferenceProcess:
    """Bridge for model factories that can be pickled by multiprocessing spawn."""

    def __init__(self, factory):
        self._factory = factory
        self._process = self._pipe = None

    def start_job(self, started):
        self._deadline = started + edge_config.INFERENCE_STALL_SECONDS

    def _call(self, method, *args, **kwargs):
        if self._process is None:
            # Spawn isolates native runtimes so a stalled inference call can be terminated safely.
            context = get_context("spawn")
            pipe, child = context.Pipe()
            process = context.Process(target=_serve, args=(child, self._factory), daemon=True)
            try:
                process.start()
            except BaseException:
                pipe.close()
                raise
            finally:
                child.close()
            self._pipe, self._process = pipe, process
            self._receive()
        if monotonic() >= self._deadline:
            raise TimeoutError("Inference deadline exceeded")
        self._pipe.send((method, args, kwargs))
        ok, value = self._receive()
        if not ok:
            raise RuntimeError(value)
        return value

    def _receive(self):
        if not self._pipe.poll(max(0, self._deadline - monotonic())):
            raise TimeoutError("Inference deadline exceeded")
        return self._pipe.recv()

    def init(self, *args):
        return self._call("init", *args)

    def update(self, *args, **kwargs):
        return self._call("update", *args, **kwargs)

    def appearance_similarity(self, *args):
        return self._call("appearance_similarity", *args)

    def detect(self, *args):
        return self._call("detect", *args)

    def close(self):
        if self._process is not None:
            self._pipe.close()
            if self._process.is_alive():
                self._process.kill()
            self._process.join()
            self._process.close()
            self._process = self._pipe = None
