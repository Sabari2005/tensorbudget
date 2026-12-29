import os
import threading
import time
from contextlib import contextmanager

from .execution import _rss


class PhaseProfiler:
    def __init__(self, interval=0.005):
        self.interval = interval
        self.records = {}
        self.active = None
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = None

    def __enter__(self):
        self.thread = threading.Thread(target=self._monitor,daemon=True)
        self.thread.start()
        return self

    def __exit__(self,*args):
        self.stop.set()
        self.thread.join()

    def _sample(self):
        if self.active is None:
            return
        value = _rss(os.getpid())
        if value is None:
            return
        record = self.records[self.active]
        record["samples"] += 1
        record["sampled_peak_rss_bytes"] = max(record["sampled_peak_rss_bytes"] or 0,value)

    def _monitor(self):
        while not self.stop.wait(self.interval):
            with self.lock:
                self._sample()

    @contextmanager
    def measure(self,name):
        with self.lock:
            if self.active is not None:
                raise RuntimeError("phase measurements may not overlap")
            record = self.records.setdefault(name,{"calls":0,"seconds":0.0,"samples":0,"sampled_peak_rss_bytes":None})
            record["calls"] += 1
            self.active = name
            self._sample()
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter()-start
            with self.lock:
                self._sample()
                record["seconds"] += elapsed
                self.active = None

    def evidence(self):
        with self.lock:
            return {k:dict(v) for k,v in self.records.items()}
