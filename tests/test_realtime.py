"""The filters' engine when the model is too slow for the call, without the model.

    python tests/test_realtime.py      (or pytest tests/test_realtime.py)
"""
import logging
import time

import numpy as np

from voxlock import SR, realtime

FRAME = SR // 50


class Model:
    """Stands in for VoxLock: a stream that gives back the first `share` of the audio pushed into it, halved."""

    def __init__(self, share):
        self.share = share

    def stream(self, sample):
        self.n_in = self.n_out = 0
        return self

    def push(self, x):
        self.n_in += len(x)
        n = int(self.n_in * self.share) - self.n_out
        self.n_out += n
        return np.full(n, 0.25, np.float32)


def call(share, seconds):
    """The output of a call, and the warnings it logged. Each frame waits for the worker, so timing plays no part."""
    said, handler = [], logging.Handler()
    handler.emit = lambda r: said.append(r.getMessage())
    realtime.logger.addHandler(handler)
    keep, realtime.preload = realtime.preload, lambda **kw: Model(share)
    try:
        c = realtime.Caller(voice_sample=np.zeros(3 * SR, np.float32))
        c.start_segment(SR, FRAME)
        out = []
        for k in range(seconds * SR // FRAME):
            out.append(c.process(np.full(FRAME, 0.5, np.float32)))
            while c.taken < (k + 1) * FRAME:
                time.sleep(0.0001)
        c.close(); c.thread.join()
    finally:
        realtime.preload = keep
        realtime.logger.removeHandler(handler)
    return np.concatenate(out), said


def test_a_slow_model_is_reported_once():
    y, said = call(0.5, 30)
    assert y[-1] == 0.5                                  # the audio still goes through, unprocessed
    assert len(said) == 1 and "not keeping up" in said[0] and "100%" in said[0], said


def test_a_model_that_keeps_up_is_not():
    y, said = call(1.0, 30)
    assert y[-1] == 0.25 and not said, said


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
