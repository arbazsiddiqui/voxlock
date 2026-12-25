"""Sample-rate conversion in numpy, streaming: a windowed-sinc filter bank, one phase per output position."""
import math

import numpy as np


class Resampler:
    """`src` Hz to `dst` Hz, chunk by chunk. Output sample i sits at input time i * src / dst: the stream adds no
    delay, it only holds back the last `half` input samples until what follows them arrives."""

    ZEROS, BETA, ROLLOFF = 24, 8.0, 0.95       # zero crossings each side, Kaiser window, share of the band kept

    def __init__(self, src, dst):
        g = math.gcd(src, dst)
        self.up, self.down = dst // g, src // g
        band = min(1.0, dst / src)
        self.half = math.ceil(self.ZEROS / band)
        t = np.arange(1 - self.half, self.half + 1)[None] - np.arange(self.up)[:, None] / self.up
        window = np.i0(self.BETA * np.sqrt(np.clip(1 - (t / self.half) ** 2, 0, 1)))
        bank = np.sinc(self.ROLLOFF * band * t) * window
        self.bank = (bank / bank.sum(1, keepdims=True)).astype(np.float32)
        self.buf = np.zeros(self.half - 1, np.float32)     # input the next outputs still need
        self.at = 1 - self.half                            # position of buf[0] in the input
        self.n = 0                                         # output samples so far

    def push(self, x):
        self.buf = np.concatenate([self.buf, np.asarray(x, np.float32)])
        ready = self.at + len(self.buf) - self.half        # outputs before this input position have all they need
        stop = max(self.n, -(-ready * self.up // self.down))
        at = np.arange(self.n, stop) * self.down
        first = at // self.up + 1 - self.half - self.at
        y = np.einsum("ij,ij->i", self.buf[first[:, None] + np.arange(2 * self.half)], self.bank[at % self.up])
        self.n = stop
        drop = stop * self.down // self.up + 1 - self.half - self.at
        self.buf = self.buf[drop:]; self.at += drop
        return y

    def flush(self):
        """The samples still held back, as if silence followed."""
        return self.push(np.zeros(self.half, np.float32))


def resample(x, src, dst):
    """A whole recording."""
    r = Resampler(src, dst)
    return np.concatenate([*(r.push(x[i: i + src]) for i in range(0, len(x), src)), r.flush()])[: -(-len(x) * dst // src)]
