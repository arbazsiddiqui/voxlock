"""Sample-rate conversion and WAV files without soxr or soundfile, and without the model.

    python tests/test_resample.py      (or pytest tests/test_resample.py)
"""
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

import voxlock
from voxlock.core import read_wav, write_wav
from voxlock.realtime import _resamplers
from voxlock.resample import Resampler, resample

RATES = (8000, 11025, 16000, 24000, 32000, 44100, 48000)


def tone(freq, rate, sec=1.0):
    return np.sin(2 * np.pi * freq * np.arange(int(sec * rate)) / rate).astype(np.float32)


def error_db(y, ref):
    k = slice(len(ref) // 10, -len(ref) // 10)
    return 10 * np.log10(((y[k] - ref[k]) ** 2).mean() / (ref[k] ** 2).mean())


def test_a_tone_keeps_its_shape_and_position():
    for rate in RATES:
        for src, dst in ((rate, voxlock.SR), (voxlock.SR, rate)):
            for freq in (150, 1000, 3000):
                y = resample(tone(freq, src), src, dst)
                assert len(y) == dst and error_db(y, tone(freq, dst)) < -60, (src, dst, freq)


def test_nothing_folds_back():
    for rate in (24000, 44100, 48000):
        y = resample(tone(9500, rate), rate, voxlock.SR)
        assert 10 * np.log10((y[800:-800] ** 2).mean() / 0.5) < -60, rate


def test_chunk_size_does_not_matter():
    x = np.random.default_rng(0).standard_normal(48000).astype(np.float32)
    for src, dst in ((8000, 16000), (16000, 8000), (44100, 16000), (16000, 48000)):
        whole = Resampler(src, dst).push(x)
        for n in (1, 7, 160, 441, 5000) if src == 8000 else (160, 441, 5000):
            r = Resampler(src, dst)
            y = np.concatenate([r.push(x[i: i + n]) for i in range(0, len(x), n)])
            assert len(y) == len(whole) and np.abs(y - whole).max() < 1e-5, (src, dst, n)


def test_the_filters_wait_long_enough():
    for rate in (8000, 11025, 24000, 44100, 48000):
        for step in (rate // 100, rate // 50, 1024):
            down, up, hold = _resamplers(rate)
            n_in = n_out = 0
            for _ in range(300):
                n_in += step; n_out += len(up.push(down.push(np.zeros(step, np.float32))))
                assert n_in - n_out <= hold, (rate, step, n_in - n_out, hold)


def test_wav_files():
    x = 0.5 * tone(440, 16000)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.wav"
        write_wav(p, x)
        assert np.abs(voxlock.load_audio(p) - x).max() < 1 / 32768
        for width in (1, 2, 3, 4):
            q = np.rint(x.astype(np.float64) * (2 ** (8 * width - 1) - 1)).astype(np.int64)
            raw = (q + 128).astype(np.uint8).tobytes() if width == 1 else \
                np.stack([q, q], 1).astype("<i8").view(np.uint8).reshape(-1, 8)[:, :width].tobytes()
            with wave.open(str(p), "wb") as f:
                f.setnchannels(1 if width == 1 else 2); f.setsampwidth(width); f.setframerate(16000)
                f.writeframes(raw)
            y, sr = read_wav(p)
            assert sr == 16000 and y.shape == (16000, 1 if width == 1 else 2), width
            assert np.abs(y - x[:, None]).max() < 2 / 2 ** min(8 * width - 1, 22), width


def test_neither_library_is_imported():
    code = ("import sys; sys.modules['soxr'] = sys.modules['soundfile'] = None\n"
            "import voxlock.cli, voxlock.realtime as r\n"
            "assert all(r._resamplers(rate)[2] > 0 for rate in (8000, 48000)) and r._resamplers(16000)[2] == 0")
    subprocess.run([sys.executable, "-c", code], check=True)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
