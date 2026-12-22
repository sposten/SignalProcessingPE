"""Cross-checks: every from-scratch function in sp.py against NumPy or SciPy."""
import numpy as np
import pytest
from scipy import signal

import sp

rng = np.random.default_rng(1)
X = rng.normal(size=256)
FS = 8000.0


def test_levels():
    assert sp.rms(np.sin(2 * np.pi * np.arange(1000) / 100)) == pytest.approx(1 / np.sqrt(2))
    assert sp.db_amp(10) == sp.db_power(100) == 20


def test_convolve():
    h = rng.normal(size=17)
    assert np.allclose(sp.convolve(X, h), np.convolve(X, h))


def test_dft_and_fft():
    assert np.allclose(sp.dft(X), np.fft.fft(X))
    assert np.allclose(sp.fft(X), np.fft.fft(X))
    assert np.allclose(sp.ifft(sp.fft(X)), X)
    with pytest.raises(ValueError):
        sp.fft(np.ones(12))


@pytest.mark.parametrize("f", [0, 31.25, 440.0, 1234.5, 4000])
def test_goertzel(f):
    n = np.arange(len(X))
    direct = np.abs(np.sum(X * np.exp(-2j * np.pi * f * n / FS))) ** 2
    assert sp.goertzel_power(X, f, FS) == pytest.approx(direct, rel=1e-6)


def test_welch():
    x = rng.normal(size=8000)
    f1, p1 = sp.welch(x, FS, 512)
    f2, p2 = signal.welch(x, FS, nperseg=512)
    assert np.allclose(f1, f2) and np.allclose(p1, p2)


def test_stft_matches_shorttimefft():
    S = sp.stft(X, 64, 16)
    sft = signal.ShortTimeFFT(signal.windows.hann(64, sym=False), hop=16, fs=FS)
    ref = np.abs(sft.stft(X, p0=2, p1=2 + len(S)))     # first full frame is centered at 32
    assert np.allclose(np.abs(S).T, ref)


def test_fir():
    assert np.allclose(sp.fir_lowpass(51, 1000, FS), signal.firwin(51, 1000, fs=FS))


@pytest.mark.parametrize("kind", ["lowpass", "highpass", "notch"])
def test_biquad(kind):
    b, a = sp.biquad(kind, 900, FS, np.sqrt(0.5))
    assert np.allclose(sp.run_biquad(b, a, X), signal.lfilter(b, a, X))
    if kind != "notch":                                 # Q = 0.7071 is a Butterworth
        b2, a2 = signal.butter(2, 900, kind, fs=FS)
    else:
        b2, a2 = signal.iirnotch(900, np.sqrt(0.5), fs=FS)
    w = np.linspace(10, 3900, 50)
    h1, h2 = (signal.freqz(*c, worN=w, fs=FS)[1] for c in ((b, a), (b2, a2)))
    if kind != "notch":
        assert np.allclose(h1, h2)
    else:                                               # slightly different Q convention
        assert abs(signal.freqz(b, a, worN=[900], fs=FS)[1][0]) < 1e-9


@pytest.mark.parametrize("m", [2, 3, 4, 5])
@pytest.mark.parametrize("n", [256, 257, 259])
def test_polyphase(m, n):
    x = rng.normal(size=n)
    h = sp.fir_lowpass(41, 700, FS)
    a, b = sp.decimate_naive(x, h, m), sp.decimate_polyphase(x, h, m)
    assert np.allclose(a, b)
    ref = signal.upfirdn(h, x, down=m)
    assert np.allclose(a[:len(ref)], ref[:len(a)])


def test_analytic():
    assert np.allclose(sp.analytic(X), signal.hilbert(X))
    assert np.allclose(sp.analytic(X[:-1]), signal.hilbert(X[:-1]))


def test_nlms_finds_the_path():
    ref = rng.normal(size=5000)
    path = np.array([0.5, -0.3, 0.2, 0.1])
    _, w = sp.nlms(ref, np.convolve(ref, path)[:5000], 4, 0.5)
    assert np.allclose(w, path, atol=1e-6)
