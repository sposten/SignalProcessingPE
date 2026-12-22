"""Signal processing from scratch, in NumPy.

The building blocks from The "Pro Enough" Guide to Signal Processing. Written to be
read, not to be fast. test_sp.py checks every function here against SciPy or NumPy.
"""
import numpy as np


# --- decibels and levels ----------------------------------------------------------
def rms(x):
    """Root-mean-square level of real or complex samples."""
    return float(np.sqrt(np.mean(np.abs(x) ** 2)))


def db_power(ratio):
    return 10 * np.log10(ratio)


def db_amp(ratio):
    return 20 * np.log10(ratio)


def snr_db(clean, processed):
    """SNR of `processed` when the true signal is known: signal power / error power."""
    return db_power(np.mean(clean ** 2) / np.mean((processed - clean) ** 2))


# --- convolution ------------------------------------------------------------------
def convolve(x, h):
    """Full convolution: every input sample launches a scaled copy of h."""
    y = np.zeros(len(x) + len(h) - 1)
    for n, xn in enumerate(x):
        y[n:n + len(h)] += xn * h
    return y


# --- Fourier ----------------------------------------------------------------------
def dft(x):
    """The definition, straight from the formula. O(N^2)."""
    n = np.arange(len(x))
    return np.exp(-2j * np.pi * np.outer(n, n) / len(x)) @ x


def fft(x):
    """Recursive radix-2 FFT. Length must be a power of two."""
    x = np.asarray(x, dtype=complex)
    n = len(x)
    if n == 1:
        return x
    if n == 0 or n % 2:
        raise ValueError("length must be a power of two")
    even, odd = fft(x[0::2]), fft(x[1::2])
    twiddled = np.exp(-2j * np.pi * np.arange(n // 2) / n) * odd
    return np.concatenate([even + twiddled, even - twiddled])


def ifft(X):
    """Inverse FFT using the forward one and two conjugates."""
    return np.conj(fft(np.conj(X))) / len(X)


def goertzel_power(x, f, fs):
    """|X(f)|^2 of one block at one frequency, with a two-number memory."""
    coeff = 2 * np.cos(2 * np.pi * f / fs)
    s1 = s2 = 0.0
    for v in x:
        s1, s2 = v + coeff * s1 - s2, s1
    return s1 * s1 + s2 * s2 - coeff * s1 * s2


def hann(n):
    """Periodic Hann window, the right flavor for spectra."""
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)


def stft(x, nper, hop):
    """Rows are times, columns are frequency bins."""
    starts = range(0, len(x) - nper + 1, hop)
    return np.array([np.fft.rfft(x[s:s + nper] * hann(nper)) for s in starts])


def welch(x, fs, nper):
    """One-sided power spectral density, Hann window, 50% overlap."""
    w = hann(nper)
    frames = [x[s:s + nper] for s in range(0, len(x) - nper + 1, nper // 2)]
    P = np.mean([np.abs(np.fft.rfft((f - f.mean()) * w)) ** 2 for f in frames], axis=0)
    P /= fs * np.sum(w ** 2)
    P[1:-1 if nper % 2 == 0 else None] *= 2      # fold negative frequencies in
    return np.fft.rfftfreq(nper, 1 / fs), P


# --- filters ----------------------------------------------------------------------
def fir_lowpass(numtaps, fc, fs):
    """Windowed-sinc low-pass (Hamming window), gain exactly 1 at DC."""
    n = np.arange(numtaps) - (numtaps - 1) / 2
    h = 2 * fc / fs * np.sinc(2 * fc / fs * n) * np.hamming(numtaps)
    return h / h.sum()


def biquad(kind, f0, fs, q):
    """Biquad coefficients (b, a) from the Audio EQ Cookbook, a[0] = 1."""
    w = 2 * np.pi * f0 / fs
    alpha, c = np.sin(w) / (2 * q), np.cos(w)
    b = {"lowpass": [(1 - c) / 2, 1 - c, (1 - c) / 2],
         "highpass": [(1 + c) / 2, -(1 + c), (1 + c) / 2],
         "notch": [1, -2 * c, 1]}[kind]
    a = np.array([1 + alpha, -2 * c, 1 - alpha])
    return np.array(b) / a[0], a / a[0]


def run_biquad(b, a, x):
    """Transposed direct form II: two memory cells per section."""
    s1 = s2 = 0.0
    y = np.empty(len(x))
    for n, v in enumerate(x):
        out = b[0] * v + s1
        s1 = b[1] * v - a[1] * out + s2
        s2 = b[2] * v - a[2] * out
        y[n] = out
    return y


# --- changing the sample rate -------------------------------------------------------
def decimate_naive(x, h, m):
    """Filter everything, then throw away m-1 of every m results."""
    return np.convolve(x, h)[::m]


def decimate_polyphase(x, h, m):
    """Same answer, but only the samples that survive are ever computed."""
    n_out = (len(x) + len(h) - 1 + m - 1) // m
    y = np.zeros(n_out)
    for k in range(m):
        branch = h[k::m]                                   # every m-th tap
        delayed = np.concatenate([np.zeros(k), x])[::m]    # every m-th input
        part = np.convolve(delayed, branch)[:n_out]
        y[:len(part)] += part
    return y


# --- adaptive and analytic ----------------------------------------------------------
def nlms(reference, primary, taps, mu):
    """Normalized LMS noise canceller. Returns (error = cleaned signal, weights)."""
    w = np.zeros(taps)
    buf = np.zeros(taps)
    err = np.empty(len(primary))
    for n in range(len(primary)):
        buf = np.roll(buf, 1)
        buf[0] = reference[n]
        err[n] = primary[n] - w @ buf
        w += mu * err[n] * buf / (buf @ buf + 1e-9)
    return err, w


def analytic(x):
    """x + j*Hilbert(x): delete the negative frequencies, double the positive ones."""
    n = len(x)
    gain = np.zeros(n)
    gain[0] = 1
    gain[1:(n + 1) // 2] = 2
    if n % 2 == 0:
        gain[n // 2] = 1
    return np.fft.ifft(np.fft.fft(x) * gain)
