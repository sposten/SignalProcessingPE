"""Clean and decode the recording. Each step is one small function."""
from pathlib import Path

import numpy as np
from scipy import signal

import sp
from message_make import FS, SYMBOL, TONES, decode_digits, preamble

HARMONICS = 25


def find_clicks(x, fs=FS, threshold=6.0, pad=12):
    """True where a sample is damaged. Looks above 2.5 kHz, where only clicks are loud."""
    hp = signal.firwin(65, 2500, fs=fs, pass_zero=False)
    env = np.abs(np.convolve(x, hp, mode="same"))
    sigma = np.median(env) / 0.6745                  # robust: clicks can't inflate it
    bad = env > threshold * sigma
    return np.convolve(bad, np.ones(2 * pad + 1), mode="same") > 0.5


def hum_columns(n, f0, fs=FS, harmonics=HARMONICS):
    t = np.arange(n) / fs
    return np.hstack([np.c_[np.cos(w * t), np.sin(w * t)]
                      for w in 2 * np.pi * f0 * np.arange(1, harmonics + 1)])


def fit_hum(x, good, f0):
    """Least-squares amplitudes for every harmonic, using only undamaged samples."""
    A = hum_columns(len(x), f0)
    coef = np.linalg.solve(A[good].T @ A[good], A[good].T @ x[good])
    hum = A @ coef
    return hum, float(np.mean((x - hum)[good] ** 2))


def find_hum_frequency(x, good, guess=60.0, span=0.2):
    """Coarse-to-fine search for the fundamental that leaves the least behind."""
    for step in (span / 4, span / 20, span / 100, span / 500):
        grid = guess + step * np.arange(-5, 6)
        guess = grid[np.argmin([fit_hum(x, good, f)[1] for f in grid])]
    return float(guess)


def fit_hum_drifting(x, good, block=FS):
    """For hum that wanders: refit in 1 s blocks, 50% overlap, crossfaded with Hann."""
    hop = block // 2
    pad = np.pad(x, block)
    ok = np.pad(good, block)
    out = np.zeros(len(pad))
    guess = find_hum_frequency(x, good)
    for s in range(0, len(pad) - block + 1, hop):
        seg, g = pad[s:s + block], ok[s:s + block]
        if g.sum() < block // 4:                       # mostly padding: nothing to fit
            continue
        f = find_hum_frequency(seg, g, guess, span=0.4)
        out[s:s + block] += sp.hann(block) * fit_hum(seg, g, f)[0]
    return out[block:-block]


def bandpass(x, lo=650, hi=1650, taps=201, fs=FS):
    """Linear-phase FIR with its delay removed."""
    h = signal.firwin(taps, [lo, hi], fs=fs, pass_zero=False)
    return np.convolve(x, h, mode="same")


def find_start(x):
    """Matched filter for the preamble. Returns (first sample, peak / next-best ratio)."""
    mf = np.abs(np.correlate(x, preamble(), mode="valid"))
    k = int(np.argmax(mf))
    others = mf.copy()
    others[max(0, k - 80):k + 80] = 0
    return k, float(mf[k] / others.max())


def tone_powers(x, start, n_symbols):
    """Goertzel power for each symbol (row) and tone (column)."""
    first = start + len(preamble())
    return np.array([[sp.goertzel_power(x[s:s + SYMBOL], f, FS) for f in TONES]
                     for s in first + SYMBOL * np.arange(n_symbols)])


def clean(x, drifting=False):
    """The whole chain. Returns the cleaned signal and what was learned on the way."""
    bad = find_clicks(x)
    f0 = find_hum_frequency(x, ~bad)
    hum = fit_hum_drifting(x, ~bad) if drifting else fit_hum(x, ~bad, f0)[0]
    y = np.where(bad, 0.0, x - hum)
    return bandpass(y), dict(bad=bad, f0=f0, hum=hum)


def decode(y, n_symbols):
    start, sharpness = find_start(y)
    P = tone_powers(y, start, n_symbols)
    digits = P.argmax(axis=1)
    ranked = np.sort(P, axis=1)
    margin_db = 10 * np.log10((ranked[:, -1] + 1e-12) / (ranked[:, -2] + 1e-12))
    text, ok = decode_digits(digits)
    return dict(start=start, sharpness=sharpness, digits=digits, text=text, ok=ok,
                margin_db=margin_db, powers=P)


if __name__ == "__main__":
    from scipy.io import wavfile

    out = Path(__file__).parent / "out"
    fs, raw = wavfile.read(out / "recording.wav")
    truth = np.load(out / "truth.npz")
    x = raw / truth["scale"]
    y, info = clean(x)
    r = decode(y, len(truth["digits"]))
    print(f"hum at {info['f0']:.3f} Hz, {info['bad'].mean():.1%} of samples masked")
    b = slice(int(truth["start"]), int(truth["stop"]))    # judge only where the message is
    before, after = (sp.snr_db(truth["clean"][b], z[b]) for z in (x, y))
    print(f"SNR {before:.1f} dB -> {after:.1f} dB")
    print(f"{r['text']!r}  checksum {'OK' if r['ok'] else 'BAD'}")
    wavfile.write(out / "cleaned.wav", fs, np.round(0.8 * 32767 * y / np.abs(y).max())
                  .astype(np.int16))
