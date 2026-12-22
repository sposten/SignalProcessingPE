"""Make the messy recording for "The Message in the Hum", with every ingredient kept.

Run it to write out/recording.wav (what Priya gets) and out/truth.npz (what she doesn't).
Everything here is synthetic.
"""
from pathlib import Path

import numpy as np

FS = 8000
SYMBOL = 640                                 # 80 ms per tone
TONES = 800 + 100 * np.arange(8)             # 800, 900, ... 1500 Hz: three bits each
CHARS = " ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,:;!?+-*/=()<>[]#@&%$'\"_^~"
MESSAGE = "PUMP 3 FAILED. VALVE OPEN. SEND ALEX."
assert len(CHARS) == len(set(CHARS)) == 64


def encode(text):
    """Text -> base-8 digits, two per character, plus a two-digit checksum."""
    codes = [CHARS.index(c) for c in text]
    codes.append(checksum(codes))
    return np.array([d for c in codes for d in (c // 8, c % 8)])


def checksum(codes):
    """Odd weights: any single wrong tone changes the sum, and most swaps do too."""
    return sum((2 * i + 1) * c for i, c in enumerate(codes)) % 64


def decode_digits(digits):
    """Base-8 digits -> (text, checksum_ok)."""
    codes = [8 * int(a) + int(b) for a, b in zip(digits[0::2], digits[1::2])]
    return "".join(CHARS[c] for c in codes[:-1]), codes[-1] == checksum(codes[:-1])


def ramp(n, edge=40):
    """5 ms raised-cosine fades so tones start and stop without a click."""
    w = np.ones(n)
    w[:edge] = 0.5 - 0.5 * np.cos(np.pi * (np.arange(edge) + 0.5) / edge)
    w[-edge:] = w[:edge][::-1]
    return w


def preamble():
    """A 200 ms chirp, 700 to 1600 Hz: easy to find, impossible to mistake for a tone."""
    t = np.arange(int(0.2 * FS)) / FS
    return np.sin(2 * np.pi * (700 * t + (1600 - 700) / (2 * t[-1]) * t ** 2)) * ramp(len(t))


def modulate(digits):
    t = np.arange(SYMBOL) / FS
    return np.concatenate([np.sin(2 * np.pi * TONES[d] * t) * ramp(SYMBOL) for d in digits])


def make(seed=11, amp=0.12, noise=0.15, hum=1.0, f0=60.027, drift=0.0, n_clicks=60,
         text=MESSAGE):
    """Return a dict: the recording plus each separate ingredient."""
    rng = np.random.default_rng(seed)
    body = np.concatenate([preamble(), modulate(encode(text))]) * amp
    start = int(0.83 * FS) + int(rng.integers(0, 400))
    clean = np.zeros(start + len(body) + FS)
    clean[start:start + len(body)] = body
    n = len(clean)
    t = np.arange(n) / FS

    # Mains hum: 25 harmonics, odd ones stronger, optionally drifting in frequency.
    phase = 2 * np.pi * np.cumsum(f0 + drift * (t / t[-1] - 0.5)) / FS
    buzz = np.zeros(n)
    for k in range(1, 26):
        a = hum * k ** -0.7 * (1.0 if k % 2 else 0.4)
        buzz += a * np.sin(k * phase + rng.uniform(0, 2 * np.pi))

    # White hiss, plus low-frequency rumble (leaky integration of more noise).
    hiss = rng.normal(0, noise, n)
    rumble = np.zeros(n)
    kick = rng.normal(0, 0.03, n)
    for i in range(1, n):
        rumble[i] = 0.995 * rumble[i - 1] + kick[i]

    clicks = np.zeros(n)
    for p in rng.integers(100, n - 100, n_clicks):
        m = np.arange(24)
        clicks[p:p + 24] += (rng.choice([-1, 1]) * rng.uniform(3, 8)
                             * np.exp(-m / 4) * np.cos(2 * np.pi * 0.31 * m))
    return dict(recording=clean + buzz + hiss + rumble + clicks, clean=clean, hum=buzz,
                hiss=hiss, rumble=rumble, clicks=clicks, start=start,
                digits=encode(text), body=slice(start, start + len(body)))


if __name__ == "__main__":
    from scipy.io import wavfile

    out = Path(__file__).parent / "out"
    out.mkdir(exist_ok=True)
    d = make()
    x = d["recording"]
    scale = 0.9 * 32767 / np.max(np.abs(x))
    wavfile.write(out / "recording.wav", FS, np.round(x * scale).astype(np.int16))
    np.savez_compressed(out / "truth.npz", scale=scale, **{k: d[k] for k in
                        ("clean", "hum", "hiss", "rumble", "clicks", "start", "digits")},
                        stop=d["body"].stop)
    print(f"{len(x) / FS:.2f} s, {len(d['digits'])} tones, peak {np.max(np.abs(x)):.2f}")
