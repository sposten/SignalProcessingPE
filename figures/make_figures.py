"""Rebuild every figure in the guide. All data is synthetic.

uv run --no-project --with numpy --with scipy --with matplotlib python figures/make_figures.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.fft import dctn, idctn

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "code"))
import sp
from message_clean import clean, decode
from message_make import FS, TONES, make

BLUE, ORANGE, INK, GRAY = "#2563eb", "#ea580c", "#0f172a", "#64748b"
plt.rcParams.update({"svg.fonttype": "none", "font.family": "sans-serif", "font.size": 10.5,
                     "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRAY, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "lines.linewidth": 1.6,
                     "axes.grid": True, "grid.color": "#e2e8f0", "grid.linewidth": 0.7,
                     "axes.axisbelow": True, "legend.frameon": False, "figure.facecolor": "white",
                     "savefig.facecolor": "white", "svg.hashsalt": "pe"})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(HERE / name, dpi=200, metadata={"Date": None} if name.endswith("svg") else None)
    plt.close(fig)


def db(x):
    return 20 * np.log10(np.abs(x) + 1e-12)


def fig01():
    fig, ax = plt.subplots(figsize=(6.5, 3.1))
    f = np.linspace(0, 16, 1601)
    ax.plot(f, abs(f - 8 * np.round(f / 8)), color=BLUE)
    ax.axvline(4, color=GRAY, ls="--", lw=1)
    ax.text(4.1, 4.35, "Nyquist, 4 kHz", color=GRAY)
    for true, al, tx, ty in ((5, 3, 6.6, 3.25), (7, 1, 9.6, .3)):
        ax.plot([true, true, 0], [0, al, al], color=ORANGE, ls=":", lw=1.4)
        ax.plot(true, al, "o", ms=8, mfc="white", mec=ORANGE, mew=2)
        ax.annotate(f"{true} kHz appears at {al} kHz", (true, al), (tx, ty),
                    arrowprops=dict(arrowstyle="-", color=GRAY))
    ax.set(xlabel="True frequency (kHz)", ylabel="Apparent frequency (kHz)", xlim=(0, 16), ylim=(0, 4.8))
    save(fig, "fig01_folding.svg")


def fig02():
    fs, step = 8000, 2 / 256
    t = np.arange(8 * fs) / fs
    x = 0.7 * step * np.sin(2 * np.pi * 200 * t)
    rng = np.random.default_rng(1)
    dither = (rng.uniform(-.5, .5, t.size) + rng.uniform(-.5, .5, t.size)) * step
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 4), sharex=True, sharey=True)
    for ax, y, name, c in ((axes[0], np.round(x / step), "No dither: false harmonics", ORANGE),
                           (axes[1], np.round((x + dither) / step), "With dither: one tone, plain hiss", BLUE)):
        w = signal.windows.hann(fs, sym=False)
        S = np.sqrt(np.mean([np.abs(np.fft.rfft(b * w)) ** 2 for b in y.reshape(8, fs)], axis=0))
        ax.plot(db(2 * S / w.sum()), color=c, lw=1)
        ax.set(ylim=(-85, 5), xlim=(0, 4000), ylabel="dB re 1 step")
        ax.set_title(name, loc="left", fontsize=10.5)
    axes[1].set_xlabel("Frequency (Hz)")
    save(fig, "fig02_dither.svg")


def fig03():
    x, h = [2, 1, 3], np.array([1, .5, .25])
    fig, axes = plt.subplots(4, 1, figsize=(6.5, 4.8), sharex=True, sharey=True)
    total = np.zeros(6)
    for k, (ax, v, c, m) in enumerate(zip(axes, x, (BLUE, ORANGE, GRAY), "osD")):
        y = np.zeros(6)
        y[k:k + 3] = v * h
        total += y
        n = np.arange(k, k + 3)
        ax.vlines(n, 0, v * h, color=c, lw=2.5)
        ax.plot(n, v * h, m, color=c, ms=6)
        ax.set_title(f"Sample {k} (height {v}) launches {v} × h", loc="right", fontsize=10)
    ax = axes[3]
    n = np.arange(5)
    ax.vlines(n, 0, total[:5], color=INK, lw=2.5)
    ax.plot(n, total[:5], "o", color=INK, ms=6)
    for i in n:
        ax.text(i + .1, total[i] + .15, f"{total[i]:g}", fontsize=10)
    ax.set_title("Sum = output y", loc="right", fontsize=10)
    ax.set(xlabel="Sample n", ylim=(0, 5.6), xlim=(-.4, 5.4))
    save(fig, "fig03_convolution.svg")


def fig04():
    t = np.linspace(0, 1, 2001)
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.plot(t, np.where(t < .5, 1, -1), color=GRAY, lw=1, ls="--", label="square wave")
    for terms, c, ls, lw in ((1, GRAY, ":", 2), (5, ORANGE, "--", 1.6), (25, BLUE, "-", 1.3)):
        k = 2 * np.arange(terms) + 1
        ax.plot(t, 4 / np.pi * (np.sin(2 * np.pi * np.outer(t, k)) / k).sum(1), color=c, ls=ls, lw=lw,
                label=f"{terms} harmonic{'s' * (terms > 1)}")
    ax.annotate("overshoot stays about 9%\nof the jump", (.022, 1.18), (.1, 1.75),
                arrowprops=dict(arrowstyle="->", color=INK), va="center")
    ax.set(xlabel="Time (periods)", ylabel="Value", ylim=(-1.5, 2.1), xlim=(0, 1))
    ax.legend(loc="lower left", fontsize=9.5)
    save(fig, "fig04_gibbs.svg")


def fig05():
    fs = N = 1000
    t = np.arange(N) / fs
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 4.3), sharex=True, sharey=True)
    weak = 0.001 * np.sin(2 * np.pi * 140 * t)
    for ax, w, name in ((axes[0], np.ones(N), "No window"), (axes[1], sp.hann(N), "Hann window")):
        for f, c, ls, lab in ((100, GRAY, "--", "tone exactly on a bin (100 Hz)"),
                              (100.5, BLUE, "-", "tone between bins (100.5 Hz)")):
            A = db(2 * np.fft.rfft((np.sin(2 * np.pi * f * t) + weak) * w) / w.sum())
            ax.plot(np.maximum(A, -130), color=c, ls=ls, lw=1.4, label=lab)
        ax.set(ylim=(-125, 8), xlim=(60, 180), ylabel="dB")
        ax.set_title(name, loc="left", fontsize=10.5)
    axes[0].annotate("weak tone at 140 Hz:\nburied for the solid curve", (140, -44), (147, -18),
                     arrowprops=dict(arrowstyle="->", color=INK), va="center", fontsize=9.5)
    axes[1].annotate("weak tone visible", (140, -60), (148, -38),
                     arrowprops=dict(arrowstyle="->", color=INK), va="center", fontsize=9.5)
    axes[1].legend(loc="upper right", fontsize=9)
    axes[1].set_xlabel("Frequency (Hz)")
    save(fig, "fig05_leakage.svg")


def spec(ax, x, fs, nper, hop, vrange=60, vmax=None):
    S = db(sp.stft(np.pad(x, nper // 2), nper, hop)).T
    vmax = S.max() if vmax is None else vmax
    return ax.imshow(S, origin="lower", aspect="auto", cmap="cividis", vmin=vmax - vrange, vmax=vmax,
                     extent=(0, len(x) / fs, 0, fs / 2000), interpolation="nearest")


def fig06():
    fs = 8000
    t = np.arange(fs) / fs
    x = signal.chirp(t, 500, 1, 3000) + np.sin(2 * np.pi * 3400 * t)
    x[2400:2404] += 25
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.2), sharey=True)
    for ax, n in zip(axes, (128, 1024)):
        spec(ax, x, fs, n, 32)
        ax.grid(False)
        ax.set_title(f"{n * 1000 // fs} ms blocks", loc="left", fontsize=10.5)
        ax.set_xlabel("Time (s)")
    axes[0].set_ylabel("Frequency (kHz)")
    save(fig, "fig06_spectrograms.svg")


def fig07():
    w0, r = np.pi / 3, .9
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 3.2), gridspec_kw=dict(width_ratios=(1, 1.2)))
    th = np.linspace(0, 2 * np.pi, 400)
    a.plot(np.cos(th), np.sin(th), color=GRAY, lw=1.2)
    for s in (1, -1):
        a.plot(np.cos(w0), s * np.sin(w0), "o", ms=10, mfc="white", mec=BLUE, mew=2)
        a.plot(r * np.cos(w0), s * r * np.sin(w0), "x", ms=8, color=ORANGE, mew=2.4)
    a.text(.62, .92, "zero (o)", color=BLUE)
    a.text(-.55, .3, "pole (x)", color=ORANGE)
    a.text(1.06, .05, "0 Hz")
    a.text(-1.1, .05, "Nyquist", ha="right")
    a.set(aspect="equal", xlim=(-2.4, 1.9), ylim=(-1.3, 1.3), xlabel="Real", ylabel="Imaginary")
    z = np.exp(1j * w0)
    w, H = signal.freqz(np.poly([z, z.conj()]).real, np.poly([r * z, r * z.conj()]).real, worN=3001)
    b.plot(w / np.pi, np.maximum(db(H), -50), color=BLUE)
    b.set(xlabel="Frequency (fraction of Nyquist)", ylabel="Gain (dB)", xlim=(0, 1), ylim=(-50, 5))
    save(fig, "fig07_polezero.svg")


def fig08():
    fs, N = 8000, 61
    fig, ax = plt.subplots(figsize=(6.5, 3.3))
    f = np.linspace(0, 4000, 4001)
    for h, c, ls, lab in ((signal.firwin(N, 1150, fs=fs), ORANGE, "--", "window method (Hamming)"),
                          (signal.remez(N, [0, 1000, 1300, 4000], [1, 0], fs=fs), BLUE, "-", "Parks–McClellan")):
        ax.plot(f, np.maximum(db(signal.freqz(h, worN=f, fs=fs)[1]), -95), color=c, ls=ls, lw=1.4, label=lab)
    ax.axvspan(1000, 1300, fc="#e2e8f0", ec=GRAY, hatch="///", lw=0, alpha=.6)
    ax.text(1340, -32, "transition band (hatched)", fontsize=9.5)
    ax.set(xlabel="Frequency (Hz)", ylabel="Gain (dB)", ylim=(-92, 8), xlim=(0, 4000))
    ax.legend(loc="upper right", bbox_to_anchor=(1, .92))
    save(fig, "fig08_fir.svg")


def fig09():
    fs = 500
    t = np.arange(2 * fs) / fs
    x = np.exp(-((t - 1) / .02) ** 2)
    sos = signal.butter(4, 12, fs=fs, output="sos")
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.plot(t, x, color=GRAY, ls=":", lw=2, label="original")
    ax.plot(t, signal.sosfilt(sos, x), color=ORANGE, ls="--", label="IIR, forward only")
    ax.plot(t, signal.sosfiltfilt(sos, x), color=BLUE, label="IIR, both ways (filtfilt)")
    ax.axvline(1, color=GRAY, lw=.8)
    ax.set(xlim=(.8, 1.3), xlabel="Time (s)", ylabel="Value")
    ax.legend()
    save(fig, "fig09_phase.svg")


def fig10():
    fs = 8000
    x = np.random.default_rng(3).normal(0, .2, 10 * fs)
    x += 1.2 * signal.lfilter(*signal.iirpeak(2500, 8, fs=fs), x)     # a gentle resonance
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 4), sharex=True, sharey=True)
    f, P = signal.periodogram(x, fs)
    keep = np.arange(10, len(f) - 10)
    axes[0].plot(f[keep], 10 * np.log10(P[keep]), color=ORANGE, lw=.3, rasterized=True)
    axes[0].set_title("One long FFT", loc="left", fontsize=10.5)
    f, P = signal.welch(x, fs, nperseg=512)
    axes[1].plot(f[2:-2], 10 * np.log10(P[2:-2]), color=BLUE)
    axes[1].set_title("Welch, 512-sample blocks", loc="left", fontsize=10.5)
    axes[1].annotate("a resonance", (2500, -43), (2900, -28), arrowprops=dict(arrowstyle="->", color=INK))
    for ax in axes:
        ax.set(ylabel="dB per Hz", ylim=(-80, -20), xlim=(0, 4000))
    axes[1].set_xlabel("Frequency (Hz)")
    save(fig, "fig10_welch.svg")


def fig11():
    d = make()
    x = d["recording"]
    y, _ = clean(x)
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 5), sharex=True, sharey=True)
    for ax, z, name in ((axes[0], x, "Before"), (axes[1], y, "After")):
        spec(ax, z, FS, 512, 128, 50, None if z is y else 42)
        ax.grid(False)
        ax.set_title(name, loc="left", fontsize=10.5)
        ax.set_ylabel("Frequency (kHz)")
    axes[1].set_xlabel("Time (s)")
    save(fig, "fig11_before_after.svg")


def fig12():
    d = make()
    r = decode(clean(d["recording"])[0], len(d["digits"]))
    P = 10 * np.log10(r["powers"] / r["powers"].max()).T
    fig, ax = plt.subplots(figsize=(6.5, 2.7))
    im = ax.imshow(P, origin="lower", aspect="auto", cmap="cividis", vmin=-30, vmax=0)
    ax.plot(np.arange(len(d["digits"])), d["digits"], "o", ms=4.2, mfc="none", mec=INK, mew=1)
    ax.grid(False)
    ax.set(yticks=range(8), yticklabels=[f"{f} ({i})" for i, f in enumerate(TONES)],
           xlabel="Tone slot", ylabel="Tone, Hz (digit)")
    fig.colorbar(im, label="dB below strongest", pad=.02)
    save(fig, "fig12_tones.svg")


def fig13():
    rng = np.random.default_rng(2)
    bits = rng.integers(0, 2, (500, 2))
    s = ((1 - 2 * bits[:, 0]) + 1j * (1 - 2 * bits[:, 1])) / np.sqrt(2)
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.4), sharey=True)
    for ax, snr in zip(axes, (12, 4)):
        n0 = 10 ** (-snr / 10)
        r = s + np.sqrt(n0 / 2) * (rng.normal(size=500) + 1j * rng.normal(size=500))
        ok = (np.sign(r.real) == np.sign(s.real)) & (np.sign(r.imag) == np.sign(s.imag))
        ax.plot(r[ok].real, r[ok].imag, ".", color=BLUE, ms=4)
        ax.plot(r[~ok].real, r[~ok].imag, "x", color=ORANGE, ms=6, mew=1.6)
        ax.axhline(0, color=GRAY, lw=1)
        ax.axvline(0, color=GRAY, lw=1)
        ax.set(aspect="equal", xlim=(-2.2, 2.2), ylim=(-2.2, 2.2), xlabel="I")
        ax.set_title(f"{snr} dB per symbol: {np.sum(~ok)} of 500 wrong", loc="left", fontsize=10.5)
    axes[0].set_ylabel("Q")
    save(fig, "fig13_qpsk.svg")


def fig14():
    Q = np.array([[16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55],
                  [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
                  [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
                  [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]])
    y, x = np.mgrid[0:96, 0:96]
    img = 70 + 1.1 * x + .5 * y
    img[(x - 34) ** 2 + (y - 36) ** 2 < 22 ** 2] = 235
    img = np.where((y > 64) & (x > 40), 128 + 90 * np.sign(np.sin((x + .6 * y) * .55)), img)
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.6))
    for ax, k in zip(axes, (0, 1, 8)):
        out, count = img, 0
        if k:
            out = np.zeros_like(img)
            for r in range(0, 96, 8):
                for c in range(0, 96, 8):
                    q = np.round(dctn(img[r:r + 8, c:c + 8] - 128, norm="ortho") / (Q * k))
                    count += np.count_nonzero(q)
                    out[r:r + 8, c:c + 8] = idctn(q * Q * k, norm="ortho") + 128
        ax.imshow(out, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.axis("off")
        ax.set_title("original" if not k else f"table × {k}: keeps {count / 96**2:.0%}", fontsize=10)
    save(fig, "fig14_jpeg.png")


if __name__ == "__main__":
    for name, f in sorted(globals().copy().items()):
        if name.startswith("fig") and name[3:].isdigit():
            f()
            print(name)
