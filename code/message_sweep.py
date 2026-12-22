"""How much noise can the decoder take? Simulation against textbook theory, then the
whole cleaning chain on many different recordings. Takes about a minute."""
from math import comb

import numpy as np

import sp
from message_clean import clean, decode
from message_make import FS, SYMBOL, TONES, make


def theory(es_n0):
    """Symbol error rate for noncoherent detection of 8 orthogonal tones."""
    return sum((-1) ** (k + 1) * comb(7, k) / (k + 1) * np.exp(-k / (k + 1) * es_n0)
               for k in range(1, 8))


def simulate(es_n0, trials, rng):
    """Tones plus white noise only, perfect timing, no fades: the ideal case."""
    t = np.arange(SYMBOL) / FS
    basis = np.exp(-2j * np.pi * np.outer(TONES, t))
    sent = rng.integers(0, 8, trials)
    sigma = np.sqrt(SYMBOL / (4 * es_n0))            # unit-amplitude tones
    phase = rng.uniform(0, 2 * np.pi, trials)
    x = np.sin(2 * np.pi * TONES[sent][:, None] * t + phase[:, None])
    x += rng.normal(0, sigma, x.shape)
    got = np.abs(x @ basis.T).argmax(axis=1)
    return np.mean(got != sent)


def chain(noise, runs, **kw):
    """Tone errors over many full recordings, plus how many decoded with a good checksum."""
    errors = good = total = 0
    drifting = kw.pop("drifting", False)
    for seed in range(100, 100 + runs):
        d = make(seed=seed, noise=noise, **kw)
        r = decode(clean(d["recording"], drifting)[0], len(d["digits"]))
        errors += int(np.sum(r["digits"] != d["digits"]))
        good += r["ok"]
        total += len(d["digits"])
    return errors / total, good


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    print("Es/N0   theory  simulated")
    for db in (4, 6, 8, 10):
        e = 10 ** (db / 10)
        print(f"{db:3d} dB  {theory(e):.4f}  {simulate(e, 20000, rng):.4f}")
    print("\nfull chain, 20 recordings each\n hiss  Es/N0   tone errors  ideal    checksum OK")
    for noise in (0.15, 0.3, 0.4, 0.5, 0.6):
        e = 0.12 ** 2 * SYMBOL / (4 * noise ** 2)
        err, good = chain(noise, 20)
        print(f"{noise:5.2f} {sp.db_power(e):5.1f} dB  {err:8.4f}    {theory(e):.4f}   {good}/20")
