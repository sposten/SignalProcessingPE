"""The scenario, end to end, against known truth."""
import numpy as np
import pytest

import sp
from message_clean import clean, decode
from message_make import CHARS, MESSAGE, decode_digits, encode, make
from message_sweep import simulate, theory


def test_code_round_trip():
    assert decode_digits(encode(CHARS)) == (CHARS, True)


def test_checksum_catches_every_single_bad_tone():
    good = encode(MESSAGE)
    for i in range(len(good)):
        for delta in range(1, 8):
            bad = good.copy()
            bad[i] = (bad[i] + delta) % 8
            assert not decode_digits(bad)[1]


def test_chain_recovers_the_message():
    d = make()
    y, info = clean(d["recording"])
    r = decode(y, len(d["digits"]))
    assert r["text"] == MESSAGE and r["ok"] and r["start"] == d["start"]
    assert info["f0"] == pytest.approx(60.027, abs=0.001)
    b = d["body"]
    gain = sp.snr_db(d["clean"][b], y[b]) - sp.snr_db(d["clean"][b], d["recording"][b])
    assert gain > 20


def test_raw_recording_does_not_decode():
    d = make()
    assert not decode(d["recording"], len(d["digits"]))["ok"]


def test_drifting_hum_needs_the_block_fit():
    d = make(drift=0.1)
    n = len(d["digits"])
    assert not decode(clean(d["recording"])[0], n)["ok"]
    assert decode(clean(d["recording"], drifting=True)[0], n)["text"] == MESSAGE


def test_simulation_matches_theory():
    e = 10 ** 0.6
    assert simulate(e, 20000, np.random.default_rng(0)) == pytest.approx(theory(e), rel=0.1)
