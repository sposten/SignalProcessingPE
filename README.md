# SignalProcessingPE — The "Pro Enough" Guide to Signal Processing

A friendly, hands-on guide to signals, spectra and filters for students, engineers and curious programmers: sampling, Fourier, an FFT from scratch, filter design, noise, and a running project that digs a coded message out of a ruined recording.

## Files in This Repository

- **[`pro-enough-signal-processing-guide.md`](pro-enough-signal-processing-guide.md)** — Full Markdown source (with Mermaid diagrams, math, tables, and exercises).
- **[`pro-enough-signal-processing-guide.html`](pro-enough-signal-processing-guide.html)** — Standalone, offline, print-ready HTML handout.
- **[`pro-enough-signal-processing-guide.pdf`](pro-enough-signal-processing-guide.pdf)** — Ready-to-share PDF version.
- **[`code/`](code/)** — From-scratch signal processing in NumPy (`sp.py`), the running project (`message_*.py`), tests against SciPy, and `run_guide.py`, which runs every Python block in the guide and compares its output.
- **[`figures/`](figures/)** — The figures and `make_figures.py`, the script that regenerates them.

## What's Inside

1. **Part 1: Signals, Systems and Samples** — What signal processing is (and a 90-second history), a free Python lab, decibels, linear time-invariant systems, sampling and aliasing, quantization and dither, complex numbers and phasors.
2. **Part 2: Convolution and the Frequency View** — Convolution by hand, Fourier series, the four Fourier transforms untangled, the DFT by hand, an FFT from scratch, leakage and windows, spectrograms, correlation.
3. **Part 3: Designing Filters** — The z-transform, FIR and IIR design, biquads and fixed point, phase and zero-phase filtering, changing the sample rate.
4. **Part 4: Noise and Hidden Signals** — SNR and averaging, Welch's method, matched filters, adaptive filters, the analytic signal.
5. **Part 5: The Message in the Hum** — A running project: a synthetic recording full of hum, hiss and clicks is inspected, cleaned, decoded, checked against known truth, and then broken on purpose.
6. **Part 6: Out in the World** — AM, FM, QPSK and software radio, images, how JPEG works, wavelets and compression, real-time audio, and "My spectrum looks wrong, now what?"
7. **Appendix A:** Cheat Sheet.
8. **Appendix B:** A–Z Glossary.
9. **Appendix C:** Where to Learn More.
10. **Appendix D:** Answers to the Try It Yourself problems.

## Try the Code

With [uv](https://docs.astral.sh/uv/) installed:

```bash
cd code
uv run --no-project --with numpy --with scipy python message_make.py
uv run --no-project --with numpy --with scipy python message_clean.py
uv run --no-project --with numpy --with scipy --with pytest python -m pytest -q
uv run --no-project --with numpy --with scipy --with pywavelets python run_guide.py
```

`message_make.py` writes `code/out/recording.wav`. All signals are synthetic.

## Build

```bash
~/Claude/pe-guides-kit/.venv/bin/python ~/Claude/pe-guides-kit/build_guide.py pro-enough-signal-processing-guide.md
```

Regenerate the figures with `uv run --no-project --with numpy --with scipy --with matplotlib python figures/make_figures.py`.

## Read It Online

The latest edition of every guide in the series is at **[proenough.com/guides](https://proenough.com/guides/)**.

## Suggest a Change

Corrections and improvements are welcome. [Open an issue](../../issues/new/choose) to flag a mistake, or send a pull request that edits `pro-enough-signal-processing-guide.md` (the HTML and PDF are rebuilt after merging). See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the details.

## License

© 2026 Sam Posten, ProEnough LLC. Licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) (see [`LICENSE`](LICENSE)). You're free to read, print, share, and adapt it, including for classes and workshops, as long as you credit "Sam Posten, ProEnough LLC (proenough.com)" and share adapted versions under the same license.
