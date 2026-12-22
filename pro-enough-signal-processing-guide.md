# The "Pro Enough" Guide to Signal Processing

**By Sam Posten, ProEnough LLC** · [proenough.com](https://proenough.com) · Edition 1.0 (December 2026) · Free under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

Welcome! Your phone hears your voice across a noisy street. A \$40 radio dongle picks a weather broadcast out of thin air. A photo that should be 36 megabytes arrives as three. None of that is magic, and all of it is the same handful of ideas: measure something regularly, treat the measurements as a list of numbers, and do surprisingly simple arithmetic on the list.

That's signal processing. It has a scary reputation, mostly because it's usually taught as two semesters of integrals before anyone filters anything. The working core is smaller than that. Most of it is *multiply, add, repeat*, plus one brilliant change of viewpoint that a French mathematician proposed while thinking about heat.

**Pro enough** here means this. You can look at a recording's spectrum and say what's in it. You can pick a sample rate without inviting ghosts. You can design a filter for a reason, not by turning knobs until it sounds okay. You can find a signal that's buried in noise. And when a plot looks wrong, you know the usual suspects.

Here's the route. **Part 1** covers signals, systems, sampling and the complex numbers that make everything easier. **Part 2** is convolution and Fourier, ending with an FFT you write yourself. **Part 3** designs filters. **Part 4** deals with noise and hidden signals. **Part 5** is one running project, *The Message in the Hum*: Priya gets a recording ruined by mains hum, hiss and clicks, and digs a coded message out of it. **Part 6** visits radio, images, compression and real-time code, and finishes with a playbook for spectra that look wrong.

You'll want algebra, sines and cosines, and a little Python. Calculus helps in a few spots, but we'll say what each integral means in words. *The "Pro Enough" Guide to Trigonometry* covers Euler's formula and phasors gently if you're rusty.

**What was and wasn't tested:** every Python block here was run, the output shown is real, and the from-scratch functions are checked against NumPy and SciPy by the tests in `code/`. All signals are synthetic. Nobody recorded or listened to anything, and no radio hardware was used, so claims about results are measurements, not opinions about sound.

*Last updated: December 2026. The math is stable. Library versions, radio hardware prices and radio law move, so double-check those.*

---

## Part 1: Signals, Systems and Samples

<style>p:has(> img:only-child) { break-after: avoid; } .mermaid-figure:has(+ p > em:first-child) { break-after: avoid; }</style>

### 1. What Signal Processing Is (And the 90-Second History Lesson)

#### One Idea, Many Costumes
A **signal** is any quantity that varies with something else, usually time. Air pressure at a microphone. Voltage on a heart monitor. Brightness along a row of pixels, where the "something else" is position. **Signal processing** is everything we do to signals to pull out what matters and drop what doesn't.

Look at how many jobs turn out to be the same job:

| You want to... | Signal processing calls it | Section |
| :--- | :--- | :--- |
| Remove the hum from a recording | Filtering | 17–19, 30 |
| Find which note is playing | Spectral analysis | 11–14 |
| Find an echo buried in noise | Matched filtering | 24 |
| Cancel a noise you can also measure separately | Adaptive filtering | 25 |
| Fit more channels into the same air | Modulation | 34–35 |
| Shrink a photo | Transform coding | 37 |

Almost every modern system that does these has the same shape:

```mermaid
flowchart LR
  W["World"] --> S["Sensor"]
  S --> AA["Anti-alias filter"]
  AA --> ADC["ADC"]
  ADC --> DSP["Your code"]
  DSP --> DAC["DAC"]
  DAC --> R["Smoothing filter"]
  R --> O["Speaker, screen, antenna"]
```

*Figure 1. The classic digital signal chain. Many systems stop after "Your code," because the answer is a number, not a sound.*

The two converters are the borders. On the left side of the **ADC** (analog-to-digital converter) life is continuous. On the right it's a list of numbers. The **DAC** (digital-to-analog converter) goes back.

#### The 90-Second Origin Story
1. **1805, too early.** Carl Friedrich Gauss works out a fast way to compute what we'd now call a discrete Fourier transform, while interpolating asteroid orbits. He doesn't publish it. It surfaces after his death, in Latin, and nobody notices what it is for a very long time.
2. **1807–1822, heat.** Joseph Fourier claims that a function can be built from sines and cosines, and uses it to solve heat flow. His reviewers doubt it. His book of 1822 wins the argument in practice, and mathematicians spend the rest of the century working out exactly when he was right.
3. **1915–1949, sampling.** Edmund Whittaker, Harry Nyquist, Vladimir Kotelnikov and Claude Shannon each contribute a piece of the answer to "how many samples are enough?" Shannon's 1949 paper is the one engineers remember, though he called the idea common knowledge in his field.
4. **1965, the fast Fourier transform.** James Cooley and John Tukey publish an algorithm that makes spectra cheap. Problems that were unthinkable become routine. Only later do historians spot that Gauss had been there 160 years before.
5. **1978–1983, chips.** Texas Instruments ships the Speak & Spell, a toy that talks using a dedicated speech-synthesis chip. General-purpose digital signal processors follow in the early 1980s, and modems, CD players and phones follow those.
6. **Today.** The arithmetic runs on everything from a coin-cell sensor to a graphics card. Neural networks now do some jobs that hand-designed filters used to do, usually after a spectrogram (Section 14) has prepared the input.

> [!NOTE]
> **Is this obsolete now that we have machine learning?** No. Learned models are fed by sampling, windowing, filtering and spectra, and they inherit every mistake made there. A model trained on aliased data learns aliases.

> **Try It Yourself (3 mins):** Name three signals within arm's reach that aren't sound. For each, say what it varies with (time, position, something else), and guess how fast it changes: seconds, milliseconds or microseconds?

### 2. Setting Up Your Signal Lab

You need Python, two libraries and somewhere to plot. That's the whole lab, and it's free.

| Tool | What it's for here |
| :--- | :--- |
| **NumPy** | Arrays, random noise, `np.fft` |
| **SciPy** | `scipy.signal`, our professional second opinion |
| **matplotlib** | Plots, because you should *look* at signals |
| **PyWavelets** | Only for Section 38 |

The quickest setup is **uv**, which fetches the libraries into a throwaway environment and leaves your system alone:

```bash
# One-off script:
uv run --no-project --with numpy --with scipy --with matplotlib python my_script.py

# Or a notebook, which is lovely for this subject:
uv run --no-project --with jupyterlab --with numpy --with scipy --with matplotlib jupyter lab
```

The examples were run with Python 3.15, NumPy 2.5 and SciPy 1.18. Nothing here is exotic, so nearby versions should behave.

This repo also has a `code/` folder. `sp.py` holds from-scratch versions of the tools you'll meet: an FFT, a biquad filter, a spectrum estimator and so on. `test_sp.py` checks each one against SciPy. The house rule of this guide is **write it once to understand it, then use the library version forever.**

Here's a first signal: one second of a 440 Hz tone, sampled 8,000 times a second.

```python
import numpy as np

fs = 8000                                  # samples per second
t = np.arange(fs) / fs                     # one second of sample times
x = 0.5 * np.sin(2 * np.pi * 440 * t)

print("first samples:", np.round(x[:5], 3))
print("samples per cycle:", round(fs / 440, 2))
print("RMS level:", round(np.sqrt(np.mean(x**2)), 4))
```
```text
first samples: [0.    0.169 0.319 0.43  0.491]
samples per cycle: 18.18
RMS level: 0.3536
```

Two habits to copy from this snippet. Build time as `np.arange(n) / fs`, not with `linspace`, which likes to include the endpoint and quietly shifts your sample rate. And keep `fs` in a variable forever. A list of numbers without its sample rate is like a map without a scale.

> [!TIP]
> **To save a signal you can play,** use `scipy.io.wavfile.write("tone.wav", fs, (x * 32767).astype(np.int16))`. Start with your volume low. Digital mistakes can be very loud.

> **Try It Yourself (5 mins):** Run the snippet, then plot the first 100 samples with dots (`plt.plot(t[:100], x[:100], "o-")`). How many cycles do you see, and what should the number be?

### 3. Signals: Size, Shape and Decibels

Before processing a signal, you should be able to describe it. Three questions cover most of it: is it continuous or discrete, how big is it, and does it repeat?

#### Continuous and Discrete
We write $x(t)$ with round brackets for a continuous signal and $x[n]$ with square brackets for a list of samples, where $n$ is just an index. They're linked by the sample rate $f_s$:

$$
x[n] = x(n/f_s)
$$

A time of 0.25 s at 8,000 samples per second is index 2,000. Convert between the two in your head until it's boring.

#### How Big Is It?
The **peak** is the largest absolute value. The **RMS** (root mean square) is the level that matters for power:

$$
x_{\text{rms}} = \sqrt{\frac{1}{N}\sum_{n=0}^{N-1} x[n]^2}
$$

For a sine of amplitude $A$, the RMS is $A/\sqrt{2}$, about 0.707 of the peak. The square of the RMS is the **average power**. We say "power" even when no watts are involved, because for a voltage across a resistor it really is proportional to power.

Signals that go on forever (a hum) have finite power. Signals that come and go (a click) have finite total **energy**, the sum of squares. This distinction feels fussy until Section 23, where it decides which units your spectrum has.

#### Decibels Without Tears
Signal levels span absurd ranges, so we use a logarithmic ratio, the **decibel (dB)**:

$$
\text{dB} = 10\log_{10}\frac{P_1}{P_2} = 20\log_{10}\frac{A_1}{A_2}
$$

It's 10 for powers and 20 for amplitudes. They're the same decibel: power goes as amplitude squared, and the log turns the square into a factor of two.

| Change | Amplitude ratio | Power ratio |
| :--- | :--- | :--- |
| +20 dB | 10 | 100 |
| +6 dB | about 2 | about 4 |
| +3 dB | about 1.41 | about 2 |
| 0 dB | 1 | 1 |
| −20 dB | 0.1 | 0.01 |
| −60 dB | 0.001 | 0.000001 |

Decibels turn multiplication into addition. A filter that removes 40 dB followed by an amplifier that adds 26 dB is −14 dB, with no calculator needed.

**Worked example.** A tone with amplitude 0.2 sits in noise with RMS 0.05. The tone's RMS is $0.2/\sqrt2 = 0.141$, so the **signal-to-noise ratio (SNR)** is $20\log_{10}(0.141/0.05) = 9.0$ dB. The classic mistake is to compare the tone's *peak* with the noise's *RMS*, which flatters you by 3 dB.

> [!IMPORTANT]
> **A decibel is a ratio, so it needs a reference.** "The signal is −20 dB" means nothing until you say relative to what. Full scale? Dry air at the threshold of hearing? The other signal? Letters after dB (dBFS, dBm, dB SPL) name the reference.

> **Try It Yourself (5 mins):** (a) An amplifier has a gain of 34 dB. What's the amplitude ratio? (Use 40 − 6.) (b) Two unrelated noises, each with RMS 0.1, are added. What's the RMS of the sum? (c) Check (b) with `np.random.default_rng(0).normal(0, 0.1, 100_000)` twice.

### 4. Systems: Linear, Time-Invariant and Wonderful

A **system** is anything that takes a signal in and gives a signal out: a filter, an amplifier, a room, a guitar pedal. Most of this guide is about one especially cooperative kind, and it's worth knowing exactly what earns it the title.

#### Two Promises
A system is **linear** if it treats sums and scalings honestly. Feed it $a\,x_1 + b\,x_2$ and out comes $a\,y_1 + b\,y_2$. Two sounds going through together come out exactly as if each had gone alone.

It's **time-invariant** if it doesn't care what time it is. Delay the input by 10 samples and you get the same output, 10 samples later.

A system that keeps both promises is **LTI**, and LTI systems have two superpowers:

1. **One test tells you everything.** Poke the system with a single spike, record what comes out, and you can predict its response to *any* input. That's Section 8.
2. **Sines go in, sines come out.** The same frequency, perhaps louder or quieter and shifted in time, but never a new frequency. That's why describing signals as sums of sines is so useful: an LTI system handles each one separately.

#### Sorting the Zoo

| System | Linear? | Time-invariant? |
| :--- | :--- | :--- |
| $y[n] = 3x[n]$ | Yes | Yes |
| $y[n] = \tfrac12(x[n] + x[n-1])$ | Yes | Yes |
| $y[n] = x[n]^2$ | No | Yes |
| $y[n] = x[n] + 1$ | **No** (surprise!) | Yes |
| $y[n] = n\,x[n]$ | Yes | No |
| Median of the last 5 samples | No | Yes |
| Clipping at ±1 | No | Yes |

The "+1" row fools everyone. Double the input and the output doesn't double, because the 1 stays put. It's a straight line on a graph but not a linear system.

You can test the promises numerically. This doesn't *prove* a system is LTI, but it catches frauds fast:

```python
import numpy as np

rng = np.random.default_rng(0)
x1, x2 = rng.normal(size=(2, 200))

def check(name, system):
    lin = np.allclose(system(2*x1 - 3*x2), 2*system(x1) - 3*system(x2))
    late = np.concatenate([np.zeros(7), x1])          # x1, seven samples later
    ti = np.allclose(system(late)[7:], system(x1))
    print(f"{name:15s} linear: {str(lin):6s} time-invariant: {ti}")

check("average of 2", lambda x: 0.5 * (x + np.concatenate([[0], x[:-1]])))
check("add one", lambda x: x + 1)
check("times n", lambda x: x * np.arange(len(x)))
check("clip", lambda x: np.clip(x, -1, 1))
```
```text
average of 2    linear: True   time-invariant: True
add one         linear: False  time-invariant: True
times n         linear: True   time-invariant: False
clip            linear: False  time-invariant: True
```

Real things are only approximately LTI. A loudspeaker is close to linear at low volume and hopeless at high volume. A room is time-invariant until someone opens the door. We pretend anyway, because the pretending works, and we stay alert for when it stops. The telltale of nonlinearity is **new frequencies**: put in a pure 1,000 Hz tone, and if 3,000 Hz comes out, something is clipping or bending.

> **Try It Yourself (5 mins):** Classify these: (a) $y[n] = x[n] - x[n-1]$, (b) $y[n] = |x[n]|$, (c) $y[n] = x[2n]$ (keep every other sample), (d) an echo, $y[n] = x[n] + 0.5\,x[n-400]$. Then check two of them with the code.

### 5. Sampling, Aliasing and Getting the Curve Back

Sampling throws away everything between the dots. The astonishing claim of the **sampling theorem** is that, under one condition, nothing was lost.

#### The Rule
If a signal contains no frequencies at or above $f_s/2$, its samples determine it *completely*. That limit, half the sample rate, is the **Nyquist frequency**. CDs sample at 44,100 Hz because human hearing gives out around 20,000 Hz, which leaves a little room.

Break the rule and frequencies **alias**: they put on a disguise and appear somewhere they aren't. *The "Pro Enough" Guide to Building Lasers, Sonar & Sensing Devices* (§14) shows this for sensors. Here's the complete picture of where each frequency lands.

![A zigzag line showing apparent frequency against true frequency at a sample rate of 8 kHz. It rises to 4 kHz, folds back down to 0 at 8 kHz, and rises again. A 5 kHz and a 7 kHz tone are marked landing at 3 kHz and 1 kHz.](figures/fig01_folding.svg)

*Figure 2. The folding diagram for $f_s = 8$ kHz. Up to 4 kHz, what you see is what's there. Beyond that, the frequency axis folds back like a fan.*

As a formula, a tone at $f$ appears at the distance to the nearest multiple of $f_s$:

$$
f_{\text{alias}} = \left| f - f_s\,\text{round}(f/f_s) \right|
$$

**Worked example.** At 8 kHz, a 7 kHz tone is 1 kHz away from 8 kHz, so it shows up at 1 kHz. A 9 kHz tone lands there too. So does 1 kHz, honestly. Three different tones, one identical list of numbers. **No software can tell them apart afterwards**, which is why the anti-alias filter in Figure 1 comes *before* the ADC, in the analog world.

How much faster than twice should you sample? Real filters need room to slope down from "pass" to "stop," so leave a gap. Sampling at 2.5 times the highest frequency you care about is a common rule of thumb for good filters, and much more if your anti-alias filter is just a resistor and a capacitor.

#### Getting the Curve Back
Reconstruction works by replacing each sample with a smooth pulse called a **sinc**, scaled by the sample's value, and adding them up:

$$
x(t) = \sum_n x[n]\,\text{sinc}(f_s t - n), \qquad \text{sinc}(u) = \frac{\sin \pi u}{\pi u}
$$

Each sinc is 1 at its own sample and exactly 0 at every other one, so the curve passes through all the dots. Between them, the overlapping ripples conspire to draw the one and only band-limited curve that fits. Let's try it with a tone that's sampled barely more than twice per cycle, where the dots look like nonsense:

```python
import numpy as np

fs, f = 8000, 3700                               # 2.16 samples per cycle
n = np.arange(-2000, 2001)
samples = np.sin(2 * np.pi * f * n / fs)

for t in (0.00001, 0.00003, 0.00011):            # times that fall between samples
    rebuilt = np.sum(samples * np.sinc(fs * t - n))
    print(f"true {np.sin(2*np.pi*f*t):+.4f}   rebuilt {rebuilt:+.4f}")
```
```text
true +0.2304   rebuilt +0.2301
true +0.6423   rebuilt +0.6413
true +0.5516   rebuilt +0.5512
```

The tiny leftover error comes from stopping at 4,001 samples, because a true sinc goes on forever. Real DACs use a hold-and-smooth scheme that does the same job closely enough.

> [!CAUTION]
> **"Digital audio is stair-steps" is a myth.** The steps you see in an editor are a drawing choice. The signal that leaves a properly built DAC is a smooth curve, and it's the original one, minus whatever was above Nyquist.

> **Try It Yourself (5 mins):** You sample at 48 kHz. Where do 25 kHz, 47 kHz and 100 kHz tones appear? Then a harder one: a wheel with one white spot turns 23 times a second and is filmed at 24 frames per second. What do you see, and in which direction?

### 6. Quantization and Dither

Sampling chops time. **Quantization** chops amplitude, because each sample must fit in a fixed number of bits. Unlike sampling, this one always loses something. The question is how much, and whether the loss behaves itself.

#### The 6 dB per Bit Rule
With $B$ bits spread over a range from −1 to +1, the step size is $\Delta = 2/2^B$. Rounding to the nearest step makes an error somewhere between $-\Delta/2$ and $+\Delta/2$. If the error is spread evenly over that range, its power is $\Delta^2/12$. Comparing with a full-scale sine (power 1/2) gives a famous result:

$$
\text{SNR} \approx 6.02B + 1.76\ \text{dB}
$$

Every extra bit buys 6 dB, which makes sense: one more bit halves the step.

| Bits | Best-case SNR | Where you meet it |
| :--- | :--- | :--- |
| 8 | 50 dB | Cheap radio dongles, simple sensors |
| 12 | 74 dB | Microcontroller ADCs (on paper) |
| 16 | 98 dB | CDs, WAV files |
| 24 | 146 dB | Audio interfaces (on paper; no real converter's analog side is that quiet) |

#### When Rounding Misbehaves
The formula assumed the error looks random. For a loud, complicated signal it does. For a quiet, simple one it doesn't: the rounding error repeats in lockstep with the signal, and repetition means **harmonics**, new tones that were never there.

The cure sounds like a joke. Add noise. A tiny random value, added *before* rounding, breaks the lockstep. It's called **dither**, and the usual recipe is the sum of two uniform random numbers, each one step wide (triangular, or TPDF, dither).

```python
import numpy as np

fs = 8000
t = np.arange(fs) / fs
step = 2 / 2**8                                  # 8-bit steps
x = 0.7 * step * np.sin(2 * np.pi * 200 * t)     # a tone smaller than one step
rng = np.random.default_rng(1)
dither = (rng.uniform(-.5, .5, fs) + rng.uniform(-.5, .5, fs)) * step

def level(y, f):
    """Amplitude at frequency f, in steps."""
    return 2 * abs(np.mean(y * np.exp(-2j * np.pi * f * t))) / step

for name, y in [("plain", np.round(x / step) * step),
                ("dithered", np.round((x + dither) / step) * step)]:
    print(f"{name:9s} 200 Hz: {level(y, 200):.3f}   "
          f"600 Hz: {level(y, 600):.3f}   1000 Hz: {level(y, 1000):.3f}")
```
```text
plain     200 Hz: 0.828   600 Hz: 0.365   1000 Hz: 0.100
dithered  200 Hz: 0.699   600 Hz: 0.019   1000 Hz: 0.005
```

The true amplitude is 0.700 steps. Plain rounding gets the level wrong and invents tones at 600 and 1,000 Hz. With dither, the level is right and the fake tones sink to the noise floor.

![Two spectra of a quiet 200 Hz tone rounded to 8 bits. Top, without dither: a comb of strong false harmonics. Bottom, with dither: one tone above a flat noise floor.](figures/fig02_dither.svg)

*Figure 3. Dither trades ugly distortion for a little plain hiss.*

It's one of the best bargains in the field: a signal *smaller than one step* survives, because the noise makes the rounding go up slightly more often when the signal is slightly higher. The information hides in the averages.

> **Try It Yourself (5 mins):** (a) A 10-bit ADC spans 0 to 3.3 V. How big is one step, and what's the best SNR? (b) In the code, change 0.7 to 0.4. What does plain rounding do to the tone now, and what does the dithered version report?

### 7. Complex Numbers and Phasors: Sines Made Easy

Signal processing uses complex numbers constantly, and not to be difficult. They turn the worst part of trigonometry into multiplication.

#### The Spinning Arrow
Picture an arrow of length $A$ spinning around the origin $f$ times per second. Its shadow on the horizontal axis is a cosine and its shadow on the vertical axis is a sine. Euler's formula says the arrow's tip is:

$$
A\,e^{j(2\pi f t + \phi)} = A\cos(2\pi f t + \phi) + jA\sin(2\pi f t + \phi)
$$

We write $j$ for $\sqrt{-1}$, as engineers do, because $i$ was taken by electric current. The angle $\phi$ is the **phase**: where the arrow starts. Freeze the spinning and keep just $A e^{j\phi}$, and you have a **phasor**, one complex number that stores a sinusoid's size *and* timing.

*The "Pro Enough" Guide to Trigonometry* (§22–24) builds this up slowly. Here's why we care:

- **Delay is multiplication.** Shifting a tone by $k$ samples multiplies its phasor by $e^{-j2\pi f k/f_s}$. No sum-of-angles identities.
- **Adding tones of the same frequency is adding arrows.** Two equal tones half a cycle apart point in opposite directions and cancel.
- **Filtering is multiplication.** An LTI system multiplies each phasor by one complex number: its size is the gain, its angle is the phase shift.

#### Discrete Frequency
For samples, it's handy to measure frequency in **radians per sample**, $\omega = 2\pi f/f_s$. It runs from 0 (constant) to $\pi$ (the Nyquist frequency, alternating +1, −1). Library functions love this unit. When a cutoff mysteriously comes out wrong by a factor of 3 or 6, someone mixed up hertz, radians per sample, and "fraction of Nyquist."

**Worked example.** What does the two-point average $y[n] = \frac12(x[n] + x[n-1])$ do to a tone? The delayed copy is the original times $e^{-j\omega}$, so the average multiplies the tone by:

$$
H(\omega) = \tfrac12\left(1 + e^{-j\omega}\right) = e^{-j\omega/2}\cos(\omega/2)
$$

The gain is $\cos(\omega/2)$: 1 at zero frequency, 0.707 at half of Nyquist, 0 at Nyquist. The angle, $-\omega/2$, is a delay of half a sample. We just analyzed our first filter with one line of algebra: it's a gentle low-pass.

```python
import numpy as np

fs, f = 8000, 2000                               # half of Nyquist, so gain 0.707
n = np.arange(80)
x = np.cos(2 * np.pi * f * n / fs)
y = 0.5 * (x[1:] + x[:-1])

H = 0.5 * (1 + np.exp(-2j * np.pi * f / fs))
print(f"predicted gain {abs(H):.4f}, phase {np.degrees(np.angle(H)):.1f} deg")
print(f"measured  gain {np.sqrt(2 * np.mean(y[:76]**2)):.4f}")
```
```text
predicted gain 0.7071, phase -45.0 deg
measured  gain 0.7071
```

#### Negative Frequencies Are Real (Sort Of)
A cosine is *two* arrows spinning in opposite directions, whose vertical shadows cancel:

$$
\cos(\omega n) = \tfrac12 e^{j\omega n} + \tfrac12 e^{-j\omega n}
$$

So every real signal has matching positive and negative frequencies, mirror images of each other. That's why spectrum code so often keeps half the output and doubles it. Complex signals, as used in radio (Section 35), don't have the mirror, and that turns out to be their charm.

> **Try It Yourself (8 mins):** (a) Write $3\cos(\omega n) + 4\sin(\omega n)$ as a single cosine with an amplitude and phase. Use the arrow for $\sin$, which is $-j$ if $\cos$ is 1. (b) Find $H(\omega)$ for $y[n] = x[n] - x[n-1]$. What's its gain at 0 and at Nyquist, and what would you call this filter?

## Part 2: Convolution and the Frequency View

### 8. Convolution and the Impulse Response

Clap once in a stairwell and listen. What comes back is the stairwell's **impulse response**: its complete reaction to one sharp poke. Because a stairwell is close to LTI, that one recording tells you how it will treat a whole speech. The operation that does the prediction is **convolution**.

#### The Idea: Every Sample Launches a Copy
A list of samples is a row of spikes of different heights. Spike number $k$ has height $x[k]$. Send it into the system and out comes a copy of the impulse response $h$, scaled by $x[k]$ and starting at time $k$. The system is linear, so the real output is all of those copies added up:

$$
y[n] = \sum_k x[k]\,h[n-k]
$$

We write it $y = x * h$. That's all convolution is. The strange-looking $n-k$ just says "the copy launched at time $k$ is $n-k$ samples old by now."

![Three input samples of heights 2, 1 and 3 each launch a scaled copy of a short decaying impulse response. The three copies are drawn offset, and the bottom panel shows their sum.](figures/fig03_convolution.svg)

*Figure 4. Convolution is stacking: one scaled copy of $h$ per input sample, then add down the columns.*

#### By Hand
Take $x = [2, 1, 3]$ and $h = [1, 0.5, 0.25]$. Write one row per input sample, each shifted one step right:

| $n$ | 0 | 1 | 2 | 3 | 4 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| $2 \times h$ | 2 | 1 | 0.5 | | |
| $1 \times h$ | | 1 | 0.5 | 0.25 | |
| $3 \times h$ | | | 3 | 1.5 | 0.75 |
| **Sum** | **2** | **2** | **4** | **1.75** | **0.75** |

Two checks you can always do. The output length is $3 + 3 - 1 = 5$. And the sum of the output (10.5) equals the sum of $x$ (6) times the sum of $h$ (1.75).

```python
import numpy as np

def convolve(x, h):
    y = np.zeros(len(x) + len(h) - 1)
    for n, xn in enumerate(x):
        y[n:n + len(h)] += xn * h                # launch a scaled copy at time n
    return y

x, h = np.array([2., 1., 3.]), np.array([1., .5, .25])
print(convolve(x, h), np.allclose(convolve(x, h), np.convolve(x, h)))
```
```text
[2.   2.   4.   1.75 0.75] True
```

#### Why It's the Most Useful Sum in the Subject
- **Order doesn't matter.** $x*h = h*x$, and two filters in a row equal one filter whose impulse response is $h_1 * h_2$.
- **A system with a finite impulse response is just a list of numbers.** That list *is* the filter. Designing a filter means choosing the list.
- **Causality and stability are visible.** If $h[n]$ is zero for $n<0$, the system never reacts before it's poked. If the absolute values of $h$ add up to something finite, a bounded input can't make the output blow up.

Long convolutions are slow the direct way: $N$ inputs times $M$ taps. In a few sections you'll see a shortcut through the frequency domain, and `scipy.signal.fftconvolve` and `oaconvolve` take it for you.

> **Try It Yourself (8 mins):** (a) Convolve $[1, 1, 1]$ with $[1, 1, 1]$ by hand. What shape do you get? (b) What does convolving with $[0, 0, 1]$ do? (c) An echo is $y[n] = x[n] + 0.5\,x[n-400]$. Write down its impulse response, and say how long the echo delay is at 8 kHz.

### 9. Fourier Series: Building Shapes from Sines

Fourier's claim was that any repeating shape is a sum of sines and cosines whose frequencies are whole-number multiples of one **fundamental**. Those multiples are **harmonics**. It sounds too good to be true for something with corners. It's true enough to run the modern world.

#### The Recipe
If $x(t)$ repeats every $T$ seconds, with $f_0 = 1/T$, then

$$
x(t) = \sum_{k=-\infty}^{\infty} c_k\,e^{j2\pi k f_0 t}, \qquad
c_k = \frac1T\int_0^T x(t)\,e^{-j2\pi k f_0 t}\,dt
$$

The second formula deserves plain words, because every Fourier transform in this guide is a version of it. *Multiply the signal by a backward-spinning arrow and take the average.* If the signal contains that frequency, the backward spin cancels the signal's own spin, the product stands still, and the average is large. If it doesn't, the product keeps going around and averages to nothing. **It's a frequency-matching test**, run once for each $k$.

#### The Square Wave
A square wave flipping between +1 and −1 gives a tidy answer: only odd harmonics, shrinking as $1/k$.

$$
x(t) = \frac4\pi\left(\sin 2\pi f_0 t + \tfrac13\sin 6\pi f_0 t + \tfrac15\sin 10\pi f_0 t + \cdots\right)
$$

![A square wave approximated by 1, 5 and 25 odd harmonics. The approximation gets squarer, but a narrow overshoot remains beside each jump.](figures/fig04_gibbs.svg)

*Figure 5. More harmonics, squarer wave. The horns next to each jump get thinner but not shorter.*

Those horns are the **Gibbs phenomenon**. Near a jump, the sum overshoots by about 9% of the jump's height no matter how many terms you add. The horns only squeeze closer to the edge. Remember them: any time you chop off high frequencies abruptly, ringing appears near sharp edges. You'll see it in filters (Section 17) and in the halos around text in a badly compressed photo (Section 37).

```python
import numpy as np

for terms in (1, 5, 25, 250):
    k = 2 * np.arange(terms) + 1                 # 1, 3, 5, ...
    t = 1 / (4 * terms)                          # where the first horn peaks (f0 = 1)
    peak = 4 / np.pi * np.sum(np.sin(2 * np.pi * k * t) / k)
    print(f"{terms:4d} terms: peak {peak:.4f}, overshoot {(peak - 1) / 2:.1%} of the jump")
```
```text
   1 terms: peak 1.2732, overshoot 13.7% of the jump
   5 terms: peak 1.1823, overshoot 9.1% of the jump
  25 terms: peak 1.1791, overshoot 9.0% of the jump
 250 terms: peak 1.1790, overshoot 8.9% of the jump
```

#### Shape Tells You the Roll-Off
How quickly harmonics fade depends on how rough the waveform is. This is a lovely thing to know when you glance at a spectrum:

| Waveform | Harmonics fall like | Why |
| :--- | :--- | :--- |
| Narrow clicks | Hardly at all | All edges |
| Square, sawtooth | $1/k$ (−6 dB per octave) | It jumps |
| Triangle | $1/k^2$ (−12 dB per octave) | No jumps, but corners |
| Pure sine | Nothing after the first | Perfectly smooth |

An **octave** is a doubling of frequency. Sharp things in time are wide in frequency, and that trade-off never goes away.

> **Try It Yourself (8 mins):** (a) A square wave has a fundamental of 250 Hz. List its first four nonzero harmonics. How far below the fundamental, in dB, is the 750 Hz one? (b) You see a buzzing mains hum with strong lines at 60, 180 and 300 Hz but weak ones at 120 and 240. What does that suggest about its shape?

### 10. Four Fourier Transforms, Untangled

Textbooks introduce four transforms with nearly identical names, and most people leave with a vague sense of dread. The difference comes from two yes-or-no questions: is the signal continuous or sampled, and does it repeat?

| | Signal doesn't repeat | Signal repeats |
| :--- | :--- | :--- |
| **Continuous time** | **Fourier transform** (continuous spectrum, all frequencies) | **Fourier series** (separate lines, all harmonics) |
| **Sampled time** | **DTFT** (continuous spectrum, itself repeating every $f_s$) | **DFT** (separate lines, itself repeating every $N$) |

There's one rule hiding in the table, and it's worth more than the names:

> **Sampling in one domain means repetition in the other.**

Repeat a signal in time and its spectrum becomes separate lines. Sample a signal in time and its spectrum repeats along the frequency axis, and those repeats overlapping is exactly what aliasing is. Do both, and both sides are finite lists. That's the **DFT**, the only one a computer can evaluate completely.

#### Who's Who
**Fourier transform.** For one-time signals in continuous time. It's what you do on paper: $X(f) = \int x(t)e^{-j2\pi ft}dt$.

**DTFT** (discrete-time Fourier transform). A list of samples, but any frequency you like: $X(\omega) = \sum_n x[n]e^{-j\omega n}$. When you ask for a filter's frequency response, you're evaluating the DTFT of its impulse response.

**DFT** (discrete Fourier transform). $N$ samples in, $N$ frequency **bins** out. It's the DTFT checked at $N$ evenly spaced frequencies.

**FFT** (fast Fourier transform). *Not a fifth transform.* It's an algorithm that computes the DFT quickly, the way long multiplication is a way to compute a product.

#### Pairs Worth Memorizing

| In time | In frequency |
| :--- | :--- |
| Spike | Flat: all frequencies equally |
| Constant | Spike at zero |
| Sine | Spike at $\pm f$ |
| Rectangle | Sinc (a main lobe and ripples) |
| Gaussian bell | Gaussian bell |
| Shift by $k$ samples | Same size, phase tilted by $-\omega k$ |
| **Convolution** | **Multiplication** |
| Multiplication | Convolution |

The two bold entries are the **convolution theorem**, the most useful fact in this guide. Filtering, a big sliding sum in time, is plain multiplication in frequency. It works backwards too: multiplying in time smears in frequency, and that's the whole story of leakage in Section 13.

```python
import numpy as np

rng = np.random.default_rng(0)
x, h = rng.normal(size=100), rng.normal(size=20)
N = len(x) + len(h) - 1                          # room for the whole answer
y = np.fft.irfft(np.fft.rfft(x, N) * np.fft.rfft(h, N), N)
print("matches direct convolution:", np.allclose(y, np.convolve(x, h)))

wrapped = np.fft.ifft(np.fft.fft(x) * np.fft.fft(h, 100)).real
print("first samples wrong without padding:", np.sum(~np.isclose(wrapped, y[:100])))
```
```text
matches direct convolution: True
first samples wrong without padding: 19
```

The second result is the classic trap. The DFT thinks everything repeats, so without zero padding the tail of the convolution wraps around and lands on the beginning. That's **circular convolution**. The damage is exactly $M-1 = 19$ samples for a 20-tap filter.

> **Try It Yourself (5 mins):** Which of the four transforms describes each? (a) `np.fft.fft` of 512 samples. (b) The spectrum of a violin holding one steady note forever, in the air. (c) `scipy.signal.freqz`, which plots a digital filter's response. (d) A single lightning-strike radio pulse, on paper.

### 11. The DFT by Hand

You'll call `np.fft` for the rest of your life. Do a tiny one by hand once, and the output will never be mysterious again.

$$
X[k] = \sum_{n=0}^{N-1} x[n]\,e^{-j2\pi kn/N}, \qquad
x[n] = \frac1N\sum_{k=0}^{N-1} X[k]\,e^{j2\pi kn/N}
$$

#### Four Samples, Worked
Let $N = 4$ and $x = [1, 2, 3, 4]$. The arrow $e^{-j2\pi/4}$ equals $-j$, so every factor is a power of $-j$: one of $1, -j, -1, j$. No calculator required.

- **Bin 0** uses all ones: $1+2+3+4 = 10$. Bin 0 is always the plain sum.
- **Bin 1** uses $1, -j, -1, j$: $1 - 2j - 3 + 4j = -2 + 2j$.
- **Bin 2** uses $1, -1, 1, -1$: $1 - 2 + 3 - 4 = -2$.
- **Bin 3** uses $1, j, -1, -j$: $1 + 2j - 3 - 4j = -2 - 2j$.

Notice that bin 3 is the mirror image (complex conjugate) of bin 1. For real signals, $X[N-k] = X[k]^*$, always. That's the negative-frequency twin from Section 7, stored at the top end of the list.

#### Reading the Output
This table saves more debugging time than any other in the guide:

| Question | Answer |
| :--- | :--- |
| What frequency is bin $k$? | $k f_s/N$ for $k \le N/2$; above that, $(k-N)f_s/N$, which is negative |
| How far apart are the bins? | $f_s/N$, which is 1 divided by the recording's length in seconds |
| Amplitude of a sine that lands on a bin? | $2\lvert X[k]\rvert/N$ |
| What's in bin 0? | $N$ times the average (the DC offset) |
| What's in bin $N/2$? | The Nyquist frequency; no factor of 2 there |
| Phase of that sine? | The angle of $X[k]$, relative to a cosine |

And one conservation law, **Parseval's theorem**: energy is the same in both domains, once you divide by $N$.

$$
\sum_n \lvert x[n]\rvert^2 = \frac1N \sum_k \lvert X[k]\rvert^2
$$

Our example: $1+4+9+16 = 30$, and $(100 + 8 + 4 + 8)/4 = 30$. When your scaling is in doubt, check Parseval.

```python
import numpy as np

fs, N = 1000, 200                                # bins are 5 Hz apart
t = np.arange(N) / fs
x = 0.25 + 3 * np.cos(2 * np.pi * 50 * t + np.radians(30))
X = np.fft.rfft(x)
f = np.fft.rfftfreq(N, 1 / fs)
k = np.argmax(np.abs(X[1:])) + 1
print(np.fft.fft([1, 2, 3, 4]))
print(f"DC {X[0].real / N:.2f}; peak in bin {k} = {f[k]:.0f} Hz, "
      f"amplitude {2 * abs(X[k]) / N:.2f}, phase {np.degrees(np.angle(X[k])):.0f} deg")
```
```text
[10.+0.j -2.+2.j -2.+0.j -2.-2.j]
DC 0.25; peak in bin 10 = 50 Hz, amplitude 3.00, phase 30 deg
```

Use `rfft` for real signals. It skips the redundant mirror half and pairs with `rfftfreq`, which gives you the right frequency axis for free.

> **Try It Yourself (10 mins):** (a) Compute the 4-point DFT of $[1, 0, -1, 0]$ by hand. What cosine is it? (b) You take 4,096 samples at 48 kHz. How far apart are the bins, and which bin is nearest to 1,000 Hz? (c) Bin 5 of an `fft` with $N=8$ and $f_s = 800$ is what frequency?

### 12. Building the FFT from Scratch

The DFT formula costs about $N^2$ multiplications: every output looks at every input. For a million samples that's a trillion. The FFT does it in roughly $N\log_2 N$, about 20 million. That's not an optimization, it's a different world.

#### The Trick: Split into Evens and Odds
Take the samples with even index and those with odd index, and do a half-size DFT on each. Call the results $E[k]$ and $O[k]$. A little rearranging of the DFT sum gives:

$$
\begin{aligned}
X[k] &= E[k] + e^{-j2\pi k/N}\,O[k] \\
X[k + N/2] &= E[k] - e^{-j2\pi k/N}\,O[k]
\end{aligned}
$$

The factor in front of $O[k]$ is called a **twiddle factor**. It makes up for the odd samples arriving one step late, and Section 7 told us that delay is multiplication by a phasor. The second line is where the savings live: the *same* two numbers, combined with a minus sign, give you another output for free.

Then do it again. Each half-size DFT splits in two, and so on until the pieces have one sample, whose DFT is itself.

```mermaid
flowchart TD
  A["8 samples: 0 1 2 3 4 5 6 7"] --> B["Evens: 0 2 4 6"]
  A --> C["Odds: 1 3 5 7"]
  B --> D["0 4"]
  B --> E["2 6"]
  C --> F["1 5"]
  C --> G["3 7"]
```

*Figure 6. Eight samples split three times, because $2^3 = 8$. The combining happens on the way back up, with 8 outputs' worth of work per level.*

There are $\log_2 N$ levels and about $N/2$ multiplications in each. The code is almost embarrassingly short:

```python
import numpy as np

mults = 0

def fft(x):
    global mults
    n = len(x)
    if n == 1:
        return x
    even, odd = fft(x[0::2]), fft(x[1::2])
    twiddled = np.exp(-2j * np.pi * np.arange(n // 2) / n) * odd
    mults += n // 2
    return np.concatenate([even + twiddled, even - twiddled])

x = np.random.default_rng(0).normal(size=1024).astype(complex)
print("matches np.fft:", np.allclose(fft(x), np.fft.fft(x)))
print(f"complex multiplications: {mults} (direct DFT: {1024**2})")
```
```text
matches np.fft: True
complex multiplications: 5120 (direct DFT: 1048576)
```

Two hundred times less work at a mere 1,024 points, and the gap widens as $N$ grows.

#### What Real Libraries Add
Ours needs a power of two. Library FFTs handle any length by splitting on 2, 3, 5 and other small factors, with special tricks for awkward primes. They also avoid copying arrays and reuse twiddle factors. So don't ship yours. Do remember two practical points:

- **Lengths with small prime factors are fastest.** `scipy.fft.next_fast_len(n)` suggests a good one.
- **Zero padding to a convenient length is fine,** as long as you understand what it does to the picture. That's next.

#### When You Only Want One Frequency
If you need just a few bins, the whole FFT is overkill. The **Goertzel algorithm** computes a single one with a tiny two-number recursion, ideal for a microcontroller listening for eight tones. It's in `code/sp.py`, and Part 5's decoder uses it.

> **Try It Yourself (8 mins):** (a) How many complex multiplications does a radix-2 FFT need for $N = 65{,}536$, and how does it compare with $N^2$? (b) Use the split by hand on $[1, 2, 3, 4]$: evens $[1, 3]$, odds $[2, 4]$. Do you get Section 11's answer?

### 13. Leakage, Windows and the Truth About Zero Padding

Here's the most common shock in the subject. You generate a perfect sine, take its FFT, and instead of one clean spike you get a mountain with long sloping sides. Nothing is broken. You've met **leakage**.

#### Why It Happens
You never analyze a sine. You analyze a *piece* of one, which is an endless sine multiplied by a rectangle. Multiplication in time is smearing in frequency, so each spectral line gets replaced by the rectangle's transform, a sinc with ripples that fade slowly.

Why don't you always see it? If the tone completes a whole number of cycles in your block, the ripples' zeros fall exactly on the other bins and you get a perfect spike. Move the tone half a bin and you see the ripples in full.

![Two spectra on a decibel scale. A tone exactly on a bin gives one spike. A tone halfway between bins gives a broad skirt that hides a weak second tone, unless a Hann window is used, which reveals it.](figures/fig05_leakage.svg)

*Figure 7. Same length, same sampling. With no window (top), the strong tone's skirt buries a weak one 60 dB down. A Hann window (bottom) uncovers it.*

#### Windows: Fade In, Fade Out
The rectangle's sin is its sharp edges. A **window** tapers the block to zero at both ends. The ripples (**side lobes**) drop dramatically, and the price is a wider **main lobe**, meaning blurrier peaks.

| Window | Main lobe (bins) | Highest side lobe | Use it for |
| :--- | :--- | :--- | :--- |
| Rectangular (none) | 2 | −13 dB | Signals that fit exactly, or clicks shorter than the block |
| **Hann** | 4 | −31 dB | **The default. Start here.** |
| Hamming | 4 | −43 dB | Filter design; one nearby interferer |
| Blackman | 6 | −58 dB | A weak tone near a strong one |
| Flat top | 10 | about −88 dB | Measuring amplitude accurately |

A window also makes everything smaller, because it fades most of the block. Divide amplitudes by the window's sum instead of by $N$ and tones come out right again.

```python
import numpy as np
from scipy.signal import windows

fs, N = 1000, 1000                               # 1 Hz bins
t = np.arange(N) / fs
x = np.sin(2*np.pi*100.5*t) + 0.001 * np.sin(2*np.pi*140*t)   # 60 dB apart

for name in ("boxcar", "hann", "blackman", "flattop"):
    w = windows.get_window(name, N)
    A = 2 * np.abs(np.fft.rfft(x * w)) / w.sum()
    dB = 20 * np.log10(A)
    print(f"{name:9s} strong tone reads {A.max():.3f}; "
          f"at 140 Hz {dB[140]:6.1f} dB, nearby floor {dB[133:137].max():6.1f} dB")
```
```text
boxcar    strong tone reads 0.638; at 140 Hz  -43.1 dB, nearby floor  -41.3 dB
hann      strong tone reads 0.849; at 140 Hz  -60.0 dB, nearby floor -100.7 dB
blackman  strong tone reads 0.881; at 140 Hz  -60.0 dB, nearby floor -108.1 dB
flattop   strong tone reads 0.999; at 140 Hz  -60.0 dB, nearby floor  -93.5 dB
```

With no window, the floor near 140 Hz is higher than the tone we're looking for. With Hann, it stands clear by about 40 dB. Look at the amplitudes too. Because 100.5 Hz falls between bins, the peak reads low: that's **scalloping loss**, 36% with no window, 15% with Hann, nearly nothing with a flat top.

#### Zero Padding Isn't Resolution
Tacking zeros onto the block gives you more bins, closer together. The curve looks smoother and a peak's position is easier to read. It does **not** help you separate two close tones, because no new information went in. **Resolution comes from recording longer:** you can split two tones reliably only if they're further apart than roughly $1/T$ (with a rectangle) or $2/T$ (with Hann), where $T$ is the length in seconds.

```python
import numpy as np

fs = 1000
def peaks(seconds, nfft):
    t = np.arange(int(seconds * fs)) / fs
    x = np.sin(2*np.pi*100*t) + np.sin(2*np.pi*102*t)          # 2 Hz apart
    A = np.abs(np.fft.rfft(x * np.hanning(len(t)), nfft))
    f = np.fft.rfftfreq(nfft, 1 / fs)
    top = (A[1:-1] > A[:-2]) & (A[1:-1] > A[2:]) & (A[1:-1] > 0.5 * A.max())
    return np.round(f[1:-1][top], 1).tolist()

print("0.2 s, no padding:   ", peaks(0.2, 200))
print("0.2 s, padded to 16k:", peaks(0.2, 16000))
print("2 s, no padding:     ", peaks(2.0, 2000))
```
```text
0.2 s, no padding:    [100.0]
0.2 s, padded to 16k: [101.0]
2 s, no padding:      [100.0, 102.0]
```

Eighty times as many bins, and still one blob. Ten times as much *signal*, and there are your two tones.

> [!TIP]
> **Reading a frequency more finely than the bin spacing** is fine for a single, isolated tone. Fit a parabola through the top three points in dB, or zero pad and take the maximum. That's locating one peak, not splitting two.

> **Try It Yourself (8 mins):** (a) You must separate tones at 440 and 442 Hz with a Hann window. Roughly how long must you record? (b) A machine hums at exactly 50 Hz and you sample at 1,000 Hz. Name a block length that gives zero leakage without a window. (c) In the first code block, move 140 Hz to 104 Hz. Which windows still find the weak tone?

### 14. Spectrograms: Frequency Over Time

One FFT of a whole song tells you which notes occur but not when. The fix is obvious and effective: chop the signal into short overlapping blocks, window each one, FFT each one, and stack the results side by side as a picture. That's the **short-time Fourier transform (STFT)**, and its picture is a **spectrogram**.

#### The Trade You Can't Escape
Long blocks have fine frequency detail and vague timing. Short blocks are the reverse. The product of the two is fixed: a block of $T$ seconds blurs frequency by about $1/T$ hertz. This is the **uncertainty principle** of signal processing, and it's the same mathematics as the one in quantum mechanics.

![Two spectrograms of the same signal: a rising chirp, a steady tone and one click. With 16 ms blocks the click is a sharp vertical line and the tone is thick. With 128 ms blocks the tone is thin and the click is smeared wide.](figures/fig06_spectrograms.svg)

*Figure 8. One signal, two block lengths. Neither is right. Each answers a different question. (Brighter means stronger.)*

Neither picture is "the" spectrogram. Choose for the feature you care about:

| Setting | Rule of thumb |
| :--- | :--- |
| Block length | Long enough to separate your frequencies: $T \gtrsim 2/\Delta f$ with Hann |
| Hop | A quarter to half of a block. More overlap looks smoother but adds no resolution |
| Window | Hann |
| Color scale | Decibels, clipped to a 60–80 dB range, in a palette that also works in grayscale |

For speech, 20–30 ms blocks are typical, because the voice hardly changes in that time. For music, 50–100 ms is a common start.

#### In Code
SciPy's current tool is `ShortTimeFFT`. The older `stft` and `spectrogram` functions still work but are marked legacy in the documentation, so prefer the class in new code:

```python
import numpy as np
from scipy.signal import ShortTimeFFT
from scipy.signal.windows import hann

fs = 8000
t = np.arange(2 * fs) / fs
x = np.where(t < 1, np.sin(2*np.pi*500*t), np.sin(2*np.pi*1500*t))   # a note change

sft = ShortTimeFFT(hann(256, sym=False), hop=64, fs=fs, scale_to="magnitude")
S = 20 * np.log10(np.abs(sft.stft(x)) + 1e-6)     # rows: frequency, columns: time
times = sft.t(len(x))
for want in (0.5, 1.5):
    col = np.argmin(abs(times - want))
    print(f"at {want} s the strongest bin is {sft.f[S[:, col].argmax()]:.0f} Hz")
print("bins", S.shape[0], " bin spacing", sft.delta_f, "Hz  frame step", sft.delta_t * 1000, "ms")
```
```text
at 0.5 s the strongest bin is 500 Hz
at 1.5 s the strongest bin is 1500 Hz
bins 129  bin spacing 31.25 Hz  frame step 8.0 ms
```

To plot it: `plt.pcolormesh(times, sft.f, S, vmin=S.max() - 70, cmap="cividis")`.

The STFT is also a workshop, not just a display. Change the numbers and transform back (`sft.istft`), and you've done **spectral editing**: noise reducers, pitch shifters and many vocal effects work this way.

> **Try It Yourself (8 mins):** (a) With $f_s = 16$ kHz, what block length in samples gives bins 25 Hz apart? How long is it in milliseconds? (b) Bird chirps 10 ms apart are blurring together in your spectrogram. Which way do you change the block length, and what do you lose? (c) Change the code to 2,048-sample blocks. How far apart are the bins now?

### 15. Correlation: How Alike Are Two Signals?

Slide one signal past another. At each offset, multiply them together and add up. A big sum means they match at that offset. That's **cross-correlation**, and it answers "where?" and "how late?" questions.

$$
r_{xy}[k] = \sum_n x[n]\,y[n+k]
$$

It looks like convolution, and it is, with one of the signals played backwards. The purposes differ: convolution asks what a system does, and correlation asks where a pattern is.

#### Job 1: Measuring a Delay
Two microphones hear the same noise. The offset where their correlation peaks is the difference in arrival time. This is how gunshot locators, some leak detectors on water pipes, and your own ears (partly) find direction.

```python
import numpy as np
from scipy.signal import correlate, correlation_lags

fs = 48_000
rng = np.random.default_rng(5)
source = rng.normal(size=fs // 4)                # 250 ms of any noisy sound
late = 37                                        # samples
mic1 = source + rng.normal(size=source.size)     # each mic adds its own noise,
mic2 = np.roll(source, late) + rng.normal(size=source.size)    # as loud as the sound

r = correlate(mic2, mic1)
lag = correlation_lags(len(mic2), len(mic1))[np.argmax(r)]
print(f"delay {lag} samples = {lag / fs * 1e3:.3f} ms = {lag / fs * 343 * 100:.1f} cm of air")
```
```text
delay 37 samples = 0.771 ms = 26.4 cm of air
```

Here the noise is as strong as the signal in both microphones, and the answer is still exact. Matching across 12,000 samples adds up the agreement and averages away the rest.

> [!IMPORTANT]
> **Check the sign convention every time.** Does a positive lag mean "second is later" or "first is later"? Libraries differ, and so do argument orders. Test with a delay you know, as above, before trusting one you don't.

#### Job 2: Finding a Rhythm
Correlate a signal with *itself* and you get the **autocorrelation**. At zero offset it equals the energy, which is always the maximum. If the signal repeats every $P$ samples, there's another peak at $P$. That makes a respectable pitch detector, and it works even when the fundamental frequency is missing from the sound:

```python
import numpy as np

fs = 8000
t = np.arange(800) / fs
x = sum(np.sin(2 * np.pi * f * t + f) for f in (400, 600, 800))   # no 200 Hz in here!
r = np.correlate(x, x, mode="full")[len(x) - 1:]
lo, hi = fs // 500, fs // 80                     # look for pitches from 80 to 500 Hz
P = lo + np.argmax(r[lo:hi])
print(f"period {P} samples -> pitch {fs / P:.0f} Hz")
```
```text
period 40 samples -> pitch 200 Hz
```

The tones at 400, 600 and 800 Hz are all multiples of 200, so the waveform repeats 200 times a second, and that's the pitch most listeners report. An FFT peak-picker would have said 400, 600 or 800.

#### The Link to Spectra
The Fourier transform of a signal's autocorrelation is its power spectrum (the **Wiener–Khinchin theorem**). They hold the same information. Noise that's unrelated from one sample to the next has an autocorrelation that's a single spike, and a spectrum that's flat. That's what **white noise** means.

> **Try It Yourself (8 mins):** (a) Compute $r[0]$, $r[1]$ and $r[2]$ by hand for $[1, 2, 1]$ correlated with itself. (b) Two microphones are 20 cm apart. What's the largest possible delay, in samples at 48 kHz? What would it mean if your code reported 60?

## Part 3: Designing Filters

### 16. The z-Transform: Poles, Zeros and a Map of Every Filter

Every digital filter in this part is built from three operations: multiply, add and delay by one sample. The **z-transform** gives the delay a symbol, and suddenly filters become fractions you can factor.

#### Delay Gets a Letter
Write $z^{-1}$ for "one sample ago." A signal's z-transform is $X(z) = \sum_n x[n]z^{-n}$, and delaying a signal multiplies it by $z^{-1}$. Now take a general **difference equation**, the recipe your code actually runs:

$$
y[n] = b_0x[n] + b_1x[n-1] + b_2x[n-2] - a_1y[n-1] - a_2y[n-2]
$$

Swap delays for $z^{-1}$, collect terms, and you get the **transfer function**:

$$
H(z) = \frac{Y(z)}{X(z)} = \frac{b_0 + b_1z^{-1} + b_2z^{-2}}{1 + a_1z^{-1} + a_2z^{-2}}
$$

The $b$'s work on inputs, and the $a$'s feed old outputs back. SciPy uses exactly this convention. Watch the minus signs: some textbooks and chip vendors define the $a$'s with the opposite sign, and mixing them up is a rite of passage.

#### Poles and Zeros
Where the top of the fraction is zero, the filter blocks completely: those $z$ values are **zeros**. Where the bottom is zero, the response blows up: those are **poles**. Together with one overall gain, they *are* the filter.

To get the frequency response, walk $z$ around the **unit circle**, $z = e^{j\omega}$. Zero frequency is at the 3 o'clock position and Nyquist is at 9 o'clock. Imagine a rubber sheet over the plane, with a tall tent pole under each pole and a thumbtack at each zero. The height you feel as you walk the circle is the gain.

![Left: the complex plane with a unit circle, two zeros marked o on the circle at plus and minus 60 degrees, and two poles marked x just inside them. Right: the frequency response, flat with a deep narrow notch at one third of Nyquist.](figures/fig07_polezero.svg)

*Figure 9. A notch filter as a map. The zeros kill one frequency. The poles close behind them restore everything else.*

| You see | It means |
| :--- | :--- |
| Zero on the circle | Total silence at that angle's frequency |
| Pole near the circle | A resonant peak there; closer means sharper *and* longer ringing |
| Pole and zero close together | They cancel, except very nearby |
| Poles off the real axis come in mirrored pairs | The coefficients are real |
| **Any pole on or outside the circle** | **Unstable. The output can grow without limit** |

#### The Stability Rule
A pole at radius $r$ contributes a term like $r^n$ to the impulse response. If $r<1$ it decays. If $r>1$ it explodes. So **all poles must be strictly inside the unit circle.** A filter without feedback has no poles to worry about (just harmless ones at the origin) and can't be unstable.

**Worked example.** For $y[n] = x[n] + 0.9\,y[n-1]$, the transfer function is $1/(1 - 0.9z^{-1})$, with a pole at 0.9: stable, with a long smooth tail. At $\omega = 0$ the gain is $1/(1-0.9) = 10$. At Nyquist, where $z=-1$, it's $1/1.9 = 0.526$. A low-pass. Change 0.9 to 1.01 and it eats itself.

```python
import numpy as np
from scipy import signal

w0, r = np.pi / 3, 0.95                          # notch angle, pole radius
b = np.poly([np.exp(1j*w0), np.exp(-1j*w0)]).real
a = np.poly([r*np.exp(1j*w0), r*np.exp(-1j*w0)]).real
print("b =", np.round(b, 4), " a =", np.round(a, 4))
w, H = signal.freqz(b, a, worN=[0, 0.9*w0, w0, 1.1*w0, np.pi])
print("gain:", np.round(np.abs(H), 3))
print("stable:", bool(np.all(np.abs(np.roots(a)) < 1)))
```
```text
b = [ 1. -1.  1.]  a = [ 1.     -0.95    0.9025]
gain: [1.05  0.945 0.    0.945 1.052]
stable: True
```

> **Try It Yourself (8 mins):** (a) Find the poles of $y[n] = x[n] + 1.6\,y[n-1] - 0.8\,y[n-2]$. Is it stable? At $f_s = 8$ kHz, roughly what frequency does it favor? (b) Where are the zeros of the moving average of 4 samples, $1 + z^{-1} + z^{-2} + z^{-3}$? Which frequencies does it silence?

### 17. FIR Filters: Two Ways to Choose the List

A **finite impulse response (FIR)** filter has no feedback. Each output is a weighted sum of recent inputs, $y[n] = \sum_k h[k]x[n-k]$, and the weights are called **taps**. FIR filters can't be unstable, and if the taps are symmetric they delay every frequency equally. The price is length: sharp ones need a lot of taps.

#### Start with a Specification
"Remove the high stuff" isn't a specification. This is:

| Term | Meaning | Example |
| :--- | :--- | :--- |
| **Passband** | What must get through, and how flat | 0–1,000 Hz within ±0.1 dB |
| **Stopband** | What must go, and how far down | Above 1,300 Hz, at least 50 dB down |
| **Transition band** | The no-promises zone between | 1,000–1,300 Hz |

The transition width is what costs you. A handy estimate from fred harris, who spells his name without capitals:

$$
N \approx \frac{A_{\text{stop}}}{22\,\Delta f/f_s}
$$

For 50 dB with a 300 Hz transition at 8 kHz: $50/(22 \times 0.0375) \approx 61$ taps. Halve the transition and you double the taps.

#### Method 1: The Windowed Sinc
The perfect low-pass is a rectangle in frequency. Its impulse response is a sinc, which goes on forever in both directions. So take the middle piece and fade its ends with a window. That's the whole method:

$$
h[n] = \frac{2f_c}{f_s}\,\text{sinc}\!\left(\frac{2f_c}{f_s}\Big(n - \frac{N-1}{2}\Big)\right) w[n]
$$

Without the window you'd get Section 9's Gibbs horns, right in your passband. SciPy calls this `firwin`. It's simple and dependable, and for most jobs you can stop here.

#### Method 2: Parks–McClellan
The window method makes tiny errors far from the edge and large ones near it. That's wasteful: your specification only cares about the *worst* error. In 1972, Thomas Parks and James McClellan published an algorithm that spreads the error evenly, so the ripples all have the same height. The result is **equiripple**, and no FIR filter of that length does better on the worst case. SciPy calls it `remez`, after the exchange method inside.

```python
import numpy as np
from scipy import signal

fs, N = 8000, 61
win = signal.firwin(N, 1150, fs=fs)              # Hamming window by default
pm = signal.remez(N, [0, 1000, 1300, 4000], [1, 0], fs=fs)

n = np.arange(N) - (N - 1) / 2                   # the same thing by hand
mine = 2*1150/fs * np.sinc(2*1150/fs * n) * np.hamming(N)
print("firwin is a windowed sinc:", np.allclose(win, mine / mine.sum()))

f = np.linspace(0, 4000, 4001)
for name, h in (("window", win), ("Parks-McClellan", pm)):
    H = np.abs(signal.freqz(h, worN=f, fs=fs)[1])
    ripple = 20 * np.log10(np.max(np.abs(H[f <= 1000] - 1)) + 1)
    print(f"{name:16s} passband ripple {ripple:.3f} dB, "
          f"worst stopband {20*np.log10(H[f >= 1300].max()):.1f} dB")
```
```text
firwin is a windowed sinc: True
window           passband ripple 0.457 dB, worst stopband -25.6 dB
Parks-McClellan  passband ripple 0.051 dB, worst stopband -44.7 dB
```

![Gain in decibels of two 61-tap low-pass filters. The windowed design's stopband ripples shrink with distance. The Parks-McClellan design's ripples are all the same height and it reaches the stopband sooner.](figures/fig08_fir.svg)

*Figure 10. Same length, different philosophy. Equiripple meets a tight transition, and the window method gets quieter far away.*

Which one? If you want "a decent low-pass, quickly," use `firwin`. If you have a specification to meet at the lowest cost, use `remez`. One quirk: for difficult designs `remez` can fail to converge or return nonsense, so **always plot the response of any filter you design.**

#### Other Shapes for Free
A high-pass is "everything minus the low-pass": negate the taps and add 1 to the middle one. A band-pass is a difference of two low-passes. `firwin` does both through its `pass_zero` argument. High-passes need an odd number of taps, because an even-length symmetric filter is stuck at zero gain at Nyquist.

> **Try It Yourself (8 mins):** (a) Estimate the taps needed for 60 dB of rejection with a 100 Hz transition at 48 kHz. (b) Design it with `remez` for a 1 kHz passband edge and measure the result. How close was the estimate? (c) Why might you lower the sample rate first? (Hint for Section 21.)

### 18. IIR Filters: Feedback Buys Sharpness

An **infinite impulse response (IIR)** filter feeds its own past outputs back in. A single poke echoes around forever, at least in theory. The reward is efficiency: a handful of multiplications can do what takes an FIR filter dozens or hundreds.

#### The Simplest One, by Hand
The one-pole low-pass is the most used filter on Earth. You may know it as the exponential moving average:

$$
y[n] = \alpha\,x[n] + (1-\alpha)\,y[n-1]
$$

It's the digital cousin of a resistor feeding a capacitor. To get a cutoff $f_c$ well below the sample rate, use $\alpha = 1 - e^{-2\pi f_c/f_s}$. For 10 Hz at 1,000 samples per second, $\alpha = 1-e^{-0.0628} = 0.061$. Its slope is a gentle 6 dB per octave.

#### Borrowing from the Analog World
Engineers had decades of excellent analog filter recipes before digital arrived, and we still use them:

| Family | Personality | Choose it when |
| :--- | :--- | :--- |
| **Butterworth** (1930) | As flat as possible in the passband, moderate slope | You don't know what to choose |
| **Chebyshev I** | Ripple in the passband, steeper | A little ripple is fine |
| **Chebyshev II** | Flat passband, ripple in the stopband | You want flatness and a sharp edge |
| **Elliptic (Cauer)** | Ripple in both, steepest of all | Multiplications are expensive |
| **Bessel** | Gentle slope, nearly constant delay | The waveform's shape matters |

A Butterworth low-pass of **order** $N$ has gain

$$
\lvert H\rvert = \frac{1}{\sqrt{1 + (f/f_c)^{2N}}}
$$

At the cutoff that's always 0.707, or −3 dB, whatever the order. Beyond it, each order adds 6 dB per octave.

To carry an analog design into $z$, we use the **bilinear transform**. It squeezes the infinite analog frequency axis into the range up to Nyquist, which bends the scale, so the cutoff is nudged beforehand to land in the right place (**prewarping**). `scipy.signal.butter` handles all of this. You give it hertz and `fs`.

#### FIR or IIR?
Let's price Section 17's specification both ways:

```python
import numpy as np
from scipy import signal

fs, fpass, fstop, ripple, stop = 8000, 1000, 1300, 0.1, 50
orders = {
    "Butterworth": signal.buttord(fpass, fstop, ripple, stop, fs=fs)[0],
    "Chebyshev I": signal.cheb1ord(fpass, fstop, ripple, stop, fs=fs)[0],
    "Elliptic": signal.ellipord(fpass, fstop, ripple, stop, fs=fs)[0]}
for name, n in orders.items():
    print(f"{name:12s} order {n:2d}: about {5 * ((n + 1) // 2)} multiplications per sample")

for taps in range(41, 121, 2):
    h = signal.remez(taps, [0, fpass, fstop, fs / 2], [1, 0], weight=[1, 3.7], fs=fs)
    f, H = signal.freqz(h, worN=4000, fs=fs)
    H = np.abs(H)
    if H[f >= fstop].max() < 10**(-stop / 20) and abs(H[f <= fpass] - 1).max() < 0.0115:
        print(f"FIR (remez)  {taps} taps: {taps} multiplications ({(taps + 1) // 2} if symmetry is used)")
        break
```
```text
Butterworth  order 26: about 65 multiplications per sample
Chebyshev I  order 11: about 30 multiplications per sample
Elliptic     order  6: about 15 multiplications per sample
FIR (remez)  63 taps: 63 multiplications (32 if symmetry is used)
```

| | FIR | IIR |
| :--- | :--- | :--- |
| Cost for a sharp edge | High | Low |
| Can be unstable | Never | Yes, with bad coefficients or rounding |
| Same delay at all frequencies | Yes, if symmetric | No |
| Behavior with small integers | Forgiving | Delicate (Section 19) |
| Good fit for | Data, communications, anything offline | Audio tone controls, control loops, tiny chips |

```mermaid
flowchart TD
  A["Need a filter"] --> B{"Processing a file, all data available?"}
  B -- "Yes" --> C["Either kind, run zero-phase"]
  B -- "No, live" --> D{"Must the waveform keep its shape?"}
  D -- "Yes" --> E["Linear-phase FIR"]
  D -- "No" --> F{"Tight on compute or delay?"}
  F -- "Yes" --> G["IIR, as biquads"]
  F -- "No" --> E
```

*Figure 11. A decision chart that's right most of the time.*

> **Try It Yourself (8 mins):** (a) How far down is a 4th-order Butterworth low-pass one octave above its cutoff? Use the formula. (b) What $\alpha$ gives a one-pole smoother a 2 Hz cutoff at 100 samples per second? (c) Design the elliptic filter with `signal.ellip(..., output="sos")` and plot it. Can you see ripple on both sides?

### 19. Biquads, and When Rounding Bites

Nobody runs an 8th-order filter as one big fraction. They run four small ones in a row. The reason is worth knowing, because the failure is spectacular.

#### The Universal Building Block
A **biquad** is a second-order section: two poles, two zeros, five multiplications and two memory cells. Chains of biquads (**second-order sections**, SOS) can build any IIR filter. Every knob on a digital equalizer is probably a biquad.

Robert Bristow-Johnson's *Audio EQ Cookbook*, now hosted as a W3C note, gives formulas for the standard shapes. The notch, for center frequency $f_0$ and sharpness $Q$, is:

$$
\begin{aligned}
\omega_0 &= 2\pi f_0/f_s, \qquad \alpha = \frac{\sin\omega_0}{2Q} \\
b &= [\,1,\ -2\cos\omega_0,\ 1\,] \\
a &= [\,1+\alpha,\ -2\cos\omega_0,\ 1-\alpha\,]
\end{aligned}
$$

Divide everything by $a_0 = 1+\alpha$ before use. The notch's width is about $f_0/Q$. A **Q** of 30 at 60 Hz removes a slot 2 Hz wide.

The loop itself is a few lines. This arrangement (*transposed direct form II*) is the one to memorize:

```python
import numpy as np
from scipy import signal

def notch(f0, q, fs):
    w = 2 * np.pi * f0 / fs
    alpha = np.sin(w) / (2 * q)
    b, a = np.array([1, -2*np.cos(w), 1]), np.array([1 + alpha, -2*np.cos(w), 1 - alpha])
    return b / a[0], a / a[0]

def run(b, a, x):
    s1 = s2 = 0.0
    y = np.empty(len(x))
    for n, v in enumerate(x):
        y[n] = b[0] * v + s1
        s1 = b[1] * v - a[1] * y[n] + s2
        s2 = b[2] * v - a[2] * y[n]
    return y

fs = 1000
t = np.arange(3 * fs) / fs
x = np.sin(2*np.pi*60*t) + 0.2 * np.sin(2*np.pi*10*t)     # hum over a small slow signal
b, a = notch(60, 30, fs)
y = run(b, a, x)
print("matches lfilter:", np.allclose(y, signal.lfilter(b, a, x)))
for lo, hi in ((0, 200), (500, 700), (2000, 2200)):
    left = 2 * abs(np.mean(y[lo:hi] * np.exp(-2j * np.pi * 60 * t[lo:hi])))
    print(f"hum left after {lo/1000:.1f} s: {left:.4f}")
```
```text
matches lfilter: True
hum left after 0.0 s: 0.5761
hum left after 0.5 s: 0.0268
hum left after 2.0 s: 0.0000
```

Notice that the notch needs time to work. A narrow filter must listen for a long time to know what's inside its narrow slot. That's the uncertainty principle again, and it means notches **ring**: hit one with a click and it hums at its own frequency for a while.

#### Why Not One Big Fraction?
The poles of a high-order polynomial are extremely sensitive to its coefficients. Rounding in the 16th digit can move them outside the unit circle:

```python
import numpy as np
from scipy import signal

fs = 48_000
x = np.random.default_rng(0).normal(size=fs)
for order in (4, 8, 12):
    b, a = signal.butter(order, 200, fs=fs)
    sos = signal.butter(order, 200, fs=fs, output="sos")
    with np.errstate(all="ignore"):
        big = np.max(np.abs(signal.lfilter(b, a, x)))
    print(f"order {order:2d}: largest pole {np.abs(np.roots(a)).max():.4f}, "
          f"one fraction peaks at {big:.3g}, sections peak at {np.abs(signal.sosfilt(sos, x)).max():.3g}")
```
```text
order  4: largest pole 0.9900, one fraction peaks at 0.272, sections peak at 0.272
order  8: largest pole 0.9940, one fraction peaks at 0.292, sections peak at 0.292
order 12: largest pole 1.0702, one fraction peaks at nan, sections peak at 0.307
```

> [!WARNING]
> **Always ask for `output="sos"`** and use `sosfilt` or `sosfiltfilt`. The `b, a` form is SciPy's default for historical reasons. It's fine for low orders and a trap for high ones.

#### Fixed Point: Small Chips, Whole Numbers
Many microcontrollers do signal processing in integers. In **Q15** format, a 16-bit integer stands for a fraction: 32,768 means 1.0, so the range is −1 to just under 1. Multiply two and you shift right by 15 bits. Three things go wrong:

- **Coefficients round.** Biquad values near 2 need a different format (such as Q14), and low-frequency filters have poles so close to the circle that rounding shifts them noticeably. With 14 fractional bits, a pole pair meant for 60 Hz at 48 kHz has $a_1 \approx -2\cos(\omega_0)$ within 0.0001 of −2, about one rounding step.
- **Sums overflow.** Integer overflow wraps from loud positive to loud negative, a horrible crack. Use a wider accumulator and *saturating* arithmetic, which clips instead.
- **Tiny loops never die.** Rounding in the feedback path can keep a filter muttering to itself after the input stops, called a **limit cycle**.

The cures: 32-bit state, scale the signal to leave **headroom**, process low frequencies at a lower sample rate, or pick a chip with a floating-point unit and move on with your life. Many modern small ones have it.

> **Try It Yourself (8 mins):** (a) What Q gives a 1 Hz wide notch at 50 Hz? (b) What's 0.3 as a Q15 integer? (c) In the first code block, raise Q to 300. How much hum is left after half a second? Why isn't sharper always better?

### 20. Phase, Group Delay and Filtering Backwards

Filters change *when* things happen as well as how loud they are. Sometimes nobody cares. Sometimes it moves a heartbeat's peak and ruins your study.

#### Linear Phase Means Pure Delay
A delay of $D$ samples multiplies each frequency by $e^{-j\omega D}$, a phase that falls in a straight line. So if a filter's phase is a straight line, it delays everything equally and the waveform keeps its shape. Symmetric FIR filters do exactly this, with a delay of $(N-1)/2$ samples. A 201-tap filter at 8 kHz is 100 samples late, or 12.5 ms.

For other filters, the useful measure is **group delay**, the slope of the phase:

$$
\tau(\omega) = -\frac{d\phi}{d\omega}
$$

It tells you how late a small packet of energy around that frequency arrives. IIR filters are worst near their cutoff, where some frequencies lag behind others and sharp events get smeared.

#### The Zero-Phase Trick
If you have the whole recording, you can cheat time. Filter it forwards, flip the result, filter again, and flip back. The second pass undoes the first one's delay exactly. That's `filtfilt`, and its SOS sibling `sosfiltfilt`.

```python
import numpy as np
from scipy import signal

fs = 500
t = np.arange(2 * fs) / fs
bump = np.exp(-((t - 1) / 0.02)**2)              # a smooth pulse at exactly 1.000 s
x = bump + np.random.default_rng(2).normal(0, 0.05, t.size)

sos = signal.butter(4, 20, fs=fs, output="sos")
fir = signal.firwin(101, 20, fs=fs)
outs = {"IIR forward": signal.sosfilt(sos, x),
        "IIR filtfilt": signal.sosfiltfilt(sos, x),
        "FIR as is": signal.lfilter(fir, 1, x),
        "FIR shifted": np.convolve(x, fir, mode="same")}
for name, y in outs.items():
    print(f"{name:13s} peak at {t[np.argmax(y)]:.3f} s, height {y.max():.2f}")

w, H = signal.freqz_sos(sos, worN=[20], fs=fs)
print(f"gain at 20 Hz: one pass {20*np.log10(abs(H[0])):.1f} dB, two passes {40*np.log10(abs(H[0])):.1f} dB")
```
```text
IIR forward   peak at 1.024 s, height 0.92
IIR filtfilt  peak at 1.000 s, height 0.89
FIR as is     peak at 1.100 s, height 0.89
FIR shifted   peak at 1.000 s, height 0.89
gain at 20 Hz: one pass -3.0 dB, two passes -6.0 dB
```

![A pulse centered at 1.0 seconds, filtered three ways. The forward IIR output peaks late and is lopsided. The filtfilt output is centered and symmetric.](figures/fig09_phase.svg)

*Figure 12. The same filter run forwards only, and run both ways.*

Three cautions about `filtfilt`:

1. **The filter is applied twice.** Your −3 dB cutoff becomes −6 dB, and the order effectively doubles. Say so when you report your method.
2. **It isn't causal.** The output starts reacting *before* the event, because the backward pass saw it coming. If your question is "when did it begin?", that's a problem.
3. **It can't run live.** You need the end of the recording before you can start.

> **Try It Yourself (5 mins):** (a) How late, in milliseconds, is a 101-tap linear-phase FIR at 500 Hz? Does the code agree? (b) A colleague used `filtfilt` and reports that brain activity began 5 ms before the stimulus. What do you suggest?

### 21. Changing the Sample Rate

You often have more samples than you need, or the wrong number of them. Changing the rate well takes one filter and one rule.

#### Going Down: Decimation
Keeping every $M$-th sample is just sampling again at a lower rate, so the Nyquist limit drops too, and anything above it aliases. The rule is **filter first, then throw away**. The filter's cutoff belongs a little under the *new* Nyquist frequency.

```python
import numpy as np
from scipy import signal

fs, M = 48_000, 6                                # going to 8 kHz
t = np.arange(fs) / fs
x = np.sin(2*np.pi*1000*t) + np.sin(2*np.pi*9000*t)      # 9 kHz can't survive this trip

h = signal.firwin(121, 3500, fs=fs)
good, bad = np.convolve(x, h, mode="same")[::M], x[::M]
tt = t[::M]
amp = lambda y, f: 2 * abs(np.mean(y * np.exp(-2j * np.pi * f * tt)))
print(f"just skipping samples: tone at 1000 Hz has amplitude {amp(bad, 1000):.3f}")
print(f"filter, then skip:     tone at 1000 Hz has amplitude {amp(good, 1000):.3f}")
```
```text
just skipping samples: tone at 1000 Hz has amplitude 2.000
filter, then skip:     tone at 1000 Hz has amplitude 0.999
```

The 9 kHz tone aliased to exactly 1 kHz and landed on top of the one we wanted. Skipping samples gave the wrong answer with no warning at all.

#### Going Up: Interpolation
To raise the rate by $L$, insert $L-1$ zeros after each sample, then low-pass filter. The zeros create mirror-image copies of the spectrum (**images**), and the filter removes them. Multiply by $L$ to restore the level. No new information appears, just more points on the same curve.

#### Fractions, and Skipping the Waste
For 44.1 to 48 kHz, go up by 160 and down by 147. Done literally, that means running at 7 million samples per second. It isn't done literally. When decimating, most filter outputs get thrown away, so don't compute them. When interpolating, most inputs are zero, so don't multiply by them.

Splitting the filter into $M$ sub-filters, each holding every $M$-th tap, organizes this neatly. That's a **polyphase** filter: the same output with $1/M$ of the work. `sp.decimate_polyphase` shows how, and the tests confirm it matches the slow way. `scipy.signal.resample_poly(x, up, down)` is the version to use.

```python
import numpy as np
from scipy import signal
import sp                                        # from this repo's code/ folder

rng = np.random.default_rng(0)
x, h = rng.normal(size=48_000), signal.firwin(121, 3500, fs=48_000)
same = np.allclose(sp.decimate_naive(x, h, 6), sp.decimate_polyphase(x, h, 6))
print("same answer:", same, "| multiplications per output:", 121 * 6, "vs", 121)

y = signal.resample_poly(np.sin(2*np.pi*1000*np.arange(44_100)/44_100), 160, 147)
ref = np.sin(2*np.pi*1000*np.arange(48_000)/48_000)
print(len(y), "samples; worst error away from the ends:", f"{np.abs(y - ref)[500:-500].max():.4f}")
```
```text
same answer: True | multiplications per output: 726 vs 121
48000 samples; worst error away from the ends: 0.0007
```

> [!NOTE]
> **Avoid `scipy.signal.resample` for ordinary recordings.** It works through one giant FFT, which assumes the signal repeats, so mismatched ends cause ripples. It's great for truly periodic data. `resample_poly` is the safer habit.

Lowering the rate early is often the cheapest optimization you have. Filters get shorter in proportion (Section 17's formula depends on $\Delta f/f_s$), and there are fewer samples to run them on, so the saving is *squared*.

> **Try It Yourself (8 mins):** (a) You have accelerometer data at 3,200 Hz and care only about vibration under 100 Hz. What's a sensible decimation factor, and where does the filter's stopband need to begin? (b) What up and down factors take 32 kHz to 48 kHz? (c) An FIR low-pass costs 1,000 taps at 48 kHz. About how many multiplications per second does it take there, and how many if you could do the same job at 8 kHz?

## Part 4: Noise and Hidden Signals

### 22. Noise, SNR and the Power of Averaging

Noise isn't one thing. Knowing which kind you have tells you which tool will work, and which will waste your afternoon.

#### A Field Guide

| Kind | What it looks like | What removes it |
| :--- | :--- | :--- |
| **White** (hiss, thermal) | Flat spectrum, no memory | Filter to the band you need, then average |
| **Pink, or 1/f** (drift, flicker) | Stronger at low frequencies | High-pass, or measure differences |
| **Hum** (mains) | Lines at 50 or 60 Hz and multiples | Fit and subtract, or notch (Section 30) |
| **Impulsive** (clicks, dropouts) | Rare, huge, brief | Median, or find and repair (Section 29) |
| **Interference** (someone else's signal) | Structured, often in its own band | Filter, or adaptive cancel (Section 25) |
| **Quantization** | Looks white if dithered | More bits, or oversample |

The words matter. **White** describes the spectrum: every frequency equally. **Gaussian** describes the histogram: a bell curve. Noise can be either one without the other.

#### Why Filtering Improves SNR
White noise power is spread evenly from 0 to Nyquist. If your signal occupies one tenth of that range, a band-pass filter keeps all of the signal and one tenth of the noise power. That's a free 10 dB:

$$
\text{SNR gain} = 10\log_{10}\frac{f_s/2}{B}
$$

where $B$ is the width you keep. This is the honest limit of plain filtering. **Noise in the same band as your signal can't be filtered out**, because the filter can't tell them apart. For that you need to know something else about your signal, such as its exact shape (Section 24) or that it repeats.

#### Averaging Repeats
If you can trigger the same event many times, line up the recordings and average. The signal adds in step. The noise doesn't, so its RMS falls by $\sqrt{K}$ over $K$ repeats. In decibels that's $10\log_{10}K$: 3 dB per doubling. Brain researchers see microvolt responses to a beep this way, under activity many times bigger.

```python
import numpy as np

fs = 1000
t = np.arange(400) / fs
pulse = np.sin(2*np.pi*15*t) * np.exp(-((t - 0.2) / 0.05)**2)
rng = np.random.default_rng(7)

single = 10 * np.log10(np.mean(pulse**2))        # one trial's SNR, since noise power is 1
for repeats in (1, 16, 256):
    trials = pulse + rng.normal(0, 1.0, (repeats, t.size))
    avg = trials.mean(axis=0)
    snr = 10 * np.log10(np.mean(pulse**2) / np.mean((avg - pulse)**2))
    late = np.mean([np.roll(tr, rng.integers(-15, 16)) for tr in trials], axis=0)
    print(f"{repeats:4d} repeats: SNR {snr:5.1f} dB (theory {single + 10*np.log10(repeats):5.1f}), "
          f"peak {avg.max():.2f}, with sloppy timing {late.max():.2f}")
```
```text
   1 repeats: SNR -10.4 dB (theory -11.1), peak 2.26, with sloppy timing 2.26
  16 repeats: SNR   1.3 dB (theory   1.0), peak 1.34, with sloppy timing 1.11
 256 repeats: SNR  12.6 dB (theory  13.0), peak 0.91, with sloppy timing 0.64
```

The pulse's true peak is about 0.93, so the single trial's 2.26 is pure noise. Two lessons. The gain tracks theory to within the luck of the draw. And averaging demands **alignment**: with triggers that wobble by up to 15 ms either way, the pulse smears and its peak shrinks, however many repeats you add.

#### Oversampling
Averaging neighbors works too. Sample 4 times faster than you need, filter, decimate, and you've gained 6 dB, or one extra bit, provided the noise is white and at least about one step in size. (That's dither, showing up for work without being asked.)

> **Try It Yourself (8 mins):** (a) A signal fills 0–200 Hz and you sample at 8 kHz in white noise. How many dB does an ideal low-pass gain you? (b) Your SNR is −14 dB per trial and you need +6 dB. How many repeats? (c) Why doesn't averaging fix hum if you trigger exactly 10 times a second in a 60 Hz country? What trigger rate would help?

### 23. Power Spectral Density and Welch's Method

Ask "how much noise is there?" and the right answer is "over what bandwidth?" The **power spectral density (PSD)** is noise power per hertz. It has odd-looking units, such as V²/Hz, and data sheets often quote the square root, V/√Hz.

$$
\text{noise power in a band} = \int_{f_1}^{f_2} \text{PSD}(f)\,df
$$

For white noise, that's just density times width.

**Worked example.** A sensor's data sheet says 40 nV/√Hz. In a 1,000 Hz bandwidth, the noise is $40 \times \sqrt{1000} = 1{,}265$ nV, or about 1.3 µV RMS. Narrow the band to 10 Hz and it's 0.13 µV.

#### Tones and Noise Scale Differently
Here's a trap that catches professionals. Make your FFT longer and a tone's peak stays put (in amplitude scaling) while the noise floor *drops*, because each bin gets narrower and catches less noise. So "the noise floor is at −110 dB" is meaningless without the bin width. Use the right tool:

- **To measure a tone,** use an amplitude spectrum: divide by the window's sum. SciPy calls this `scaling="spectrum"`, squared.
- **To measure noise,** use a density: divide by $f_s$ times the sum of the squared window. SciPy calls this `scaling="density"`.

#### Why One FFT Isn't Enough
Take one FFT of white noise and you get a jagged mess, and here's the surprise: *more data doesn't smooth it*. A longer FFT gives you more bins, each just as erratic. The spread of each bin's estimate is as large as the estimate itself.

**Welch's method** (Peter Welch, 1967) spends the data differently. Cut it into overlapping blocks, window each, and average the power spectra. You give up frequency detail and get back a trustworthy curve.

![Two spectra of the same noise, which has a gentle resonance at 2.5 kHz. Top: a single long FFT is a dense jagged band more than 20 dB thick. Bottom: Welch's average is a smooth line with a clear bump at the resonance.](figures/fig10_welch.svg)

*Figure 13. The same ten seconds of data. Averaging turns grass into a lawn, and its shape and level can finally be read.*

```python
import numpy as np
from scipy import signal

fs, sigma = 8000, 0.2
rng = np.random.default_rng(3)
x = rng.normal(0, sigma, 10 * fs)                # white noise, known density
true = sigma**2 / (fs / 2)                       # all the power, spread over 0..fs/2

for name, (f, P) in {"one FFT": signal.periodogram(x, fs),
                     "Welch": signal.welch(x, fs, nperseg=1024)}.items():
    P = P[5:-5]
    print(f"{name:8s} mean/true {P.mean()/true:.3f}, scatter {P.std()/P.mean():.0%}, "
          f"bins {f[1]:.2f} Hz apart")

f, P = signal.welch(x, fs, nperseg=1024)
band = (f >= 1000) & (f <= 2000)
print(f"RMS from 1 to 2 kHz: {np.sqrt(np.sum(P[band]) * f[1]):.4f}, "
      f"expected {sigma * np.sqrt(1000 / 4000):.4f}")
```
```text
one FFT  mean/true 0.997, scatter 101%, bins 0.10 Hz apart
Welch    mean/true 0.999, scatter 8%, bins 7.81 Hz apart
RMS from 1 to 2 kHz: 0.1005, expected 0.1000
```

Both are right *on average*. Only one can be read at a glance. (For finding a pure, steady *tone*, the long FFT is the better tool, because its narrow bins let in so little noise.)

`nperseg` is the knob. Larger gives finer frequency detail and more scatter. Start with blocks that give you 5 to 10 bins across the narrowest feature you care about, and check that at least 10 blocks fit in your data. If they don't, record for longer.

> [!TIP]
> **If a few big glitches contaminate your data,** pass `average="median"` to `welch`. One bad block then can't drag the whole estimate up.

> **Try It Yourself (8 mins):** (a) A sensor has 5 µV/√Hz noise. How much RMS noise is there from 0 to 400 Hz? (b) White noise with RMS 1.0 is sampled at 2 kHz. What's its one-sided PSD? (c) In the code, set `nperseg` to 256 and 8192. Predict which way the scatter goes before you run it.

### 24. Matched Filters: Finding What You Know Is There

You know exactly what you're looking for: a sonar ping, a packet's opening pattern, a heartbeat. You just don't know when it arrives, and it's weaker than the noise. The best linear detector there is turns out to be simple: **correlate with a copy of the thing itself.**

#### Why It's the Best
At each offset, a correlation multiplies the received samples by the template and adds up. The template weights each sample by how much signal it should contain: listen hard where the signal is strong, ignore the rest. When the noise is white, no other linear filter gives a higher peak SNR. That's the **matched filter**, and its output SNR at the peak has a beautiful formula:

$$
\text{SNR}_{\text{peak}} = \frac{E}{\sigma^2}, \qquad E = \sum_n s[n]^2
$$

$E$ is the template's energy and $\sigma^2$ is the noise power per sample. **The shape doesn't appear.** A short loud pulse and a long quiet one with equal energy are equally detectable. That's liberating: if you can't shout, talk longer.

The shape does decide how *precisely* you can time the arrival. A long plain tone gives a broad, rippling peak. A **chirp**, whose frequency sweeps, gives a narrow one, because it only matches itself when lined up exactly. *The "Pro Enough" Guide to Building Lasers, Sonar & Sensing Devices* (§17) uses this for ranging.

```python
import numpy as np
from scipy import signal

fs, n = 8000, 1600
t = np.arange(n) / fs
rng = np.random.default_rng(12)
shapes = {"200 ms tone": np.sin(2*np.pi*1000*t),
          "200 ms chirp": signal.chirp(t, 700, t[-1], 1600)}

sigma, where = 2.0, 6000
for name, s in shapes.items():
    x = rng.normal(0, sigma, 16_000)
    x[where:where + n] += s
    mf = np.correlate(x, s, mode="valid") / (sigma * np.sqrt(np.sum(s**2)))   # noise RMS = 1
    alone = np.abs(np.correlate(np.pad(s, 400), s, mode="valid"))    # noise-free, near the peak
    print(f"{name} input SNR {10*np.log10(np.mean(s**2)/sigma**2):.1f} dB; "
          f"peak {np.abs(mf).max():.1f} sigma, {np.argmax(np.abs(mf)) - where:+d} samples off; "
          f"{np.sum(alone > 0.5 * alone.max())} offsets above half height")
```
```text
200 ms tone input SNR -9.0 dB; peak 13.6 sigma, -28 samples off; 601 offsets above half height
200 ms chirp input SNR -9.0 dB; peak 14.7 sigma, +0 samples off; 7 offsets above half height
```

Each sample's signal power is 9 dB *below* the noise. After the filter, the peak stands about 14 standard deviations tall, as the formula predicts ($\sqrt{800}/2 = 14.1$). Both shapes are detected equally well, but the tone's arrival time is off by 28 samples because its peak is broad. The chirp's is exact.

#### Setting the Threshold
Noise alone also makes bumps, and over many offsets some get large. With $\sigma$-scaled output, a 5σ bump from Gaussian noise is less than a one-in-a-million event per offset. So 5 or 6σ is a sensible first threshold, and you should then test it on recordings with no signal in them. The **false alarm rate** is part of the result: "we detected it" means little without "and here's how often we detect nothing."

#### When It Isn't White
If the noise is stronger at some frequencies, the plain matched filter listens too hard to the noisy ones. The fix is to **whiten** first: flatten the noise spectrum by filtering, apply the same filter to the template, then correlate. Gravitational wave detectors do essentially this. In Part 5 we do the poor person's version, removing the hum first.

> **Try It Yourself (8 mins):** (a) A pulse has 100 samples of amplitude 0.5 (a flat rectangle) in noise with $\sigma = 1$. What's the peak SNR as a power ratio and in dB? How many sigma is the peak? (b) You double the pulse's length and halve its amplitude. Better or worse?

### 25. Adaptive Filters: Letting the Filter Design Itself

Sometimes you can't design a filter in advance, because the interference drifts or the path it takes is unknown. An **adaptive filter** adjusts its own taps, sample by sample, to make an error as small as possible.

#### The Two-Microphone Trick
Someone is talking next to a noisy machine. Put one microphone near the talker (the **primary**) and one by the machine (the **reference**). The primary hears speech plus a version of the machine noise that has traveled through the room. The reference hears almost only the machine.

If we knew the room's effect, we'd filter the reference to match and subtract. We don't, so we let the filter learn it. Whatever part of the primary *can* be predicted from the reference is noise by definition. What's left over is the talker.

```mermaid
flowchart LR
  R["Reference mic: machine"] --> F["Adjustable FIR"]
  P["Primary mic: voice + noise"] --> S["Subtract"]
  F --> S
  S --> E["Output: cleaned voice"]
  E -- "nudges the taps" --> F
```

*Figure 14. The adaptive noise canceller. Its error signal is the output you want.*

#### LMS in One Line
The **least mean squares (LMS)** rule, from Bernard Widrow and Ted Hoff in 1960, is startlingly simple. After each output, nudge every tap in the direction that would have shrunk the error:

$$
\mathbf{w} \leftarrow \mathbf{w} + \mu\,e[n]\,\mathbf{x}[n]
$$

If you've met machine learning, you'll recognize it: gradient descent, one sample at a time, with $\mu$ as the learning rate. The practical version is **normalized LMS (NLMS)**, which divides by the recent input power so that $\mu$ doesn't depend on volume. Keep $\mu$ between 0 and 2 for stability, and well below 1 for calm.

```python
import numpy as np

def nlms(ref, primary, taps, mu):
    w, buf, err = np.zeros(taps), np.zeros(taps), np.empty(len(primary))
    for n in range(len(primary)):
        buf = np.roll(buf, 1); buf[0] = ref[n]           # newest sample first
        err[n] = primary[n] - w @ buf                    # subtract our best guess
        w += mu * err[n] * buf / (buf @ buf + 1e-9)      # learn from what's left
    return err, w

fs = 8000
rng = np.random.default_rng(4)
t = np.arange(4 * fs) / fs
voice = 0.3 * np.sin(2*np.pi*300*t) * (np.sin(2*np.pi*2*t) > 0)      # stand-in for speech
machine = rng.normal(size=t.size)
room = np.array([0, 0, 0.8, 0.4, -0.3, 0.2, 0.1])                    # unknown to the filter
primary = voice + np.convolve(machine, room)[:t.size]

snr = lambda y: 10 * np.log10(np.mean(voice[-fs:]**2) / np.mean((y - voice)[-fs:]**2))
print(f"before: {snr(primary):.1f} dB")
for mu in (0.5, 0.05, 0.005):
    out, w = nlms(machine, primary, 16, mu)
    print(f"mu {mu:<5}: {snr(out):5.1f} dB in the last second, taps {np.round(w[:7], 2)}")
```
```text
before: -16.2 dB
mu 0.5  :   4.4 dB in the last second, taps [ 0.  -0.   0.8  0.4 -0.3  0.2  0.1]
mu 0.05 :  15.9 dB in the last second, taps [-0.  -0.   0.8  0.4 -0.3  0.2  0.1]
mu 0.005:  28.0 dB in the last second, taps [-0.   0.   0.8  0.4 -0.3  0.2  0.1]
```

It discovered the room. And look at the step size: large $\mu$ learns fast but keeps jittering, because the voice itself looks like error. Small $\mu$ settles closer, if you give it time. That speed-versus-jitter trade is the main thing to tune.

#### Where It Fails
- **The reference must not contain the voice.** If it does, the filter cancels the voice too.
- **The filter must be long enough** to cover the room's delay and echoes.
- **It can only remove what's linearly related** to the reference.

The same loop runs echo cancellation in video calls (the reference is what your speaker plays), the equalizers that let modems cope with bad lines, and, with extra care about delay, noise-canceling headphones.

> **Try It Yourself (8 mins):** (a) Do one NLMS step by hand. Taps $[0, 0]$, inputs $[1, 2]$, primary 5, $\mu = 1$. What are the error and the new taps? If the same inputs come again, what's the new error? (b) In the code, shorten the filter to 4 taps. What happens and why?

### 26. The Analytic Signal: Envelope and Instantaneous Frequency

Look at a bell's sound and you see a fast wiggle inside a slowly fading outline. How do you compute the outline? Taking peaks is fussy. There's an elegant way, and it comes from Section 7's observation that a real sine is two counter-rotating arrows.

#### Throw Half Away
Delete the negative frequencies and double the positive ones. Now a cosine becomes a single arrow, $A\cos\theta \to Ae^{j\theta}$, and at every instant you can read off:

- the arrow's length, which is the **envelope**, and
- how fast it's turning, which is the **instantaneous frequency**.

The result is the **analytic signal**. Its real part is your original and its imaginary part is the **Hilbert transform**, the same signal with every component shifted by a quarter cycle. SciPy's function is called `hilbert`, but watch out: it returns the whole analytic signal, not just the imaginary part.

```python
import numpy as np
from scipy import signal

fs = 8000
t = np.arange(fs) / fs
envelope = np.exp(-3 * t)                                  # a decaying ring...
phase = 2 * np.pi * (600 * t + 50 * t**2)                  # ...gliding from 600 to 700 Hz
z = signal.hilbert(envelope * np.cos(phase))

env = np.abs(z)
freq = np.diff(np.unwrap(np.angle(z))) * fs / (2 * np.pi)
for when in (0.25, 0.5, 0.75):
    i = int(when * fs)
    print(f"t={when}: envelope {env[i]:.4f} (true {envelope[i]:.4f}), "
          f"frequency {freq[i]:.1f} Hz (true {600 + 100*when:.1f})")
```
```text
t=0.25: envelope 0.4724 (true 0.4724), frequency 625.1 Hz (true 625.0)
t=0.5: envelope 0.2231 (true 0.2231), frequency 650.0 Hz (true 650.0)
t=0.75: envelope 0.1054 (true 0.1054), frequency 674.6 Hz (true 675.0)
```

The function `np.unwrap` deserves a mention. Angles come back between −180° and 180°, so a steadily turning arrow appears to jump. Unwrapping removes those jumps before you differentiate.

#### The Fine Print
It works beautifully for **one component at a time**. The "instantaneous frequency" of a chord is a mathematically valid, physically silly number that swings wildly. So **band-pass first, then take the envelope.** It also misbehaves near the ends of a recording, since it's computed with an FFT that assumes repetition, so distrust the edges.

People use this to demodulate radio (Section 34), measure how fast vibrations die out, and find failing bearings. A damaged bearing clicks regularly, and each click makes the metal ring at a high frequency. The spectrum of the *raw* vibration shows the ringing. The spectrum of its *envelope* shows the click rate, which identifies the damaged part.

> **Try It Yourself (8 mins):** (a) What's the analytic signal of $5\sin(\omega n)$, and what's its envelope? (b) Predict the envelope of the sum of two equal tones at 500 and 504 Hz, then check it. What do we call that effect in music? (c) Add noise at RMS 0.1 to the example. Which suffers more, the envelope or the frequency? What would you do first?

## Part 5: The Message in the Hum

### 27. The Mission

Priya looks after instruments at a small water utility. One remote pump station is so old that its controller reports trouble by playing coded tones down a phone line, and a recorder in the control room captures them. This morning there's a new recording. It's eight seconds of roaring hum, hiss and crackle. Somewhere inside is a message. The pump station is an hour's drive away, and she'd like to know whether to bring a wrench or a generator.

*(Everything here is invented: the station, the tone code and the recording. The recording comes from a script, `code/message_make.py`, which keeps a clean copy of every ingredient. That gives us something Priya doesn't have, the truth to check against.)*

#### What She Knows About the Code
There's one laminated page in a binder:

| Item | Value |
| :--- | :--- |
| Sample rate of the recorder | 8,000 Hz |
| Preamble | 200 ms chirp, 700 to 1,600 Hz |
| Tones | Eight: 800, 900, ... 1,500 Hz, standing for the digits 0–7 |
| Tone length | 80 ms (640 samples), 5 ms fades at each end |
| Characters | Two tones each, so $8 \times 8 = 64$ possible characters |
| Ending | One extra character, a **checksum** of all the others |

Sending data as a choice between several tones is called **MFSK** (multiple frequency-shift keying). It's slow and very robust, and radio amateurs still use modern relatives of it for talking around the world on tiny amounts of power.

Notice that 80 ms is a well-chosen number. The FFT bin width for 80 ms is $1/0.08 = 12.5$ Hz, and 100 Hz spacing is exactly 8 bins. Each tone completes a whole number of cycles in its slot, so it lands on the zeros of all the others. Tones like that are called **orthogonal**: apart from the short fades, they don't leak into each other at all.

#### The Plan

```mermaid
flowchart LR
  A["Look"] --> B["Find clicks"]
  B --> C["Fit and subtract hum"]
  C --> D["Band-pass"]
  D --> E["Find the chirp"]
  E --> F["Measure tones"]
  F --> G["Check"]
```

*Figure 15. The processing chain. The order matters, and Section 30 shows why.*

Make the recording and follow along:

```bash
cd code
uv run --no-project --with numpy --with scipy python message_make.py    # writes out/recording.wav
uv run --no-project --with numpy --with scipy python message_clean.py   # the finished chain
```

Before any processing, how bad is it?

```python
import numpy as np
import sp
from message_make import make

d = make()                                       # a dict: the recording and every ingredient
b = d["body"]                                    # where the message really is
level = sp.rms(d["clean"][b])
for part in ("hum", "rumble", "clicks", "hiss"):
    print(f"{part:7s} is {sp.db_amp(sp.rms(d[part]) / level):5.1f} dB relative to the message")
print(f"overall SNR: {sp.snr_db(d['clean'][b], d['recording'][b]):.1f} dB")
```
```text
hum     is  21.1 dB relative to the message
rumble  is  11.1 dB relative to the message
clicks  is   8.4 dB relative to the message
hiss    is   5.3 dB relative to the message
overall SNR: -21.9 dB
```

The hum alone carries over a hundred times the message's power. If you plotted the waveform, you wouldn't see the message at all.

> **Try It Yourself (5 mins):** (a) How long does a message of 37 characters take, including preamble and checksum? (b) If the tones were only 5 Hz apart, how long would each one need to be to stay orthogonal?

### 28. Look Before You Touch

The strongest temptation in signal processing is to start filtering immediately. Resist it. Ten minutes of looking tells you what to filter, and often saves you from destroying the evidence.

Priya makes two pictures: a Welch spectrum of the whole thing and a spectrogram.

![Two spectrograms from 0 to 4 kHz. Before: horizontal hum lines across the lower half and vertical click lines everywhere, with no message visible. After: the hum lines and clicks are gone and a staircase of short tones between 800 and 1,500 Hz is visible, starting with a rising chirp.](figures/fig11_before_after.svg)

*Figure 16. The recording before cleaning (top) and after (bottom). The bottom one is where we're heading.*

In the top picture she can identify three of the villains by shape alone:

- **Horizontal lines, evenly spaced:** steady tones at multiples of one frequency. Mains hum.
- **Vertical lines, floor to ceiling:** something very brief that contains every frequency. Clicks.
- **An even haze everywhere:** broadband hiss, plus a brighter band at the very bottom, which is low rumble.

Numbers back up the picture:

```python
import numpy as np
from scipy import signal
from message_make import FS, make

x = make()["recording"]
f, P = signal.welch(x, FS, nperseg=8000, average="median")    # 1 Hz bins
dB = 10 * np.log10(P)
peaks, _ = signal.find_peaks(dB, prominence=15)
print("lines at", f[peaks][:12].astype(int), "... Hz")
print(f"floor at 3.5 kHz: {np.median(dB[(f > 3300) & (f < 3700)]):.0f} dB per Hz")

robust = np.median(np.abs(x - np.median(x))) / 0.6745
print(f"RMS {x.std():.2f}, robust spread {robust:.2f}, biggest sample {np.abs(x).max():.1f}")
```
```text
lines at [ 60 120 180 240 300 360 420 480 540 600 660 720] ... Hz
floor at 3.5 kHz: -50 dB per Hz
RMS 1.01, robust spread 1.06, biggest sample 10.3
```

Lines at 60 Hz and its multiples: this is a 60 Hz country. The odd multiples are stronger, which hints at a waveform that's symmetric above and below zero, as you'd expect from a magnetic core being pushed hard both ways. The largest sample is several times the typical spread, which is the fingerprint of clicks.

Now the uncomfortable discovery. The message uses 800 to 1,500 Hz, and the hum has lines at 840, 900, 960 and so on up to 1,500. **Three of them, at 900, 1,200 and 1,500 Hz, sit almost exactly on the message's own tones.** A filter that removes those lines may remove the message too. This is why you look first.

> [!TIP]
> **Keep the original file untouched, and write down every step.** Better still, make the whole chain a script. When someone asks "what did you do to this recording?", the script is the answer.

> **Try It Yourself (5 mins):** (a) A colleague in Europe sends a similar recording. Which of the eight tones would its hum (50 Hz and multiples) hit? (b) The code uses `average="median"` to resist clicks. Change it to `"mean"` and compare the floor. Why does it barely matter here? (Count the clicks in each one-second block.)

### 29. Finding the Clicks

Clicks go first, because they contaminate everything after them. One click that's 50 times taller than the message will ring through any filter you apply, spreading its damage over time.

#### Look Where Only Clicks Live
Finding a click by its height in the raw recording is hard, because the hum is nearly as tall. So change the view. Above 2,500 Hz there's no message, hardly any hum, only steady hiss, while a click fills every frequency. High-pass there and clicks stick out like fence posts.

The threshold needs care. The obvious choice, "six standard deviations," has a flaw: the clicks themselves inflate the standard deviation. Use the **median** absolute value instead, which ignores rare giants. For Gaussian noise, dividing it by 0.6745 gives the usual $\sigma$.

```python
import numpy as np
from scipy import signal
from message_make import FS, make

d = make()
x = d["recording"]
hp = signal.firwin(65, 2500, fs=FS, pass_zero=False)
env = np.abs(np.convolve(x, hp, mode="same"))
sigma = np.median(env) / 0.6745
print(f"ordinary std {env.std():.3f}, robust sigma {sigma:.3f}")

bad = env > 6 * sigma
bad = np.convolve(bad, np.ones(25), mode="same") > 0.5        # widen by 12 samples each side
runs = np.sum(np.diff(bad.astype(int)) == 1)
truly = np.abs(d["clicks"]) > 0.3
print(f"{runs} damaged stretches, {bad.mean():.1%} of the recording")
print(f"caught {np.mean(bad[truly]):.1%} of the badly damaged samples")
```
```text
ordinary std 0.136, robust sigma 0.094
58 damaged stretches, 3.3% of the recording
caught 100.0% of the badly damaged samples
```

There were 60 clicks, and a few overlap. The mask covers the samples that matter and costs about 3% of the recording.

#### Mark, Don't Mend (Yet)
What goes in the holes? The textbook answer is to interpolate across the gap. But the gaps are 5 ms long, and the hum swings a long way in 5 ms, so a straight line across would be a new kind of damage.

Priya does something lazier and better. She keeps the **mask**, a list of which samples to distrust, and postpones the decision. The next step fits the hum using good samples only. Once the hum is known, she can subtract it everywhere, including in the holes, and set what remains there to zero. Losing 3% of a tone barely dents its energy.

> [!NOTE]
> **A mask beats a repair whenever later steps can use one.** Repairs invent data. Masks admit you don't have it.

For audio that people will listen to, you do need a repair, since silence in the holes is audible. Good restoration tools predict the missing samples from the sound on both sides.

> **Try It Yourself (8 mins):** (a) Lower the threshold from 6 to 3 sigma. What happens to the fraction masked, and why is that bad? (b) For pure Gaussian noise, about what fraction of samples exceed $3\sigma$ in absolute value? How many in 65,000 samples?

### 30. Taking Out the Hum

There are two ways to remove a steady tone. Everyone reaches for the first. The second is often better.

#### Way 1: Notch Filters
Put a notch (Section 19) at 60 Hz and at each multiple. The dilemma is width. A wide notch at 900 Hz eats part of every "1" in the message. A narrow one rings for a long time, and never quite centers on the hum if the hum isn't at *exactly* 60 Hz.

#### Way 2: Model It and Subtract
The hum isn't a frequency band, it's a specific waveform: a sum of sines at multiples of one frequency $f_0$. So estimate that waveform and take it away. For a given $f_0$, each harmonic is $a\cos + b\sin$, and finding the best $a$'s and $b$'s is ordinary **least squares** *(The "Pro Enough" Guide to Linear Algebra, §24)*. With 25 harmonics that's 50 unknowns and about 63,000 good samples to pin them down.

Only $f_0$ itself is awkward. Mains frequency wanders slightly, and a tiny error matters: being wrong by 0.03 Hz puts the 20th harmonic off by 0.6 Hz, which over 8 seconds is nearly five whole cycles of drift. So search for the $f_0$ that leaves the least behind.

```python
import numpy as np
import sp
from scipy import signal
from message_clean import bandpass, decode, find_clicks, find_hum_frequency, fit_hum
from message_make import FS, make

d = make()
x, b, N = d["recording"], d["body"], len(d["digits"])
bad = find_clicks(x)

def report(name, y):
    y = bandpass(np.where(bad, 0, y))
    wrong = np.sum(decode(y, N)["digits"] != d["digits"])
    print(f"{name:16s} SNR {sp.snr_db(d['clean'][b], y[b]):5.1f} dB, wrong tones: {wrong} of {N}")

for q in (30, 200):
    y = x
    for k in range(1, 26):
        y = signal.lfilter(*signal.iirnotch(60 * k, q, fs=FS), y)
    report(f"notches, Q={q}", y)

f0 = find_hum_frequency(x, ~bad)
hum, _ = fit_hum(x, ~bad, f0)
report("fit and subtract", x - hum)
print(f"f0 = {f0:.3f} Hz; hum reduced by {-sp.db_amp(sp.rms(hum - d['hum']) / sp.rms(d['hum'])):.0f} dB")
```
```text
notches, Q=30    SNR   0.7 dB, wrong tones: 16 of 76
notches, Q=200   SNR  -1.3 dB, wrong tones: 4 of 76
fit and subtract SNR   0.4 dB, wrong tones: 0 of 76
f0 = 60.027 Hz; hum reduced by 34 dB
```

Stare at that for a moment, because it's the most important result in this Part. **The wide notches score the best SNR and lose the message.** SNR averages over everything. The notches scrubbed the band nicely and, along the way, scooped out the tones at 900, 1,200 and 1,500 Hz. Measured as a whole it looks like progress. For the job at hand it's a failure.

The number you optimize has to be the number you care about. Priya cares about tones decoded.

#### Why the Order Matters
What if she'd skipped the click mask and fitted the hum to everything? Least squares hates large errors, so clicks pull hard on the fit. And filtering before de-clicking smears each click over the length of the filter. The general rule: **remove rare, large, brief things first, then steady things, then filter.** Nonlinear repairs come before linear filters.

> **Try It Yourself (8 mins):** (a) Notches at 60 Hz multiples: which digits of the message suffer most, and why does digit 0 (800 Hz) get off lightly? (b) Show the "five whole cycles" claim: how many cycles does a 0.6 Hz error drift in 8.1 seconds? (c) Why does fitting for 8 seconds barely touch the message's own 900 Hz tones? (Think about bin width.)

### 31. Narrowing the Band

What's left is the message, hiss and rumble. The message lives between 700 and 1,600 Hz. Everything else is dead weight, so a band-pass filter is an easy win.

#### Choosing the Filter
Run down Section 18's chart. The recording is a file, not a live stream, so delay is no problem. The tones' timing matters, so she wants equal delay at all frequencies. That's a linear-phase FIR, with its known delay taken out.

Edges go at 650 and 1,650 Hz, leaving 50 Hz of slack so the chirp and the outer tones aren't trimmed. Section 17's formula says about how many taps: rejecting by 50 dB over roughly 130 Hz takes $50/(22 \times 130/8000) \approx 140$. She rounds up to 201, because it's a file and nobody's waiting.

```python
import numpy as np
import sp
from scipy import signal
from message_clean import bandpass, find_clicks, find_hum_frequency, fit_hum
from message_make import FS, make

h = signal.firwin(201, [650, 1650], fs=FS, pass_zero=False)
f, H = signal.freqz(h, worN=[60, 500, 650, 800, 1500, 1650, 1800], fs=FS)
print("gain, dB:", dict(zip(f.astype(int).tolist(), np.round(20 * np.log10(np.abs(H)), 1).tolist())))

d = make()
x, b = d["recording"], d["body"]
bad = find_clicks(x)
y = np.where(bad, 0, x - fit_hum(x, ~bad, find_hum_frequency(x, ~bad))[0])
steps = {"raw": x, "hum and clicks out": y, "band-passed": bandpass(y)}
for name, z in steps.items():
    print(f"{name:19s} SNR {sp.snr_db(d['clean'][b], z[b]):6.1f} dB")
```
```text
gain, dB: {60: -82.9, 500: -61.5, 650: -6.0, 800: -0.0, 1500: -0.0, 1650: -6.0, 1800: -57.2}
raw                 SNR  -21.9 dB
hum and clicks out  SNR  -12.0 dB
band-passed         SNR    0.4 dB
```

From −21.9 dB to about 0 dB: signal and remaining noise are now equally strong. That's an improvement of over 22 dB, more than a hundredfold in power. The predicted gain on the hiss alone is $10\log_{10}(4000/1000) = 6$ dB. The rest of this step's gain comes from the rumble, which was nearly all below the band.

#### Is 0 dB Any Good?
It sounds poor. In a phone call it would be unpleasant. But the noise that's left is spread over 1,000 Hz, and each tone needs only a slot 12.5 Hz wide. The decoder will gain that factor back by listening for 80 ms at one frequency. We don't need the recording to be *nice*. We need the tones to be *distinguishable*, and those are different targets.

This is also where a beginner over-processes. Tempting next steps include a noise gate, a "denoise" plug-in, or a spectral subtraction pass. Each makes the plot prettier and each is nonlinear, with the power to erase a weak tone or invent one. **If the next stage is a well-designed detector, hand it honest noise.**

> **Try It Yourself (8 mins):** (a) How many samples of delay does a 201-tap linear-phase FIR have, and where did it go in the code? (`mode="same"` is the clue.) (b) Tighten the edges to 780 and 1,520 Hz. What happens to SNR? What could go wrong with the preamble?

### 32. Finding the Start and Reading the Tones

Now for the payoff. Two jobs remain: find where the message begins, to within a few samples, and decide which tone fills each 80 ms slot.

#### Where Does It Start?
The binder says every message opens with a known chirp. That's a job for the matched filter of Section 24: correlate with a copy and take the highest peak.

#### Which Tone Is It?
For each slot, measure the power at each of the eight frequencies and pick the largest. We don't need a whole FFT for eight numbers, so this is Goertzel's moment. We don't know the tones' phase either, so we use power, which ignores phase.

```python
import numpy as np
import sp
from message_clean import clean, decode_digits, find_start
from message_make import FS, SYMBOL, TONES, make, preamble

d = make()
y, info = clean(d["recording"])
start, ratio = find_start(y)
print(f"chirp found at sample {start} (truth: {d['start']}), {ratio:.1f}x the next-highest peak")

first = start + len(preamble())
digits, margins = [], []
for s in range(first, first + SYMBOL * len(d["digits"]), SYMBOL):
    p = np.array([sp.goertzel_power(y[s:s + SYMBOL], f, FS) for f in TONES])
    digits.append(int(p.argmax()))
    margins.append(10 * np.log10(np.sort(p)[-1] / np.sort(p)[-2]))

text, ok = decode_digits(digits)
print("digits:", "".join(map(str, digits)))
print("text:  ", text)
print("checksum", "OK" if ok else "BAD", f"| closest call: {min(margins):.1f} dB")
```
```text
chirp found at sample 6693 (truth: 6693), 3.2x the next-highest peak
digits: 2025152000360006011114050445002601142605001720051645002305160400011405304532
text:   PUMP 3 FAILED. VALVE OPEN. SEND ALEX.
checksum OK | closest call: 11.1 dB
```

![A heat map with 76 time slots across and eight tone frequencies up. In each column one cell is much brighter than the rest, and a small open circle marks the true tone. Every circle sits on a bright cell.](figures/fig12_tones.svg)

*Figure 17. What the decoder sees: the power at each tone in each slot. Brighter is stronger, and open circles mark the truth.*

There it is. **PUMP 3 FAILED. VALVE OPEN. SEND ALEX.** Priya phones Alex.

The decoder never needed the recording to be clean. In the closest call of all 76 decisions, the winning tone still had more than ten times the power of the runner-up.

#### How Do You Tell the End?
We cheated slightly by telling the decoder how many tones to expect. In real life you'd keep reading until the winning tone's margin collapses, or put the length in the message. Real protocols do the second.

> **Try It Yourself (8 mins):** (a) Decode the digit pairs `20 25 15 20` by hand: the character list starts with a space, then A to Z, then 0–9. (b) Shift `first` by 320 samples (half a slot). What happens to the text? How far can you shift before errors begin?

### 33. Trust, But Verify: How It Breaks

A demo that works once is an anecdote. Before Priya recommends the script to anyone, she wants to know how much noise it tolerates, whether that's as good as it could be, and what kills it.

#### Compared with Theory
For orthogonal tones in white noise, the error rate has an exact formula, a function of one number: **Es/N0**, the energy of one symbol divided by the noise density. In our units it's $A^2 N/(4\sigma^2)$, with $N = 640$ samples. The script `message_sweep.py` checks a simulated ideal decoder against the formula, then runs the *whole* chain on 20 fresh recordings at each hiss level:

```text
Es/N0   theory  simulated
  4 dB  0.4060  0.4080
  6 dB  0.2355  0.2354
  8 dB  0.0913  0.0894
 10 dB  0.0178  0.0189

full chain, 20 recordings each
 hiss  Es/N0   tone errors  ideal    checksum OK
 0.15  20.1 dB    0.0000    0.0000   20/20
 0.30  14.1 dB    0.0000    0.0000   20/20
 0.40  11.6 dB    0.0099    0.0023   10/20
 0.50   9.6 dB    0.0480    0.0255   2/20
 0.60   8.1 dB    0.1842    0.0879   0/20
```

The theory and the ideal simulation agree, so the detector is right. The full chain is worse than ideal, by roughly 1 to 2 dB. Some of that is the price of masked samples, tone fades and imperfect hum removal. At the noisiest setting, occasionally missing the chirp costs a whole message at once. A gap you can explain is a healthy result. If the chain had *beaten* theory, we'd be hunting for a bug.

Look at how suddenly it fails. At 14 dB it's perfect, at 10 dB it's nearly useless. Digital systems have cliffs, not slopes. Priya's recording (hiss 0.15) has about 8 dB to spare.

#### What Kills It: Drifting Hum
The hum model assumes one frequency for eight seconds. Real mains frequency wanders. Let it drift by a fiftieth of a hertz and watch:

```python
import numpy as np
from message_clean import clean, decode
from message_make import make

for drift in (0.0, 0.02, 0.1, 0.4):
    d = make(drift=drift)
    row = []
    for drifting in (False, True):
        y, _ = clean(d["recording"], drifting)
        r = decode(y, len(d["digits"]))
        row.append(f"{np.sum(r['digits'] != d['digits']):2d} wrong")
    print(f"drift {drift:4.2f} Hz: one fit {row[0]}, one-second fits {row[1]}")
```
```text
drift 0.00 Hz: one fit  0 wrong, one-second fits  0 wrong
drift 0.02 Hz: one fit  7 wrong, one-second fits  0 wrong
drift 0.10 Hz: one fit 50 wrong, one-second fits  0 wrong
drift 0.40 Hz: one fit 53 wrong, one-second fits  0 wrong
```

A drift of 0.02 Hz, far smaller than you'd notice, already breaks the single fit. At the 20th harmonic it becomes 0.4 Hz, and the subtraction goes out of step. The repair is to fit in overlapping one-second blocks and crossfade between them (`fit_hum_drifting`). Shorter blocks follow faster drift but start to eat the message, because a one-second fit can absorb anything within about 1 Hz of a harmonic. Same trade-off, new costume.

#### The One-Paragraph Report
Priya's note to the team says what she did (masked clicks, fitted and subtracted hum, band-passed 650–1,650 Hz, tone detection), what it said, how she knows (the checksum matched, closest call 11 dB), and what she can't promise (a checksum with 64 values passes garbage about once in 64 tries). That's four sentences. It's the difference between "the computer says" and evidence.

> **Try It Yourself (10 mins):** (a) Work out Es/N0 for amplitude 0.12, hiss 0.3 and 640 samples, and confirm the table. (b) If each tone lasted 160 ms instead of 80, how many dB would you gain, and what would it cost? (c) Run `make(n_clicks=300)` through the chain. How does it cope?

## Part 6: Out in the World

### 34. Modulation: Giving a Signal a Ride

Your voice occupies roughly 100 to 8,000 Hz. An antenna for those frequencies would be kilometers long, and everyone in town would be talking over each other. So radio shifts each signal up to its own high-frequency slot and shifts it back at the other end. The high-frequency tone doing the carrying is the **carrier**, and putting information onto it is **modulation**.

#### AM: Change the Size
**Amplitude modulation** multiplies the carrier by the message:

$$
s(t) = \big[1 + m\,x(t)\big]\cos(2\pi f_c t)
$$

Multiplying two cosines gives their sum and difference frequencies. So a 1 kHz tone on a 100 kHz carrier makes lines at 99, 100 and 101 kHz: the carrier and two **sidebands**, mirror images holding the same information. An AM signal is twice as wide as its message.

To receive it, take the envelope (Section 26). That's so easy that a diode and a capacitor can do it. If $m$ is more than 1, the envelope folds over and distorts.

#### FM: Change the Speed
**Frequency modulation** leaves the size alone and lets the message push the frequency up and down:

$$
s(t) = \cos\!\left(2\pi f_c t + 2\pi f_\Delta \int_0^t x(\tau)\,d\tau\right)
$$

$f_\Delta$ is the **deviation**, how far a full-scale message pushes. The width needed is about $2(f_\Delta + f_{\max})$, known as **Carson's rule**. Broadcast FM in the US deviates up to 75 kHz, which is why stations are 200 kHz apart. What does that extra width buy? Noise mostly changes a signal's *size*, and an FM receiver doesn't care about size.

To receive it, measure the instantaneous frequency. Here are both, over the same noisy air:

```python
import numpy as np
from scipy import signal

fs = 200_000
t = np.arange(fs // 10) / fs
msg = np.sin(2*np.pi*400*t) * 0.6 + np.sin(2*np.pi*900*t) * 0.3
rng = np.random.default_rng(8)
fc, dev = 50_000, 12_000

am = (1 + msg) * np.cos(2*np.pi*fc*t)
am *= np.sqrt(0.5 / np.mean(am**2))                          # same power as the FM signal
fm = np.cos(2*np.pi*fc*t + 2*np.pi*dev*np.cumsum(msg)/fs)
audio = signal.butter(6, 2000, fs=fs, output="sos")

def quality(got):
    got = signal.sosfiltfilt(audio, got - got.mean())[2000:-2000]
    ref = msg[2000:-2000]
    got *= (got @ ref) / (got @ got)                         # best-fit volume
    return 10 * np.log10(np.mean(ref**2) / np.mean((got - ref)**2))

for noise in (0.05, 0.3, 1.0):
    n = rng.normal(0, noise, t.size)
    out = []
    for s, half in ((am, 2_500), (fm, 14_000)):              # receiver filter fits each signal
        bp = signal.butter(4, [fc - half, fc + half], "bandpass", fs=fs, output="sos")
        z = signal.hilbert(signal.sosfiltfilt(bp, s + n))
        out.append(quality(np.abs(z) if s is am else np.gradient(np.unwrap(np.angle(z)))))
    print(f"noise {noise:4.2f}: AM {out[0]:5.1f} dB, FM {out[1]:5.1f} dB")
```
```text
noise 0.05: AM  33.2 dB, FM  41.1 dB
noise 0.30: AM  17.3 dB, FM  36.8 dB
noise 1.00: AM   7.6 dB, FM   9.0 dB
```

FM wins clearly while the signal is decent, then collapses when the noise gets strong. That's the **threshold effect**. You've heard it if you've driven out of range of an FM station: fine, fine, crackle, gone. AM just gets steadily worse.

> **Try It Yourself (5 mins):** (a) A 10 kHz-wide message is sent by AM. How wide is the signal? (b) By Carson's rule, how wide is FM with 5 kHz deviation and a 3 kHz message? (c) In the code, set `dev` to 3,000 and `half` to 4,500. What happens to FM's advantage?

### 35. QPSK, and a Software Radio in Outline

Digital radio sends numbers by choosing the carrier's phase, amplitude or frequency from a short menu. Each choice is a **symbol**.

#### I and Q
Any narrow signal around a carrier can be written with two slow signals, $I$ and $Q$:

$$
s(t) = I(t)\cos(2\pi f_c t) - Q(t)\sin(2\pi f_c t)
$$

Combine them as one complex number, $I + jQ$, and you have Section 7's phasor, moving slowly instead of spinning. That's **complex baseband**, and it's how all software radios think. Multiplying by $e^{-j2\pi f_c t}$ and low-pass filtering brings any channel down to zero, ready to work on at a low sample rate. Complex signals have no mirror image, so a tone 5 kHz above the carrier and one 5 kHz below are plainly different.

#### Four Arrows
**QPSK** (quadrature phase-shift keying) uses four phases, 45°, 135°, 225° and 315°. Each symbol carries two bits. Plot received symbols as dots and you get a **constellation**.

![Received QPSK symbols as dots in the I-Q plane. Left: at 12 dB the four clusters are tight and separate. Right: at 4 dB the clusters are broad and some points cross into a neighbor's quadrant, drawn as crosses.](figures/fig13_qpsk.svg)

*Figure 18. The same transmission with less and more noise. Crosses are symbols that landed in the wrong quadrant.*

Neighboring arrows differ by one bit only (**Gray coding**), so the most likely mistake costs one bit, not two. The bit error rate follows a formula, and a simulation agrees:

```python
import numpy as np
from math import erfc, sqrt

rng = np.random.default_rng(0)
bits = rng.integers(0, 2, (500_000, 2))
sym = ((1 - 2*bits[:, 0]) + 1j * (1 - 2*bits[:, 1])) / np.sqrt(2)      # unit energy, Gray coded

for db in (4, 7, 9):                                                  # energy per bit / N0
    n0 = 1 / (2 * 10**(db / 10))
    rx = sym + np.sqrt(n0 / 2) * (rng.normal(size=len(sym)) + 1j * rng.normal(size=len(sym)))
    got = np.stack([rx.real < 0, rx.imag < 0], axis=1)
    print(f"{db} dB: measured {np.mean(got != bits):.2e}, theory {0.5 * erfc(sqrt(10**(db / 10))):.2e}")
```
```text
4 dB: measured 1.26e-02, theory 1.25e-02
7 dB: measured 7.25e-04, theory 7.73e-04
9 dB: measured 3.30e-05, theory 3.36e-05
```

Real receivers have three more chores that this toy skips. They must match the transmitter's exact frequency and phase, or the constellation spins. They must find the middle of each symbol. And they shape pulses, usually with a root-raised-cosine filter at both ends (a matched pair), to limit bandwidth without smearing symbols into each other.

#### A Software-Defined Radio
A **software-defined radio (SDR)** digitizes a chunk of spectrum and leaves the rest to code. The cheap way in is an **RTL-SDR** dongle, a repurposed TV receiver at roughly \$35 to \$50 (check current pricing). Typical models tune from about 24 to 1,766 MHz, deliver 8-bit I/Q samples and handle about 2.5 million samples per second reliably. It only receives. It cannot transmit.

```mermaid
flowchart LR
  A["Antenna"] --> B["Tuner"]
  B --> C["I/Q samples"]
  C --> D["Shift to 0 Hz"]
  D --> E["Low-pass, decimate"]
  E --> F["Angle, differentiate"]
  F --> G["Low-pass, decimate"]
  G --> H["Speaker"]
```

*Figure 19. A software FM receiver. Every block after the tuner is a section of this guide.*

In the US, NOAA Weather Radio is a great first target: continuous, public, and on seven frequencies from 162.400 to 162.550 MHz. For software, **GNU Radio** lets you wire up blocks graphically. The stable series is 3.10, and version 4.0 was at release-candidate stage in late 2026. The free online book *PySDR* does it all in Python.

> [!WARNING]
> **Receive lawfully.** Listening to broadcasts, weather, amateur radio and similar public signals is generally fine in the US. Intercepting cell calls or other private or encrypted communications isn't, and federal law also restricts *divulging* or using certain radio messages you weren't meant to receive. Rules differ by state and by country (some require a license even to listen), so check yours. Transmitting is another matter and usually needs a license: *The "Pro Enough" Guide to Ham Radio & Emergency Communications* shows the way in.

> **Try It Yourself (8 mins):** (a) How many bits per symbol would 16 points carry? What do you give up? (b) QPSK at 1 million symbols per second: what's the bit rate? (c) No radio needed: write the first three blocks after the tuner for the FM signal in Section 34, using `np.exp`, `firwin` and slicing.

### 36. Images Are Signals Too

An image is a signal that varies with position, not time. Two directions, same mathematics. Frequency becomes **spatial frequency**: smooth skies are low, fine fabric is high.

#### 2D Convolution
The impulse response becomes a small grid, the **kernel**. Slide it over the image, multiply and add:

| Kernel | Does | In signal terms |
| :--- | :--- | :--- |
| All $\frac19$ (3×3) | Blur | Low-pass, with ugly side lobes |
| Gaussian | Smooth blur | Low-pass, well behaved |
| $\begin{pmatrix}0&-1&0\\-1&5&-1\\0&-1&0\end{pmatrix}$ | Sharpen | Boosts highs |
| $\begin{pmatrix}-1&0&1\\-2&0&2\\-1&0&1\end{pmatrix}$ (Sobel) | Finds vertical edges | Difference across, smooth along |

The sharpening kernel is worth taking apart. It equals the original plus (original minus its neighbors), so it adds back an exaggerated copy of the detail. The kernel sums to 1, so flat areas keep their brightness. The Sobel kernel sums to 0, so flat areas turn black.

These little kernels are also what a **convolutional neural network** learns. Instead of a person choosing the nine numbers, training does.

#### Separable Means Cheap
A Gaussian blur of size 31×31 needs 961 multiplications per pixel. But a 2D Gaussian is a horizontal one followed by a vertical one, so two passes of 31 do the same job with 62.

```python
import numpy as np
from scipy import ndimage, signal

yy, xx = np.mgrid[0:128, 0:128]
img = np.where((xx - 64)**2 + (yy - 64)**2 < 40**2, 200.0, 50.0)      # a bright disk
rng = np.random.default_rng(0)
noisy = img + rng.normal(0, 20, img.shape)
specks = rng.random(img.shape) < 0.05
noisy[specks] = 255                                                   # 5% white specks

g = np.exp(-np.arange(-4, 5)**2 / (2 * 1.2**2)); g /= g.sum()
two_d = signal.convolve2d(noisy, np.outer(g, g), mode="same", boundary="symm")
passes = ndimage.convolve1d(ndimage.convolve1d(noisy, g, axis=0), g, axis=1)
print("separable matches full 2D:", np.allclose(two_d, passes))

err = lambda a: np.sqrt(np.mean((a - img)**2))
print(f"RMS error: noisy {err(noisy):.1f}, Gaussian {err(passes):.1f}, "
      f"median 3x3 {err(ndimage.median_filter(noisy, 3)):.1f}, "
      f"median then Gaussian {err(ndimage.convolve1d(ndimage.convolve1d(ndimage.median_filter(noisy, 3), g, axis=0), g, axis=1)):.1f}")
```
```text
separable matches full 2D: True
RMS error: noisy 42.9, Gaussian 16.7, median 3x3 10.3, median then Gaussian 11.3
```

Specks are clicks, and the median throws them out. Hiss-like grain is what averaging is for. Spikes first, as Priya did. But notice that smoothing after the median made the error slightly *worse* here, because blurring the disk's sharp edge cost more than the grain it removed. Edges are high frequencies too, so noise reduction always trades grain for sharpness.

#### Aliasing, in Plaid
Shrink a photo of a striped shirt by keeping every fourth pixel and you get swirling false patterns, called **moiré**. It's Section 5 in two dimensions, and the cure is the same: blur first, then discard. Good resizing tools do that. A surprising number of quick scripts don't.

> [!TIP]
> **Blur and resize in linear light if accuracy matters.** Pixel values in ordinary files are gamma-encoded, not proportional to light, so averaging them darkens fine bright detail.

> **Try It Yourself (8 mins):** (a) Apply the sharpen kernel by hand to a pixel of 100 whose four neighbors are all 100, then to one of 100 with neighbors of 80. (b) Is the 3×3 box blur separable? Into what? (c) What does the kernel $[-1, 1]$ do to a row of pixels, and which signal operation is it?

### 37. How a JPEG Works

JPEG, published as a standard in 1992, still carries much of the world's photography. It's a tour of this whole guide in one file format.

#### The Pipeline

```mermaid
flowchart LR
  A["Split brightness and color"] --> B["Shrink the color"]
  B --> C["8×8 blocks"]
  C --> D["DCT"]
  D --> E["Divide and round"]
  E --> F["Pack the zeros"]
```

*Figure 20. JPEG's six moves. Only two of them lose anything on purpose: shrinking the color, and rounding.*

Eyes resolve brightness in more detail than color, so color is usually stored at half resolution. Then each 8×8 block goes through the **discrete cosine transform (DCT)**, published by Nasir Ahmed, T. Natarajan and K. R. Rao in 1974.

#### Why the DCT and Not the FFT?
The DFT assumes a block repeats, so a block that's dark on the left and light on the right has a violent jump at the seam, and jumps splash energy into every frequency. The DCT behaves as if the block were *mirrored* at its edges. No jump, less splash. It also uses real numbers only.

For smooth picture content, nearly all the energy lands in a few low-frequency coefficients. That's **energy compaction**, and it's what makes compression possible. The DCT itself compresses nothing: 64 numbers in, 64 out.

#### The Loss Happens Here
Each coefficient is divided by an entry in a **quantization table** and rounded. The entries are small for low frequencies, where eyes are sensitive, and large for high ones. Most of the high ones round to zero, and long runs of zeros pack beautifully. Let's do it to a block, using the example brightness table printed in the standard's Annex K:

```python
import numpy as np
from scipy.fft import dctn, idctn

Q = np.array([[16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55],
              [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
              [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
              [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]])

y, x = np.mgrid[0:8, 0:8]
smooth = 90 + 8 * x + 5 * y                              # a gentle ramp, like sky
edge = np.where(x + y > 7, 220, 40)                      # a hard diagonal, like text
for name, block in (("smooth", smooth), ("edge", edge)):
    c = dctn(block - 128.0, norm="ortho")
    q = np.round(c / Q)                                  # this line is the lossy part
    back = np.clip(np.round(idctn(q * Q, norm="ortho") + 128), 0, 255)
    print(f"{name:6s}: {np.count_nonzero(q):2d} of 64 survive, "
          f"worst pixel error {np.abs(back - block).max():.0f}, first row {q[0].astype(int).tolist()}")
```
```text
smooth:  5 of 64 survive, worst pixel error 3, first row [4, -13, 0, -1, 0, 0, 0, 0]
edge  : 22 of 64 survive, worst pixel error 30, first row [-5, -37, 0, -3, 0, 0, 0, 0]
```

Five numbers describe the ramp. The hard edge needs many more *and* comes out worse: its missing high frequencies leave ripples around it. That's Gibbs from Section 9, and it's why screenshots with text look dirty as JPEGs. Use PNG for those, which is lossless.

![Three versions of a synthetic test image, a disk, stripes and a ramp: original, moderate compression and heavy compression. The heavy version shows visible 8 by 8 blocks and ripples around the disk.](figures/fig14_jpeg.png)

*Figure 21. The same steps applied to a whole synthetic image, with the table multiplied by 1 and by 8. Heavy rounding exposes the block grid and rings around edges.*

The quality slider in your photo app simply scales that table. And because the loss is rounding, **re-saving a JPEG repeatedly loses a little more** whenever the settings or the block grid differ. Edit from the original.

> **Try It Yourself (8 mins):** (a) A DCT coefficient of −83 meets a table entry of 24. What's stored, what comes back, and how big is the error? (b) An 8×8 block is all the same gray, 148. Which coefficients are nonzero, and what's the DC value? (With the orthonormal DCT it's 8 times the average, after subtracting 128.) (c) A phone sensor makes 12 million pixels at 3 bytes each. How many megabytes is that, and what's the ratio to a 3 MB file?

### 38. Wavelets, and Compression in One Page

#### Wavelets in Outline
The STFT makes you choose one block length for everything. But signals tend to have long-lived low notes and brief high-pitched events. **Wavelets** adapt: long windows for low frequencies, short ones for high.

The simplest was described by Alfred Haar around 1910. Replace each pair of samples with its (scaled) sum and difference. The sums are a half-length, blurrier copy. The differences are the lost detail. Then do it again to the sums:

- Start: $[8, 6, 3, 3]$
- Averages $[7, 3]$, half-differences $[1, 0]$
- Again on $[7, 3]$: average $5$, half-difference $2$
- Result: $[5 \mid 2 \mid 1, 0]$, and you can undo every step.

In filter terms, each stage is a low-pass and a high-pass, both decimated by two: a **filter bank**. The aliasing that decimation causes in one half exactly cancels against the other when you reassemble. In 1988 Ingrid Daubechies published families with smoother shapes, and they're the ones you'll actually use.

The killer application is **denoising**. A clean signal concentrates in a few big wavelet coefficients, while white noise spreads evenly over all of them. So shrink the small ones to zero and transform back:

```python
import numpy as np
import pywt
from scipy import signal

n = 2048
starts = [0, 200, 270, 510, 820, 920, 1330, 1640]               # a machine switching states
levels = [0, 1.2, -0.4, 0.8, -0.8, 1.0, 0.0, 0.6]
clean = np.repeat(levels, np.diff(starts + [n]))
x = clean + np.random.default_rng(6).normal(0, 0.2, n)

c = pywt.wavedec(x, "haar", level=6)
sigma = np.median(np.abs(c[-1])) / 0.6745                       # noise level from finest detail
limit = sigma * np.sqrt(2 * np.log(n))
y = pywt.waverec([c[0]] + [pywt.threshold(d, limit, "hard") for d in c[1:]], "haar")

snr = lambda z: 10 * np.log10(np.mean(clean**2) / np.mean((z - clean)**2))
best = max(snr(signal.sosfiltfilt(signal.butter(2, fc, output="sos"), x))
           for fc in np.geomspace(0.002, 0.3, 60))
print(f"noisy {snr(x):.1f} dB | best low-pass of 60 tried {best:.1f} dB | wavelets {snr(y):.1f} dB")
```
```text
noisy 10.7 dB | best low-pass of 60 tried 17.5 dB | wavelets 25.3 dB
```

It beats even the best low-pass, picked with knowledge of the truth, because it can keep the sharp edges while smoothing the flats. We picked a friendly case, though. Haar wavelets are made of steps and so is this signal. On smooth signals a plain low-pass is just as good. Choose a wavelet that resembles what you're looking for.

The JPEG 2000 image format is built on wavelets, and so is the format the FBI adopted for fingerprint scans, because 8×8 blocks would have broken up the ridges.

#### Compression in Outline
Nearly all media compression is three ideas in a row:

1. **Predict or transform**, so most numbers become small. JPEG uses the DCT. Lossless audio (FLAC) predicts each sample from earlier ones and stores the small errors. Video predicts blocks from the previous frame. MP3, AAC and Opus use an overlapped cousin of the DCT called the **MDCT**, whose blocks blend so there's no visible or audible grid.
2. **Quantize**, spending bits where people notice. This is the only step that must lose anything, and lossless formats skip it. Audio codecs exploit **masking**: a loud tone hides quieter ones near it in frequency, so noise can be tucked underneath.
3. **Entropy code**, giving common values short codes and rare ones long codes. Huffman and arithmetic coding live here, and nothing is lost.

If you remember one thing, make it this: **transforms make data compressible, rounding makes it smaller, entropy coding collects the winnings.**

> **Try It Yourself (8 mins):** (a) Do the Haar steps on $[4, 2, 5, 5]$, then rebuild the original. (b) Which step makes FLAC lossless and MP3 not? (c) In the code, change `"hard"` to `"soft"`. Which does better here?

### 39. Real-Time: Buffers, State and Latency

Everything so far could take its time. Live processing can't. If the next block of audio isn't ready when the converter asks for it, listeners hear a click, called an **underrun** or dropout. In real time, a late answer is a wrong answer.

#### Blocks and the Budget
Audio arrives in blocks of, say, 128 samples. At 48 kHz, that's one every 2.67 ms, and *all* of your work must fit in that time, every time. The average doesn't matter. The worst case does. So the code in an audio callback follows strict rules: no memory allocation, no file access, no waiting for locks, no printing. Anything that might occasionally take a long time will eventually take a long time.

#### Latency Adds Up

| Source | Delay | Example at 48 kHz |
| :--- | :--- | :--- |
| Input block | $B/f_s$ | 128 → 2.7 ms |
| Output block | $B/f_s$ | 128 → 2.7 ms |
| Linear-phase FIR, $N$ taps | $(N-1)/(2f_s)$ | 511 → 5.3 ms |
| FFT processing, block $M$ | about $M/f_s$ | 1,024 → 21.3 ms |
| Converters, drivers | Varies | Often 1–5 ms |

Musicians start to notice somewhere around 10 ms, though it varies with the person and the instrument. For comparison, sound takes about 3 ms to travel one meter, so a guitarist three meters from an amplifier lives with 9 ms already.

#### Remember Where You Were
The most common beginner bug in live filters is treating each block as a fresh start. A filter has memory. Throw it away at each boundary and you make a little glitch, hundreds of times a second. SciPy's `zi` argument carries the memory across:

```python
import numpy as np
from scipy import signal

fs, B = 48_000, 128
x = np.sin(2 * np.pi * 440 * np.arange(fs // 4) / fs)
sos = signal.butter(4, 1000, fs=fs, output="sos")
whole = signal.sosfilt(sos, x)

state = np.zeros((sos.shape[0], 2))
right, wrong = [], []
for i in range(0, len(x), B):
    y, state = signal.sosfilt(sos, x[i:i+B], zi=state)       # keep the memory
    right.append(y)
    wrong.append(signal.sosfilt(sos, x[i:i+B]))              # forget it
print("with state:   ", np.allclose(np.concatenate(right), whole))
print(f"without state: worst error {np.abs(np.concatenate(wrong) - whole).max():.2f} "
      f"on a signal of peak 1, {fs / B:.0f} glitches per second")
```
```text
with state:    True
without state: worst error 1.00 on a signal of peak 1, 375 glitches per second
```

For FIR filters in blocks, the matching trick is **overlap-add** (add each block's leftover tail into the next) or **overlap-save**. Both also let you use the FFT for long filters without wrap-around.

#### Ring Buffers
Between a producer and a consumer that run at different moments sits a **ring buffer**: a fixed array where the write position chases the read position in a circle. Fixed size, no allocation. If the writer laps the reader, you've lost data. If the reader catches the writer, you've run dry. Bigger buffers are safer and slower to respond. That's the whole tuning problem.

Python is fine for designing filters but a poor place to run them live, since its housekeeping can pause at bad moments. The usual path is to design in Python, export the coefficients, and run them in C, C++, Rust or Swift. *The "Pro Enough" Guide to C* and *The "Pro Enough" Guide to Embedded Electronics* cover the landing spots.

#### Smoothing While Tracking
One live filter gets its own guide. If you have a *model* of how something moves plus noisy measurements of it, a **Kalman filter** blends the two optimally and updates with every sample. *The "Pro Enough" Guide to Robotics & Control Systems* builds one from scratch.

> **Try It Yourself (8 mins):** (a) At 44.1 kHz with 256-sample blocks, how long do you have for each block? (b) Add up the latency of 128-sample input and output blocks and a 255-tap linear-phase FIR at 48 kHz. (c) In the code, what would you change if the block size varied from call to call?

### 40. My Spectrum Looks Wrong, Now What?

You plotted a spectrum and it isn't what you expected. Good, that's what plots are for. Don't start changing settings at random. Work through this in order.

#### Step 1: Feed It Something You Know
Replace your data with a synthetic sine: known frequency, known amplitude, same sample rate, same length, same code. If the plot is wrong for *that*, the bug is in your code. If it's right, the surprise is in your data. This one test splits the problem in half, and it takes a minute.

```mermaid
flowchart TD
  A["Spectrum looks wrong"] --> B{"Right for a known sine?"}
  B -- "No" --> C["Fix the code: axis, scaling, window"]
  B -- "Yes" --> D{"Does the peak move when you change the sample rate?"}
  D -- "Yes" --> E["Aliasing: filter before sampling"]
  D -- "No" --> F{"Present with the sensor covered or unplugged?"}
  F -- "Yes" --> G["Hum or electronics noise"]
  F -- "No" --> H["Probably real. Investigate"]
```

*Figure 22. Three questions that settle most arguments with a spectrum.*

#### Step 2: Match the Symptom

| What you see | Likely cause | What to do |
| :--- | :--- | :--- |
| Every frequency off by the same factor | Wrong `fs`, or hertz mixed with fraction-of-Nyquist | Print `fs`. Pass `fs=` to every SciPy call |
| Mirror image in the top half | You plotted a full `fft` of real data | Use `rfft` and `rfftfreq` |
| Huge spike at zero | The signal has an offset (DC) | Subtract the mean first |
| Broad skirts around each peak | Leakage | Window with Hann |
| Peak amplitude is half what you expect | Forgot the factor of 2 for the negative twin | Multiply by $2/N$, or by 2/sum(window) |
| Peak reads up to 36% low (15% with Hann) | The tone falls between bins | Flat-top window, or zero pad |
| Two tones show as one lump | Too little time recorded | Record longer. Zero padding won't help |
| Peaks where nothing should be | Aliasing, clipping harmonics or real interference | Change `fs`: true tones stay put, aliases move |
| Lines at 50/60 Hz and multiples | Mains pickup | Shorten and shield cables, check grounds, then Section 30 |
| Lines at multiples of a strong tone | Clipping or other nonlinearity | Turn the level down and see if they fall faster than the tone |
| Grass that never gets smoother | One long FFT of noise | Welch |
| Noise floor drops when you use longer FFTs | Not a bug, just narrower bins | Plot a density (per Hz) |
| Everything looks flat and featureless | Linear scale, one big peak | Plot in dB |
| Wideband haze that comes and goes | Clicks or dropped samples | Look at the time plot, zoomed in |

#### Step 3: Suspect the Clock
A surprising number of "signal" problems are timestamp problems. Sensor libraries drop samples, operating systems batch them, and wireless links lose packets. The FFT assumes perfectly even spacing. So check: `np.diff(timestamps)` should be nearly constant. If it isn't, interpolate onto an even grid, or use a method meant for uneven sampling, such as the Lomb–Scargle periodogram (`scipy.signal.lombscargle`).

#### When the Filter's the Problem

| Symptom | Likely cause |
| :--- | :--- |
| Output is `nan` or astronomically large | Unstable: use `output="sos"`, and check for `nan` in the input |
| Output is late | Normal filter delay. Shift it, or use `sosfiltfilt` offline |
| A big wobble at the start | Filter starting from zero. Remove the mean, or pass a starting state (`sosfilt_zi`) |
| Ripples around sharp edges | Cutoff too steep. Try Bessel, a lower order or a gentler transition |
| Clicks at a regular rate | Block state thrown away (Section 39) |
| Filter does nothing | Cutoff in the wrong units |

> [!CAUTION]
> **Don't filter until it looks right.** With enough filtering, pure noise shows convincing waves, because narrow-band noise *looks like* a wobbling sine. Before you believe a rhythm that appeared after filtering, run pure random noise through the same steps and compare.

#### The Four Sanity Checks
Before you show anyone a result: (1) does the energy match in both domains (Parseval)? (2) does the axis make sense at one known frequency? (3) does the effect survive a different window or block length? (4) does it vanish when the signal is absent? Four yeses, and you're not just pro enough, you're ahead of a good share of published plots.

> **Try It Yourself (10 mins):** Diagnose these. (a) A 100 Hz test tone shows up at 50 Hz. (b) A fan's spectrum at $f_s = 1{,}000$ Hz has a peak at 380 Hz. At $f_s = 1{,}200$ Hz it has moved to 580 Hz. What's the true frequency, if it's below 1 kHz? (c) A temperature log has one giant spike at 0 Hz and nothing else visible. (d) Run white noise through a 9–11 Hz band-pass filter and plot it. Would you have believed it?

## Appendix A: The "Pro Enough" Signal Processing Cheat Sheet

### Numbers and Formulas

| Quantity | Formula | Note |
| :--- | :--- | :--- |
| Nyquist frequency | $f_s/2$ | Filter *before* sampling |
| Apparent (aliased) frequency | $\lvert f - f_s\,\text{round}(f/f_s)\rvert$ | Section 5 |
| Bin spacing | $f_s/N = 1/T$ | Set by recording length |
| Bins for real data | $N/2 + 1$ | From `rfft` |
| Sine amplitude from an FFT | $2\lvert X[k]\rvert/\sum w[n]$ | $\sum w = N$ with no window |
| RMS of a sine | $A/\sqrt2$ | −3 dB from peak |
| Decibels | $10\log_{10}$ power, $20\log_{10}$ amplitude | Always relative to something |
| Quantization SNR | $6.02B + 1.76$ dB | Full-scale sine |
| Averaging $K$ repeats | $+10\log_{10}K$ dB | Needs alignment |
| Narrowing noise to band $B$ | $+10\log_{10}(f_s/2B)$ dB | White noise |
| Noise in a band | density $\times\sqrt{B}$ | For V/√Hz |
| FIR length | $N \approx A_{\text{stop}} f_s/(22\,\Delta f)$ | $A_{\text{stop}}$ in dB |
| FIR delay (linear phase) | $(N-1)/2$ samples | |
| One-pole smoother | $\alpha = 1 - e^{-2\pi f_c/f_s}$ | $f_c \ll f_s$ |
| Butterworth slope | 6 dB per octave per order | −3 dB at cutoff |
| Notch width | $f_0/Q$ | Narrow means long ringing |
| Matched filter peak SNR | $E/\sigma^2$ | Shape doesn't matter |
| FM bandwidth (Carson) | $2(f_\Delta + f_{\max})$ | |

### Which Tool?

| I want to... | Use | SciPy or NumPy |
| :--- | :--- | :--- |
| See what frequencies are in a recording | Windowed FFT | `np.fft.rfft`, `rfftfreq` |
| Measure a noise level | Welch PSD | `signal.welch` |
| See frequencies change over time | Spectrogram | `signal.ShortTimeFFT` |
| Watch a few known tones | Goertzel | `sp.goertzel_power` in `code/` |
| Low-pass, no fuss | Windowed-sinc FIR | `signal.firwin`, then `np.convolve` |
| Meet a spec with fewest taps | Parks–McClellan | `signal.remez` |
| Filter live, cheaply | Butterworth biquads | `signal.butter(..., output="sos")`, `sosfilt` |
| Filter a file without delay | Zero-phase | `signal.sosfiltfilt` |
| Remove steady hum | Fit and subtract, or notch | `np.linalg.lstsq`, `signal.iirnotch` |
| Remove clicks | Robust threshold, median | `signal.medfilt`, `scipy.ndimage.median_filter` |
| Find a known shape | Matched filter | `signal.correlate` |
| Measure a delay | Cross-correlation | `signal.correlate`, `correlation_lags` |
| Cancel noise with a reference | NLMS | `sp.nlms` in `code/` |
| Get an envelope | Band-pass, then analytic signal | `signal.hilbert` |
| Change sample rate | Polyphase | `signal.resample_poly` |
| Convolve something long | FFT convolution | `signal.fftconvolve`, `oaconvolve` |
| Keep edges, lose noise | Wavelet threshold | `pywt.wavedec`, `threshold`, `waverec` |
| Unevenly spaced samples | Lomb–Scargle | `signal.lombscargle` |

### Windows at a Glance

| Window | Main lobe (bins) | Side lobes | Pick it when |
| :--- | :--- | :--- | :--- |
| None | 2 | −13 dB | The block fits the signal exactly |
| Hann | 4 | −31 dB | You're not sure |
| Hamming | 4 | −43 dB | Designing FIR filters |
| Blackman | 6 | −58 dB | Weak tone near a strong one |
| Flat top | 10 | about −88 dB | Reading amplitudes |

### Fourier Pairs and Habits

| Time | Frequency |
| :--- | :--- |
| Convolve | Multiply |
| Multiply (window) | Smear |
| Delay $k$ samples | Multiply by $e^{-j\omega k}$ |
| Narrow | Wide |
| Sampled | Repeats |
| Real | Mirror symmetric |

Before you trust a plot: known sine in, window on, mean removed, axis in hertz, scale in dB, reference stated.

### Greek Letters and Symbols

| Symbol | Said | Here it means |
| :--- | :--- | :--- |
| $\omega$ | omega | Frequency in radians per sample |
| $\phi$ | phi | Phase |
| $\alpha$ | alpha | Smoothing constant; biquad helper |
| $\mu$ | mu | Step size in LMS |
| $\sigma$ | sigma | Standard deviation, RMS of noise |
| $\tau$ | tau | Delay |
| $\Delta$ | delta | A step or difference |
| $\Sigma$ | capital sigma | Add them all up |
| $j$ | | $\sqrt{-1}$ |
| $*$ | | Convolution between signals; conjugate as a superscript |

## Appendix B: The "Pro Enough" Glossary

### 0–9
- **1/f noise:** see *Pink noise*.

### A
- **AAC (Advanced Audio Coding):** A lossy audio format that uses the MDCT and masking.
- **Adaptive filter:** A filter that adjusts its own coefficients to reduce an error.
- **ADC (Analog-to-Digital Converter):** Measures a voltage at regular moments and outputs numbers.
- **Alias:** A frequency above Nyquist disguised as a lower one.
- **AM (Amplitude Modulation):** Putting a message on a carrier by varying its size.
- **Analytic signal:** A complex signal with no negative frequencies; its length is the envelope.
- **Anti-aliasing filter:** A low-pass filter used before sampling or before lowering the sample rate.
- **Arithmetic coding:** An entropy coder that packs a whole message into one long fraction.
- **Audio EQ Cookbook:** Robert Bristow-Johnson's biquad formulas, hosted by the W3C.
- **Autocorrelation:** A signal correlated with itself; reveals repetition.

### B
- **Band-pass filter:** Keeps a middle range of frequencies.
- **Bandwidth:** The width of the frequency range a signal occupies or a system passes.
- **Bessel filter:** An IIR family with nearly constant delay and a gentle slope.
- **Bilinear transform:** Converts an analog filter design to a digital one.
- **Bin:** One output of a DFT, covering a slot $f_s/N$ wide.
- **Biquad:** A second-order filter section, the building block of IIR filters.
- **Blackman window:** A window with very low side lobes and a wide main lobe.
- **Butterworth filter:** An IIR family with the flattest possible passband.

### C
- **Carrier:** The high-frequency tone that carries a message.
- **Carson's rule:** Estimates FM bandwidth.
- **Causal:** Reacting only to the present and past.
- **Chebyshev filter:** An IIR family that trades ripple for steepness.
- **Checksum:** Extra data computed from a message to detect errors.
- **Chirp:** A tone that sweeps through a range of frequencies.
- **Circular convolution:** Convolution that wraps around, as DFT multiplication does without padding.
- **Clipping:** Flattening of peaks that exceed the available range.
- **Complex baseband:** A radio signal shifted to be centered on 0 Hz, stored as I + jQ.
- **Constellation:** A plot of received symbols in the I–Q plane.
- **Convolution:** Adding up scaled, shifted copies of an impulse response; what LTI systems do.
- **Convolution theorem:** Convolution in time equals multiplication in frequency.
- **Convolutional neural network (CNN):** A network that learns its own filter kernels.
- **Correlation, cross-correlation:** Sliding one signal along another and measuring the match.
- **Cutoff frequency:** Where a filter's gain has dropped by an agreed amount, often 3 dB.

### D
- **DAC (Digital-to-Analog Converter):** Turns numbers into a voltage.
- **dBFS:** Decibels relative to digital full scale.
- **dBm:** Decibels relative to one milliwatt.
- **DC:** The constant part, or average, of a signal; 0 Hz.
- **DCT (Discrete Cosine Transform):** A real-valued relative of the DFT used in JPEG.
- **Decibel (dB):** A logarithmic ratio of powers or amplitudes.
- **Decimation:** Low-pass filtering and then keeping every $M$-th sample.
- **Deviation:** How far an FM signal swings from its carrier frequency.
- **DFT (Discrete Fourier Transform):** $N$ samples in, $N$ frequency bins out.
- **Difference equation:** The recipe that computes a filter's output from inputs and past outputs.
- **Dither:** Small noise added before rounding to prevent distortion.
- **DSP:** Digital signal processing, or a chip built for it.
- **DTFT (Discrete-Time Fourier Transform):** The continuous spectrum of a list of samples.

### E
- **Elliptic (Cauer) filter:** The steepest IIR family, with ripple in both bands.
- **Energy:** The sum of a signal's squared samples.
- **Energy compaction:** Packing most of a signal's energy into few coefficients.
- **ENOB (Effective Number of Bits):** An ADC's real resolution after noise.
- **Entropy coding:** Lossless packing that gives common values short codes.
- **Envelope:** The slowly varying outline of an oscillating signal.
- **Equiripple:** Having error ripples of equal height.
- **Es/N0, Eb/N0:** Energy per symbol, or per bit, divided by noise density.

### F
- **False alarm rate:** How often a detector fires with nothing there.
- **FFT (Fast Fourier Transform):** A fast algorithm for the DFT.
- **Filter:** A system that passes some frequencies and reduces others.
- **Filter bank:** A set of filters splitting a signal into bands.
- **FIR (Finite Impulse Response):** A filter without feedback.
- **Fixed point:** Fractions stored as scaled integers.
- **FLAC (Free Lossless Audio Codec):** A lossless audio format.
- **Flat-top window:** A window for accurate amplitude readings.
- **FM (Frequency Modulation):** Putting a message on a carrier by varying its frequency.
- **Fourier series:** A repeating signal as a sum of harmonics.
- **Fourier transform:** A signal's description by frequency.
- **Fundamental:** The lowest frequency of a repeating signal.

### G
- **Gaussian:** Bell-curve shaped.
- **Gibbs phenomenon:** The roughly 9% overshoot beside a jump when high frequencies are cut off.
- **GNU Radio:** A free toolkit for building software radios from blocks.
- **Goertzel algorithm:** Computes one DFT frequency cheaply.
- **Gray coding:** Labeling neighbors so that they differ by one bit.
- **Group delay:** How late a filter makes a packet of energy, by frequency.

### H
- **Haar wavelet:** The simplest wavelet, built from sums and differences.
- **Hamming window, Hann window:** Two common tapers; Hann is the default for spectra.
- **Harmonic:** A whole-number multiple of a fundamental.
- **Headroom:** Spare range above the signal's peak.
- **High-pass filter:** Keeps high frequencies.
- **Hilbert transform:** Shifts every frequency by a quarter cycle.
- **Huffman coding:** An entropy coder with whole-bit codes.
- **Hum:** Interference at the mains frequency and its multiples.

### I
- **I/Q:** The in-phase and quadrature parts of a radio signal.
- **IIR (Infinite Impulse Response):** A filter with feedback.
- **Impulse response:** What a system outputs when given a single spike.
- **Instantaneous frequency:** How fast the analytic signal is turning.
- **Interpolation:** Raising the sample rate, or estimating between samples.

### J
- **JPEG (Joint Photographic Experts Group):** The committee and its 1992 lossy image format.
- **JPEG 2000:** A later image format based on wavelets.

### K
- **Kalman filter:** Blends a model with noisy measurements, updating as data arrives.
- **Kernel:** A small grid of weights used to filter an image.

### L
- **Latency:** Delay from input to output.
- **Leakage:** A tone's energy spreading over many bins.
- **Least squares:** Choosing parameters that minimize the sum of squared errors.
- **Limit cycle:** Endless small output caused by rounding inside a feedback filter.
- **Linear:** Obeying scaling and addition.
- **Linear phase:** Delaying all frequencies equally.
- **LMS (Least Mean Squares):** A simple rule for updating an adaptive filter; NLMS is the normalized form.
- **Lomb–Scargle periodogram:** A spectrum estimate for unevenly spaced samples.
- **Low-pass filter:** Keeps low frequencies.
- **LTI (Linear Time-Invariant):** Linear, and behaving the same at all times.

### M
- **Main lobe:** The central peak of a window's spectrum.
- **Mask:** A list of which samples to trust.
- **Masking:** A loud sound hiding a quieter one.
- **Matched filter:** Correlation with a known shape; the best linear detector in white noise.
- **matplotlib:** Python's standard plotting library.
- **MDCT (Modified Discrete Cosine Transform):** An overlapping DCT used by audio codecs.
- **Median filter:** Replaces each sample by the middle value of its neighborhood.
- **MFSK (Multiple Frequency-Shift Keying):** Sending data as a choice among several tones.
- **Modulation:** Putting information onto a carrier.
- **Moiré:** Aliasing patterns in images.
- **MP3:** A lossy audio format from the 1990s.

### N
- **NOAA Weather Radio:** Continuous US weather broadcasts near 162 MHz.
- **Noise floor:** The level below which signals disappear in noise.
- **Notch filter:** Removes a narrow range of frequencies.
- **NumPy:** Python's array library.
- **Nyquist frequency:** Half the sample rate.

### O
- **Octave:** A doubling of frequency.
- **Opus:** An open, low-delay audio codec.
- **Order:** The number of delays a filter uses; higher means steeper.
- **Orthogonal:** Not leaking into each other; their product averages to zero.
- **Overlap-add, overlap-save:** Ways to filter long signals in blocks with FFTs.
- **Oversampling:** Sampling faster than strictly needed.

### P
- **Parks–McClellan:** An algorithm that designs equiripple FIR filters.
- **Parseval's theorem:** Energy is equal in time and frequency.
- **Passband:** The range a filter should let through.
- **Periodogram:** A power spectrum from one FFT.
- **Phase:** Where in its cycle a sinusoid is.
- **Phasor:** A complex number storing a sinusoid's size and phase.
- **Pink noise:** Noise that is stronger at low frequencies.
- **PNG (Portable Network Graphics):** A lossless image format.
- **Pole:** A value of $z$ where a transfer function blows up.
- **Polyphase filter:** An efficient arrangement for changing sample rates.
- **Power:** Average squared value of a signal.
- **Prewarping:** Adjusting a cutoff before the bilinear transform bends it.
- **PSD (Power Spectral Density):** Noise power per hertz.
- **PySDR:** A free online textbook on software radio with Python.
- **PyWavelets:** Python's wavelet library.

### Q
- **Q (quality factor):** How narrow a resonance or notch is.
- **Q14, Q15:** Fixed-point formats with 14 or 15 fractional bits.
- **QPSK (Quadrature Phase-Shift Keying):** Digital modulation with four phases.
- **Quantization:** Rounding values to a limited set of levels.

### R
- **Radix-2:** An FFT that splits in halves.
- **Reconstruction:** Rebuilding a continuous signal from samples.
- **Remez exchange:** The search method inside Parks–McClellan.
- **Resolution:** The smallest frequency difference you can separate.
- **Ring buffer:** A fixed array used in a circle to pass data between producer and consumer.
- **Ringing:** Oscillation that continues after an event.
- **RMS (Root Mean Square):** The effective level of a signal.
- **Root-raised-cosine:** A pulse shape used as a matched pair in digital radio.
- **RTL-SDR:** A cheap USB dongle used as a receive-only software radio.

### S
- **Sample rate ($f_s$):** Samples per second.
- **Sampling theorem:** Samples taken faster than twice the highest frequency capture a signal completely.
- **Saturating arithmetic:** Clipping on overflow, not wrapping around.
- **Scalloping loss:** The low amplitude reading of a tone that falls between bins.
- **SciPy:** Python's scientific library; `scipy.signal` is its signal toolbox.
- **SDR (Software-Defined Radio):** A radio whose processing is mostly code.
- **Second-order sections (SOS):** A filter stored as a chain of biquads.
- **Separable:** Able to be split into a row pass and a column pass.
- **Side lobe:** A smaller peak beside the main lobe.
- **Sideband:** A copy of the message beside the carrier.
- **Sinc:** $\sin(\pi x)/(\pi x)$, the ideal reconstruction pulse.
- **SNR (Signal-to-Noise Ratio):** Signal power over noise power.
- **Sobel kernel:** Finds edges in images.
- **Spectrogram:** A picture of frequency content over time.
- **Spectrum:** A signal's content by frequency.
- **Stable:** Producing bounded output from any bounded input.
- **STFT (Short-Time Fourier Transform):** FFTs of short overlapping blocks.
- **Stopband:** The range a filter should remove.
- **Symbol:** One choice from the menu in digital modulation.

### T
- **Taps:** The coefficients of an FIR filter.
- **Threshold effect:** FM's sudden collapse as noise rises.
- **Time-invariant:** Behaving the same whenever you use it.
- **TPDF (Triangular Probability Density Function) dither:** Dither made from two uniform random numbers.
- **Transfer function:** A filter written as a fraction in $z$.
- **Transition band:** The gap between passband and stopband.
- **Twiddle factor:** The phasor used to combine halves in an FFT.

### U
- **Uncertainty principle:** Fine detail in time costs detail in frequency.
- **Underrun:** An audio buffer running dry, heard as a click.
- **Unit circle:** The points $\lvert z\rvert = 1$, where frequency response lives.
- **Unwrap:** Removing artificial 360° jumps from phase.
- **uv:** A fast Python package and project manager.

### W
- **WAV:** A simple uncompressed audio file format.
- **Wavelet:** A short wiggle used to analyze signals at many scales.
- **Welch's method:** Averaging spectra of overlapping blocks.
- **White noise:** Noise with a flat spectrum.
- **Whitening:** Filtering noise until its spectrum is flat.
- **Wiener–Khinchin theorem:** The power spectrum is the Fourier transform of the autocorrelation.
- **Window:** A taper applied to a block before an FFT.

### Z
- **z-transform:** Turns delays into powers of $z^{-1}$.
- **Zero:** A value of $z$ where a transfer function is zero.
- **Zero padding:** Adding zeros to get more closely spaced bins.
- **Zero-phase:** Causing no delay at any frequency, as forward–backward filtering does.

## Appendix C: Where to Learn More

### Free Online

- ***The Scientist and Engineer's Guide to Digital Signal Processing*, Steven W. Smith** (dspguide.com). Friendly, practical, almost no calculus. The best second stop after this guide.
- ***Think DSP*, Allen B. Downey** (greenteapress.com). Learn by coding in Python. Free to read, and a second edition is in progress.
- ***PySDR*, Marc Lichtman** (pysdr.org). Software radio and digital communications in Python, with excellent animations.
- ***Discrete-Time Signal Processing*, Alan V. Oppenheim and Ronald W. Schafer.** The standard university text. MIT OpenCourseWare offers the third edition free, alongside Oppenheim's lectures. This is where the proofs live.
- **Julius O. Smith III's online books** (ccrma.stanford.edu/~jos). Deep, musical and thorough on filters and spectra.
- **SciPy's signal processing tutorial** (docs.scipy.org). Short, current, and matches the functions you'll use.
- **Audio EQ Cookbook** (w3.org/TR/audio-eq-cookbook). Every standard biquad formula on one page.

### Books Worth Owning

- ***Understanding Digital Signal Processing*, Richard G. Lyons.** Patient explanations and a treasury of practical tricks. If you buy one book, buy this one.
- ***The Fourier Transform and Its Applications*, Ronald N. Bracewell.** Builds real intuition for transform pairs.
- ***Adaptive Filter Theory*, Simon Haykin.** The reference for Section 25's subject.
- ***A Wavelet Tour of Signal Processing*, Stéphane Mallat.** For when Section 38 wasn't enough. Mathematical.

### Watch, Ask and Practice

- **3Blue1Brown** (YouTube). The videos on the Fourier transform and convolution are the best pictures of either.
- **Signal Processing Stack Exchange** (dsp.stackexchange.com). Good questions get expert answers.
- **DSPRelated.com.** Articles and a long-running forum by practicing engineers.
- **GNU Radio's tutorials** (wiki.gnuradio.org). Many work without any hardware.
- **Audacity** (audacityteam.org). A free audio editor with a spectrogram view, handy for looking at your own recordings.

### Sibling Guides

- *The "Pro Enough" Guide to Trigonometry* and *The "Pro Enough" Guide to Calculus* for the foundations.
- *The "Pro Enough" Guide to Linear Algebra* for least squares and orthogonality.
- *The "Pro Enough" Guide to Building Lasers, Sonar & Sensing Devices* to put real signals into your code.
- *The "Pro Enough" Guide to Recording, Mixing & Spatial Audio* for the musical side of filters.
- *The "Pro Enough" Guide to Robotics & Control Systems* for Kalman filters and feedback.
- *The "Pro Enough" Guide to Machine Learning Fundamentals* for what to do once you have good features.

## Appendix D: Answers to the Try It Yourself Problems

**§1.** Open-ended. Examples: room temperature (time, minutes), touchscreen voltage (position and time, milliseconds), light from an LED bulb (time, often flickering at twice the mains frequency or far faster).

**§2.** 100 samples at 18.18 per cycle is 5.5 cycles.

**§3.** (a) 34 = 40 − 6, so $100/2 = 50$ (exactly 50.1). (b) Powers add: $\sqrt{0.01 + 0.01} = 0.141$, up 3 dB, not 6. (c) You should get about 0.141.

**§4.** (a) LTI. (b) Time-invariant, not linear. (c) Linear, not time-invariant: delaying the input by one sample picks out different samples. (d) LTI.

**§5.** 25 kHz appears at 23 kHz, 47 kHz at 1 kHz, 100 kHz at 4 kHz. The wheel is $23 - 24 = -1$: it seems to turn *backward* once per second.

**§6.** (a) $3.3/1024 = 3.2$ mV; about 62 dB. (b) Plain rounding gives pure silence, because the tone never reaches half a step. Dithered, it reads 0.400.

**§7.** (a) $3 - 4j$ has length 5 and angle −53.1°, so $5\cos(\omega n - 53.1°)$. (b) $H = 1 - e^{-j\omega}$, with gain $2\sin(\omega/2)$: 0 at zero frequency, 2 at Nyquist. A (crude) high-pass, or differentiator.

**§8.** (a) $[1, 2, 3, 2, 1]$, a triangle. (b) Delays by two samples. (c) $h[0] = 1$, $h[400] = 0.5$, zero elsewhere; 50 ms.

**§9.** (a) 250, 750, 1,250 and 1,750 Hz. The 750 Hz one is $20\log_{10}(1/3) = -9.5$ dB. (b) It's nearly symmetric: the negative half looks like the positive half flipped.

**§10.** (a) DFT. (b) Fourier series. (c) DTFT, evaluated at many points. (d) Fourier transform.

**§11.** (a) $[0, 2, 0, 2]$: a cosine of amplitude 1 at a quarter of the sample rate. (b) 11.72 Hz; bin 85, at 996 Hz. (c) $(5-8) \times 100 = -300$ Hz.

**§12.** (a) $32{,}768 \times 16 = 524{,}288$, which is 8,192 times fewer than $N^2$. (b) $E = [4, -2]$, $O = [6, -2]$. $X[0] = 10$, $X[2] = -2$, $X[1] = -2 + (-j)(-2) = -2+2j$, $X[3] = -2-2j$. Yes.

**§13.** (a) About $2/2 = 1$ second. (b) Any multiple of 20 samples (one 50 Hz cycle), such as 1,000. (c) None of them clearly. At 3.5 bins away, the weak tone is inside the strong one's main lobe or on its steepest slope. Record for longer.

**§14.** (a) 640 samples, 40 ms. (b) Shorter, and you lose frequency detail. (c) $8000/2048 = 3.9$ Hz.

**§15.** (a) $r[0] = 6$, $r[1] = 4$, $r[2] = 1$. (b) $0.2/343 \times 48{,}000 = 28$ samples. A result of 60 is physically impossible for direct sound: suspect an echo, a repeating signal, or a bug.

**§16.** (a) $0.8 \pm 0.4j$, radius 0.894, so stable. The angle is 26.6°, which is 590 Hz. (b) At $j$, $-1$ and $-j$: it silences $f_s/4$ and $f_s/2$.

**§17.** (a) $60/(22 \times 100/48000) \approx 1{,}309$. (b) With equal weights, `remez` reaches only about −52 dB at 1,309 taps and needs roughly 1,600 for −60 dB. The estimate was about 20% low, a decent starting point. (c) The tap count depends on $\Delta f/f_s$, so a lower rate needs fewer taps.

**§18.** (a) $-10\log_{10}(1 + 2^8) = -24.1$ dB. (b) $1 - e^{-2\pi \times 0.02} = 0.118$. (c) Yes: small ripples in the passband, larger bounces in the stopband.

**§19.** (a) $Q = 50$. (b) 9,830. (c) 69% of it. Ten times narrower means ten times slower to respond.

**§20.** (a) $50/500 = 100$ ms, and the code's peak moved from 1.000 to 1.100 s. (b) `filtfilt` isn't causal, so the response leaked backward in time. Repeat the timing with a forward-only filter.

**§21.** (a) 10 gives 320 Hz with Nyquist at 160 Hz. The stopband should begin by 160 Hz, or by 220 Hz if you can tolerate aliases above 100 Hz. (b) Up 3, down 2. (c) 48 million per second. At 8 kHz: about 167 taps × 8,000 = 1.3 million, 36 times fewer.

**§22.** (a) $10\log_{10}(4000/200) = 13$ dB. (b) 20 dB of gain needs 100. (c) 60 is a multiple of 10, so the hum has the same phase in every trial and adds up just like the signal. Use a rate that doesn't divide evenly into 60, or jitter the trigger times.

**§23.** (a) $5 \times \sqrt{400} = 100$ µV. (b) $1/1000 = 0.001$ per Hz. (c) Scatter was about 4% at 256, 8% at 1,024 and 24% at 8,192.

**§24.** (a) $E = 25$, so 25, or 14 dB. The peak is 5σ. (b) Worse: energy is $2 \times \frac14 = \frac12$, down 3 dB.

**§25.** (a) The guess is 0, so the error is 5. The power is $1 + 4 = 5$, so the taps become $[1, 2]$. The new error is $5 - (1 + 4) = 0$. (b) Taps 4–6 of the room can't be represented, so the output SNR gets stuck near −8 dB.

**§26.** (a) $5e^{j(\omega n - \pi/2)}$; the envelope is 5. (b) $2\lvert\cos(2\pi \cdot 2t)\rvert$: it pulses 4 times a second. Beats. (c) The frequency, by a mile: its error was about 1,000 Hz RMS in our run, while the envelope's was 0.09. Band-pass first.

**§27.** (a) $0.2 + (38 \times 2) \times 0.08 = 6.28$ s. (b) $1/5 = 0.2$ s, or 200 ms.

**§28.** (a) All eight. Every multiple of 100 is a multiple of 50. (b) The two agree within about 0.2 dB. With 60 clicks in 8 seconds, *every* one-second block contains several, so the median block is as contaminated as the average one. A median only helps when fewer than half the blocks are bad.

**§29.** (a) The mask grows from 3.3% to 7.5%, mostly healthy samples flagged by chance. (b) 0.27%, or about 175 samples.

**§30.** (a) Digits 1, 4 and 7. The nearest line to 800 Hz is 40 Hz away. (b) $0.6 \times 8.1 = 4.9$. (c) An 8-second fit can only absorb a slice about 1/8 Hz wide, while an 80 ms tone is spread over about 12.5 Hz, so about 1% of its energy is at risk.

**§31.** (a) 100. `mode="same"` trims 100 samples from the start, which removes the delay. (b) In our run SNR rose to 1.6 dB and the message still decoded, but the chirp loses its ends (it spans 700–1,600 Hz), so its peak stood out less: 2.9 times the next-highest, down from 3.2.

**§32.** (a) $2\times8+0 = 16$ is P, 21 is U, 13 is M, 16 is P. (b) Half a slot off gives garbage (33 wrong tones in our run). It survived shifts up to 200 samples and began failing at 240.

**§33.** (a) $0.0144 \times 640/(4 \times 0.09) = 25.6$, or 14.1 dB. (b) 3 dB, at half the message speed. (c) About 15% of samples get masked and it still decodes perfectly in the runs we tried. A masked sample costs energy, not information.

**§34.** (a) 20 kHz. (b) $2(5 + 3) = 16$ kHz. (c) Its lead shrinks at low noise (from about 20 dB to 10 at noise 0.3), but it no longer collapses at noise 1.0, because the narrower receiver filter lets in less noise. Wide FM buys quality when the signal is strong. Narrow FM buys range.

**§35.** (a) 4 bits. The points are closer together, so you need a better SNR. (b) 2 million bits per second. (c) `z = x * np.exp(-2j*np.pi*fc*t)`, then `z = np.convolve(z, signal.firwin(101, 14_000, fs=fs), mode="same")`, then `z = z[::5]`.

**§36.** (a) $500 - 400 = 100$, unchanged; $500 - 320 = 180$, exaggerated. (b) Yes: a row $[\frac13, \frac13, \frac13]$ and the same as a column. (c) It gives the difference between neighbors, a crude derivative (high-pass).

**§37.** (a) $-83/24 = -3.46$, stored as −3, returns −72, an error of 11. (b) Only DC: $(148 - 128) \times 8 = 160$. (c) 36 MB, 12 to 1.

**§38.** (a) Averages $[3, 5]$, half-differences $[1, 0]$; then average 4, half-difference −1: $[4 \mid -1 \mid 1, 0]$. Back: $4 + (-1) = 3$, $4 - (-1) = 5$, then $3 \pm 1$ and $5 \pm 0$. (b) Quantization. (c) `hard`, clearly: 25.3 dB against 17.2. Soft thresholding shrinks the big coefficients too, which eats into the steps.

**§39.** (a) 5.8 ms. (b) $2.67 + 2.67 + 2.65 = 8.0$ ms. (c) Nothing, as long as the state is carried along.

**§40.** (a) The frequency axis was built with half the true sample rate. (b) 620 Hz: it aliases to $1000 - 620 = 380$ and $1200 - 620 = 580$. (c) The average temperature dominates. Subtract the mean and plot in dB. (d) It looks like a convincing 10 Hz rhythm whose strength comes and goes. That's exactly what narrow-band noise looks like.
