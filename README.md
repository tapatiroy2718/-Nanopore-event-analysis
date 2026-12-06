# Nanopore Event Detection & Segmentation from Noisy Ionic-Current Signals

**Question:** How reliably can single-molecule events be found in noisy nanopore current
signals, which events does noise hide, and do the conclusions hold on real data?

- **Part 1 — synthetic translocation events with ground truth:** detect, describe and classify
  two molecule types; stress-test against noise.
- **Part 2 — real nanopore DNA reads:** segment raw MinION signal into steps, compare with the
  expected translocation speed, and use a matched-noise simulation to explain what is missed.

---

## Background

A voltage across a membrane drives ions through a nanometre-scale pore, giving a steady
*open-pore current*. A molecule in the pore partly blocks ion flow, so the current drops:

| Signal property | Physical meaning |
|---|---|
| **Blockade depth** (pA drop) | size / volume / charge of what is inside the pore |
| **Dwell time** (ms) | molecule length, pore–molecule interaction, motor-protein speed |

In DNA sequencing, a motor protein ratchets the strand through the pore one base at a time,
so a read is a staircase of current levels (a "squiggle"); each level reflects the few bases
(k-mer) inside the pore.

## Pipeline

```
Part 1:  simulate.py → preprocess.py → detect.py → features.py → classify.py   (run_all.py)
Part 2:  load_real.py → PELT segmentation (detect.pelt_chunked) → statistics,
         noise spectrum → matched-noise synthetic validation                   (part2_real_data.py)
```

| Step | Method |
|---|---|
| Filtering | 4th-order Butterworth low-pass, 10 kHz, zero-phase |
| Baseline | blockwise median (robust to events) |
| Noise level | MAD of the signal (Part 1); MAD of first differences / √2 for step signals (Part 2) |
| Event detection | threshold with hysteresis: start < baseline − 5σ, end > baseline − 1σ |
| Step detection | PELT changepoints (`ruptures`, L2 cost, penalty = 3σ² ln n, every sample a candidate) |
| Classification | Gaussian mixture (unsupervised); random forest, stratified 5-fold CV |

---

## Part 1 results — synthetic events

Two molecule types: A (shallow ~20 pA, ~0.3 ms) and B (deep ~45 pA, ~1.5 ms),
100 kHz sampling, white + 1/f noise + drift.

At 4 pA raw noise: 362/362 events detected, 0 false positives; GMM and random forest both
separate the populations perfectly (well-separated by design).

Noise stress test (mean of 3 seeds):

| raw noise SD (pA) | recall A (shallow) | recall B (deep) | precision |
|---|---|---|---|
| 2  | 1.00 | 1.00 | 1.00 |
| 8  | 0.97 | 1.00 | 1.00 |
| 10 | 0.81 | 1.00 | 1.00 |
| 12 | 0.50 | 1.00 | 1.00 |
| 18 | 0.09 | 1.00 | 1.00 |

**Finding:** shallow events disappear first, so at high noise the measured population ratio is
biased. Classification accuracy stays high only because the surviving events are almost all
type B — accuracy alone hides the problem.

## Part 2 results — real nanopore DNA reads

**Data:** 8 raw reads (genomic DNA, MinION, R9.4.1 flow cell, SQK-LSK109, 4 kHz), from Oxford
Nanopore's public `ont_fast5_api` test data (MPL-2.0; see `data/real_reads/README.md`).
The first 0.5 s (leader) is excluded and up to 8 s per read analysed.

| Measurement (mean of 8 reads) | Value |
|---|---|
| Open-pore current before the read | 173–217 pA |
| Current while DNA is in the pore | 53–78 pA → **~35 % residual current** |
| Step noise SD | 1.8 pA (range 1.5–2.6) |
| Steps found by PELT | **288 /s** (range 218–331) |
| Expected for this chemistry | ~450 bases/s → **~64 % of steps found** |

**Why are a third of the steps missing?** Real data has no ground truth, so I built a synthetic
squiggle with the *same* sampling rate (4 kHz), noise (1.72 pA), speed (450 steps/s,
exponential dwell times) and step levels drawn from the real reads, then segmented it the same way:

| penalty multiplier | recall | precision | found / true |
|---|---|---|---|
| 0.5 | 0.83 | 0.92 | 0.91 |
| 1   | 0.79 | 0.99 | 0.80 |
| **3 (used)** | **0.70** | **1.00** | **0.70** |
| 10  | 0.55 | 1.00 | 0.55 |

- The simulation predicts ~70 % of steps found; the real reads give ~64 %. The method's
  limits largely explain the gap from 450 /s.
- Missed steps are the **small** ones (recall 24–28 % for steps < 2σ, 83 % for > 10σ)
  and the **short** ones (50 % when a neighbouring step lasts 1 sample, 91 % for ≥ 15).
- Real data is a little worse than the simulation, as expected: neighbouring k-mers share most
  of their bases, so real consecutive levels are more similar than the random levels used here,
  and the instrument noise is band-limited (residual spectrum rolls off above ~800 Hz), not white.
- Same lesson as Part 1, now on real data: **small, short signals are systematically lost first.**

## Debugging note

Early Part 2 runs found step durations only at multiples of 5 samples. Cause: `ruptures`
PELT checks only every 5th sample by default (`jump=5`). At 4 kHz that is 1.25 ms — about half a
base — so step boundaries were misplaced and recall/precision were underestimated
(precision 0.86 → 1.00 after the fix). Setting `jump=1` was exact but too slow on long reads,
so `detect.pelt_chunked` segments overlapping 1000-sample windows instead.

## Figures (`results/figures/`)

| File | Shows |
|---|---|
| `01_trace_with_events.png` | synthetic trace with detected events |
| `02_event_changepoints.png` | one event split into levels by PELT |
| `03_dwell_vs_depth.png` | dwell vs depth scatter, truth vs GMM |
| `04_confusion_matrix.png` | random forest classification |
| `05_noise_stress_test.png` | recall/precision vs noise (Part 1 key result) |
| `06_real_read_overview.png` | real read vs open-pore current; 100 ms zoom with step fit |
| `07_real_segment_stats.png` | real step durations, levels, steps per second |
| `08_real_noise_psd.png` | spectrum of the residual after removing steps |
| `09_matched_noise_validation.png` | penalty trade-off; recall vs step height and dwell (Part 2 key result) |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
bash run_all.sh            # ~5 min; or run the two python scripts in src/ directly
```

## Limitations

- Part 1 is fully synthetic; event shapes and noise are simplified.
- Part 2 uses only 8 reads from one 2018 run; "450 bases/s" is the nominal speed, and the real
  speed varies within and between reads.
- The validation squiggle uses independent random levels, Gaussian white noise and exponential
  dwell times — all simplifications of real k-mer levels, instrument noise and motor kinetics.
- No basecalling or reference alignment, so individual real steps cannot be checked.

## Next steps

- [ ] Use real consecutive-level statistics (from a k-mer pore model) in the synthetic squiggle.
- [ ] Generate band-limited noise matching the measured spectrum.
- [ ] Compare PELT with other segmenters (binary segmentation, t-test event detection, HMM).
- [ ] Align segments to a reference with a pore model to measure real-data accuracy directly.
