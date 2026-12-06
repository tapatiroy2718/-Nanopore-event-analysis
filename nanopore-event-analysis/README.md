# Nanopore Event Detection & Classification from Noisy Ionic-Current Signals

**Question:** Can translocation events be detected reliably in a noisy nanopore current trace,
and can two molecule types be told apart from their event features? How does performance
degrade as noise increases?

Part 1 (this repo, done): synthetic traces with known ground truth.
Part 2 (to do): apply the same pipeline to real raw nanopore signal (see bottom).

---

## 1. Background

A voltage across a membrane drives ions through a nanometre-scale pore, giving a steady
*open-pore current* (~100 pA here). A molecule entering the pore partly blocks ion flow:

| Event property | Physical meaning |
|---|---|
| **Blockade depth** (pA drop) | molecule size / volume / charge inside the pore |
| **Dwell time** (ms) | molecule length, pore–molecule interaction, voltage |

Real recordings contain white (thermal/shot) noise, 1/f noise and slow baseline drift.
Separating true events from noise is the core analysis problem in nanopore experiments.

## 2. Pipeline

```
simulate.py  →  preprocess.py  →  detect.py  →  features.py  →  classify.py
 (trace +        (low-pass,        (threshold +    (depth, dwell,    (GMM clusters,
  ground truth)   baseline, σ)      hysteresis,     noise, levels)    random forest,
                                    changepoints)                     5-fold CV)
```

1. **Simulate** — 100 kHz trace, two molecule types: A (shallow ~20 pA, short ~0.3 ms) and
   B (deep ~45 pA, longer ~1.5 ms). Poisson arrivals, log-normal dwell times,
   white + 1/f noise + drift. Ground truth is kept.
2. **Preprocess** — 4th-order Butterworth low-pass at 10 kHz (zero-phase), blockwise-median
   baseline (robust to events), noise σ from the MAD.
3. **Detect** — event starts when current < baseline − 5σ, ends when it recovers above
   baseline − 1σ (hysteresis prevents one event being split by noise). Detected events are
   matched to ground truth by overlap → precision / recall.
4. **Features** — depth, relative blockade, log dwell, in-event SD, minimum, number of
   sub-levels (PELT changepoint detection via `ruptures`).
5. **Classify** — unsupervised Gaussian Mixture Model on (depth, log dwell); supervised
   random forest with stratified 5-fold cross-validation.
6. **Stress test** — repeat at increasing noise levels (3 random seeds each).

## 3. Results (default settings)

At 4 pA raw noise: 362/362 events detected, 0 false positives; GMM and random forest
both separate the populations perfectly (these default populations are well separated —
see "Next steps").

Noise stress test (mean of 3 seeds):

| raw noise SD (pA) | filtered σ | recall A (shallow) | recall B (deep) | precision |
|---|---|---|---|---|
| 2  | 1.2 | 1.00 | 1.00 | 1.00 |
| 8  | 3.6 | 0.97 | 1.00 | 1.00 |
| 10 | 4.5 | 0.81 | 1.00 | 1.00 |
| 12 | 5.4 | 0.50 | 1.00 | 1.00 |
| 18 | 8.0 | 0.09 | 1.00 | 1.00 |

**Key finding:** shallow events are lost first. Once the 5σ threshold approaches the
type-A blockade depth (~20 pA), type-A recall collapses while type-B stays perfect.
This *detection bias* means the measured population ratio becomes wrong at high noise —
a real concern when interpreting experimental event statistics.
(Classification accuracy stays high at high noise only because almost all surviving events
are type B — accuracy alone is misleading here.)

Figures in `results/figures/`:
`01_trace_with_events.png`, `02_event_changepoints.png`, `03_dwell_vs_depth.png`,
`04_confusion_matrix.png`, `05_noise_stress_test.png`.

## 4. Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash run_all.sh            # ~30 s; writes results/ and figures
```

## 5. Limitations

- Synthetic data: noise model and event shapes are simplified (no filter-limited
  rise times from the amplifier, no collisions/overlapping events, no multi-level events).
- Fixed 5σ threshold; not optimised per noise level.
- Two well-separated populations make classification easy by design.

## 6. Next steps

- [ ] Make the populations overlap (e.g. A depth 30 pA, B depth 38 pA) and see where GMM fails.
- [ ] Add multi-level events (e.g. a molecule with two domains) and use `n_levels`.
- [ ] Compare thresholds (3σ, 4σ, 5σ): precision vs recall trade-off curve.
- [ ] Compare filter cutoffs (5, 10, 20 kHz): short events get attenuated by strong filtering.
- [ ] **Part 2:** real data — read raw signal from a public Oxford Nanopore `.pod5` file
      (`pip install pod5`) or simulate realistic ONT signal with `squigulator`; normalise
      and segment it with `detect.changepoints`, and discuss how it differs from Part 1.
