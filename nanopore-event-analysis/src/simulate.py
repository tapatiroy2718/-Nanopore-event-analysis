"""
simulate.py — generate a synthetic nanopore ionic-current trace with known events.

Physics in one paragraph:
A voltage across a membrane drives ions through a nanopore, giving a steady
"open-pore" current (here ~100 pA). When a molecule enters the pore it partly
blocks ion flow, so the current drops for a short time (a "translocation event").
How deep the drop is depends on the molecule's size/shape; how long it lasts
(dwell time) depends on its length and its interaction with the pore.

We simulate two molecule types with different depth/dwell distributions, add
realistic noise (white + 1/f "pink" noise + slow baseline drift), and keep the
ground truth so we can measure how well our pipeline recovers it.
"""
import numpy as np
import pandas as pd

# Two molecule populations. Change these to match the molecules your target lab studies.
MOLECULE_TYPES = {
    "A": {"depth_mean": 20.0, "depth_sd": 3.0, "dwell_median_ms": 0.30, "dwell_sigma": 0.5},  # small, fast
    "B": {"depth_mean": 45.0, "depth_sd": 5.0, "dwell_median_ms": 1.50, "dwell_sigma": 0.5},  # large, slow
}


def pink_noise(n, rng):
    """1/f noise made by shaping white noise in the frequency domain."""
    white = rng.standard_normal(n)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    freqs[0] = freqs[1]                     # avoid divide-by-zero at DC
    spectrum /= np.sqrt(freqs)              # power ~ 1/f  -> amplitude ~ 1/sqrt(f)
    pink = np.fft.irfft(spectrum, n)
    return pink / pink.std()


def simulate_trace(duration_s=10.0, fs=100_000, baseline_pA=100.0,
                   white_sd=4.0, pink_sd=1.0, drift_pA=3.0,
                   event_rate_hz=40.0, frac_type_B=0.5, seed=0):
    """
    Returns
    -------
    t      : time in seconds
    trace  : current in pA (noisy, what the instrument records)
    events : DataFrame of ground-truth events (start/end sample, type, depth, dwell)
    """
    rng = np.random.default_rng(seed)
    n = int(duration_s * fs)
    t = np.arange(n) / fs
    clean = np.full(n, baseline_pA)

    rows = []
    pos = int(0.01 * fs)                    # start 10 ms in
    min_gap = int(0.002 * fs)               # keep >= 2 ms between events
    while True:
        pos += int(rng.exponential(fs / event_rate_hz)) + min_gap   # Poisson arrivals
        mtype = "B" if rng.random() < frac_type_B else "A"
        p = MOLECULE_TYPES[mtype]
        dwell_ms = rng.lognormal(np.log(p["dwell_median_ms"]), p["dwell_sigma"])
        length = max(2, int(dwell_ms * 1e-3 * fs))
        if pos + length >= n - min_gap:
            break
        depth = max(1.0, rng.normal(p["depth_mean"], p["depth_sd"]))
        clean[pos:pos + length] -= depth
        rows.append({"start": pos, "end": pos + length, "type": mtype,
                     "true_depth_pA": depth, "true_dwell_ms": length / fs * 1e3})
        pos += length

    drift = drift_pA * np.sin(2 * np.pi * t / duration_s * 1.5 + rng.uniform(0, 2 * np.pi))
    noise = white_sd * rng.standard_normal(n) + pink_sd * pink_noise(n, rng)
    trace = clean + drift + noise
    return t, trace.astype(np.float64), pd.DataFrame(rows)


if __name__ == "__main__":
    t, trace, events = simulate_trace()
    print(f"{len(trace):,} samples, {len(events)} events")
    print(events.groupby("type")[["true_depth_pA", "true_dwell_ms"]].describe().T)
