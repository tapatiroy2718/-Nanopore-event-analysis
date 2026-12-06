"""
preprocess.py — clean the raw trace before looking for events.

1. Low-pass filter: removes high-frequency noise. Trade-off: too strong a filter
   also rounds off / shrinks very short events, so the cutoff must stay well
   above 1 / (shortest dwell time).
2. Baseline estimate: the open-pore current drifts slowly. We track it with a
   blockwise median (median ignores the short downward events).
3. Noise level: estimated robustly with the MAD (median absolute deviation),
   so events do not inflate the estimate.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt


def lowpass(trace, fs, cutoff_hz=10_000, order=4):
    sos = butter(order, cutoff_hz, btype="low", fs=fs, output="sos")
    return sosfiltfilt(sos, trace)          # zero-phase: does not shift event timing


def estimate_baseline(trace, fs, window_s=0.05):
    """Median in non-overlapping windows, interpolated back to full length."""
    w = max(1, int(window_s * fs))
    n_blocks = len(trace) // w
    blocks = trace[:n_blocks * w].reshape(n_blocks, w)
    centers = np.arange(n_blocks) * w + w / 2
    medians = np.median(blocks, axis=1)
    return np.interp(np.arange(len(trace)), centers, medians)


def robust_sd(x):
    """Noise standard deviation from the MAD (1.4826 makes it match SD for Gaussian noise)."""
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def preprocess(trace, fs, cutoff_hz=10_000):
    filtered = lowpass(trace, fs, cutoff_hz)
    baseline = estimate_baseline(filtered, fs)
    residual = filtered - baseline          # ~0 when pore open, negative during events
    sigma = robust_sd(residual)
    return filtered, baseline, residual, sigma
