"""
part2_real_data.py — apply the Part 1 ideas to REAL nanopore signal.

Data: 8 raw reads of genomic DNA (MinION, R9.4.1, SQK-LSK109, 4 kHz).

In DNA sequencing the signal is different from Part 1: a motor protein ratchets
the DNA through the pore one base at a time, so a read is a long staircase of
current levels ("squiggle"). Each level reflects the few bases (k-mer) inside
the pore. Expected speed for this chemistry: ~450 bases/s, i.e. ~9 samples per
step at 4 kHz.

Steps
  1. Load reads, convert to pA, compare with the open-pore current.
  2. Estimate noise, segment each read into steps with PELT (from Part 1).
  3. Compare the segmentation rate with the expected ~450 steps/s.
  4. Check the noise spectrum of what is left after removing the steps.
  5. There is no ground truth in real data, so build a synthetic squiggle with
     the SAME noise level and sampling rate, segment it, and measure which
     steps the method can and cannot find.

Usage: python src/part2_real_data.py
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.signal import welch

sys.path.insert(0, os.path.dirname(__file__))
from load_real import load_folder, step_noise_sd, med_mad_normalise
from detect import pelt_chunked

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(ROOT, "data", "real_reads")
OUT = os.path.join(ROOT, "results")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

BASES_PER_S = 450          # nominal translocation speed, R9.4.1 DNA
PEN_MULT = 3.0             # same penalty rule as Part 1:  pen = 3 * sigma^2 * ln(n)
MIN_SIZE = 3               # shortest step PELT may return (samples)


def segment(x, sigma, pen_mult=PEN_MULT, min_size=MIN_SIZE):
    """PELT changepoints -> (changepoint indices, piecewise-constant fit)."""
    pen = pen_mult * sigma ** 2 * np.log(len(x))
    cps = pelt_chunked(x, pen, min_size=min_size)
    bkps = list(cps) + [len(x)]
    edges = np.r_[0, bkps]
    fit = np.empty_like(x)
    levels, dwells = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = x[a:b].mean()
        fit[a:b] = m
        levels.append(m)
        dwells.append(b - a)
    return np.array(bkps[:-1]), fit, np.array(levels), np.array(dwells)


MAX_S = 8.0               # analyse at most 8 s per read (keeps the run to ~1-2 minutes)


def trim_to_dna(x, fs):
    """Drop the first 0.5 s (adapter/leader region) and keep at most MAX_S seconds of DNA translocation."""
    return x[int(0.5 * fs):int((0.5 + MAX_S) * fs)]


# ---------------------------------------------------------------- real reads
def analyse_real():
    reads = load_folder(DATA)
    rows, all_dwell_ms, all_levels_norm, psds = [], [], [], []
    for r in reads:
        fs = r["fs"]
        x = trim_to_dna(r["signal_pA"], fs)
        sigma = step_noise_sd(x)
        cps, fit, levels, dwells = segment(x, sigma)
        resid = x - fit
        f, p = welch(resid, fs=fs, nperseg=2048)
        psds.append(p)
        dur = len(x) / fs
        rows.append({
            "read_id": r["read_id"][:8], "duration_s": round(dur, 2),
            "open_pore_pA": round(r["open_pore_pA"], 1),
            "median_blocked_pA": round(np.median(x), 1),
            "residual_current_frac": round(np.median(x) / r["open_pore_pA"], 3),
            "noise_sd_pA": round(sigma, 2),
            "n_segments": len(levels),
            "segments_per_s": round(len(levels) / dur, 1),
            "median_dwell_ms": round(np.median(dwells) / fs * 1e3, 2),
        })
        all_dwell_ms.append(dwells / fs * 1e3)
        lv_norm = (levels - np.median(x)) / (1.4826 * np.median(np.abs(x - np.median(x))))
        all_levels_norm.append(lv_norm)
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(OUT, "part2_read_summary.csv"), index=False)
    print("\n=== Part 2: real reads ===")
    print(summary.to_string(index=False))
    print(f"\nMean segmentation rate: {summary['segments_per_s'].mean():.0f} steps/s "
          f"(expected ~{BASES_PER_S} bases/s -> {summary['segments_per_s'].mean() / BASES_PER_S:.0%} of steps found)")
    return reads, summary, np.concatenate(all_dwell_ms), np.concatenate(all_levels_norm), f, np.array(psds)


def plot_real(reads, summary, dwell_ms, levels_norm, f, psds):
    # Figure 6: one read — overview + zoom with step fit
    r = reads[2]
    fs = r["fs"]
    x_full = r["signal_pA"]
    t_full = np.arange(len(x_full)) / fs
    x = trim_to_dna(x_full, fs)
    sigma = step_noise_sd(x)
    _, fit, _, _ = segment(x, sigma)
    off = int(0.5 * fs)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.2))
    ax = axes[0]
    ax.plot(t_full, x_full, lw=0.3, color="#444")
    ax.axhline(r["open_pore_pA"], color="green", ls="--", lw=1, label=f"open pore before read ({r['open_pore_pA']:.0f} pA)")
    ax.axvspan(0, 0.5, color="#f2c14e", alpha=0.3, label="excluded leader (first 0.5 s)")
    ax.set(xlabel="time (s)", ylabel="current (pA)", title=f"Real DNA read {r['read_id'][:8]} — whole read")
    ax.legend(loc="upper right", fontsize=8)
    ax = axes[1]
    a, b = int(2.0 * fs), int(2.1 * fs)
    tt = (np.arange(a, b) + off) / fs * 1e3
    ax.plot(tt, x[a:b], lw=0.8, color="#999", marker=".", ms=2, label="raw samples (4 kHz)")
    ax.plot(tt, fit[a:b], lw=1.4, color="#d9622b", label="PELT step fit")
    ax.set(xlabel="time (ms)", ylabel="current (pA)", title="Zoom: 100 ms of the squiggle — each step ≈ one base moving through the pore")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "06_real_read_overview.png"), dpi=150); plt.close(fig)

    # Figure 7: segment statistics
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    ax = axes[0]
    fs = reads[0]["fs"]
    d_samples = np.round(dwell_ms * fs / 1e3).astype(int)
    edges = np.arange(MIN_SIZE, 41) - 0.5
    ax.hist(d_samples, bins=edges, color="#2a7ab9", alpha=0.8, label="real reads (PELT)")
    ax.axvline(fs / BASES_PER_S, color="k", ls="--", label=f"mean expected at {BASES_PER_S} b/s")
    ax.set(xlabel="segment dwell (samples, 1 sample = 0.25 ms)", ylabel="count", title="Step durations")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.hist(levels_norm, bins=60, color="#d9622b", alpha=0.8)
    ax.set(xlabel="step level (median/MAD normalised)", title="Step current levels")
    ax = axes[2]
    ax.bar(summary["read_id"], summary["segments_per_s"], color="#666")
    ax.axhline(BASES_PER_S, color="k", ls="--", label=f"expected ~{BASES_PER_S} bases/s")
    ax.set(ylabel="segments per second", title="Segmentation rate per read")
    ax.tick_params(axis="x", rotation=60, labelsize=7); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "07_real_segment_stats.png"), dpi=150); plt.close(fig)

    # Figure 8: residual noise spectrum
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for p in psds:
        ax.loglog(f[1:], p[1:], color="#bbb", lw=0.7)
    ax.loglog(f[1:], np.median(psds, axis=0)[1:], color="k", lw=1.6, label="median of 8 reads")
    ax.set(xlabel="frequency (Hz)", ylabel="power spectral density (pA²/Hz)",
           title="Residual after removing the step fit")
    ax.legend(); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "08_real_noise_psd.png"), dpi=150); plt.close(fig)


# ------------------------------------------------- matched-noise validation
def synthetic_squiggle(levels_pool, sigma, fs, n=32_000, seed=0):
    """Staircase with levels drawn from real step levels, exponential dwell times, Gaussian noise."""
    rng = np.random.default_rng(seed)
    mean_dwell = fs / BASES_PER_S
    clean, true_cps, steps = [], [], []
    pos, prev = 0, rng.choice(levels_pool)
    prev_dwell = max(1, int(round(rng.exponential(mean_dwell))))
    clean.append(np.full(prev_dwell, prev)); pos = prev_dwell
    while pos < n:
        lvl = rng.choice(levels_pool)
        d = max(1, int(round(rng.exponential(mean_dwell))))
        true_cps.append(pos)
        steps.append({"height_over_sigma": abs(lvl - prev) / sigma, "min_dwell": min(prev_dwell, d)})
        clean.append(np.full(d, lvl)); pos += d
        prev, prev_dwell = lvl, d
    clean = np.concatenate(clean)[:n]
    keep = np.array(true_cps) < n
    true_cps = np.array(true_cps)[keep]
    steps = pd.DataFrame(steps)[keep]
    return clean + sigma * rng.standard_normal(n), true_cps, steps.reset_index(drop=True)


def match_cps(true_cps, found, tol=3):
    """True changepoint counts as found if a detected one lies within +/- tol samples (one-to-one)."""
    found = np.sort(found)
    used = np.zeros(len(found), bool)
    hit = np.zeros(len(true_cps), bool)
    for i, c in enumerate(true_cps):
        j = np.searchsorted(found, c)
        best, bd = -1, tol + 1
        for jj in (j - 1, j, j + 1):
            if 0 <= jj < len(found) and not used[jj] and abs(found[jj] - c) < bd:
                best, bd = jj, abs(found[jj] - c)
        if best >= 0:
            used[best] = True; hit[i] = True
    precision = used.sum() / max(1, len(found))
    return hit, precision


def validate(reads, summary):
    fs = reads[0]["fs"]
    sigma = float(summary["noise_sd_pA"].median())
    pool = []
    for r in reads:
        x = trim_to_dna(r["signal_pA"], fs)
        _, _, levels, _ = segment(x, step_noise_sd(x), pen_mult=1.0)
        pool.append(levels)
    pool = np.concatenate(pool)

    rows, per_step = [], []
    for seed in range(3):
        y, true_cps, steps = synthetic_squiggle(pool, sigma, fs, seed=seed)
        for pm in [0.5, 1, 2, 3, 5, 10]:
            cps, _, levels, _ = segment(y, sigma, pen_mult=pm)
            hit, prec = match_cps(true_cps, cps)
            rows.append({"seed": seed, "pen_mult": pm, "recall": hit.mean(), "precision": prec,
                         "found_per_true": len(cps) / len(true_cps)})
            if pm == PEN_MULT:
                s = steps.copy(); s["found"] = hit; per_step.append(s)
    val = pd.DataFrame(rows).groupby("pen_mult").mean(numeric_only=True).drop(columns="seed")
    per_step = pd.concat(per_step)
    val.to_csv(os.path.join(OUT, "part2_validation.csv"))
    print(f"\n=== Matched-noise validation (synthetic squiggle, sigma = {sigma:.2f} pA, {BASES_PER_S} steps/s) ===")
    print(val.round(3).to_string())

    h_bins = [0, 1, 2, 3, 4, 6, 10, 100]
    per_step["h_bin"] = pd.cut(per_step["height_over_sigma"], h_bins, right=False)
    by_h = per_step.groupby("h_bin", observed=True)["found"].agg(["mean", "size"])
    d_bins = [1, 2, 3, 4, 6, 9, 15, 1000]
    per_step["d_bin"] = pd.cut(per_step["min_dwell"], d_bins, right=False)
    by_d = per_step.groupby("d_bin", observed=True)["found"].agg(["mean", "size"])
    print("\nRecall by step height (in units of noise SD):\n", by_h.round(3).to_string())
    print("\nRecall by shorter neighbouring dwell (samples):\n", by_d.round(3).to_string())

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
    ax = axes[0]
    ax.plot(val.index, val["recall"], "o-", label="recall")
    ax.plot(val.index, val["precision"], "s-", label="precision")
    ax.plot(val.index, val["found_per_true"], "^--", color="#666", label="found / true steps")
    ax.axvline(PEN_MULT, color="k", ls=":", lw=1)
    ax.set_xscale("log"); ax.set(xlabel="penalty multiplier", title="Penalty trade-off (synthetic, matched noise)", ylim=(0, 1.3))
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax = axes[1]
    labels = [f"{int(i.left)}–{int(i.right) if i.right < 100 else '∞'}" for i in by_h.index]
    ax.bar(labels, by_h["mean"], color="#2a7ab9")
    ax.set(xlabel="step height / noise SD", ylabel="recall", title="Small steps are missed", ylim=(0, 1.05))
    ax = axes[2]
    labels = []
    for i in by_d.index:
        lo, hi = int(i.left), int(i.right) - 1
        labels.append(f"{lo}+" if i.right >= 1000 else (str(lo) if lo == hi else f"{lo}–{hi}"))
    ax.bar(labels, by_d["mean"], color="#d9622b")
    ax.set(xlabel="shorter neighbouring dwell (samples)", ylabel="recall", title="Very short steps are missed", ylim=(0, 1.05))
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "09_matched_noise_validation.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    reads, summary, dwell_ms, levels_norm, f, psds = analyse_real()
    plot_real(reads, summary, dwell_ms, levels_norm, f, psds)
    validate(reads, summary)
    print(f"\nFigures saved in {os.path.abspath(FIG)}")
