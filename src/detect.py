"""
detect.py — find translocation events.

Method 1 (main): threshold with hysteresis
  - an event STARTS when the current drops below  baseline - k_start * sigma
  - it ENDS when the current comes back above      baseline - k_end * sigma
  Using two thresholds stops noise from chopping one event into many pieces.

Method 2: changepoint detection (ruptures, PELT algorithm)
  Finds the points where the signal's mean level changes. Used here to split
  each detected event into sub-levels, and in Part 2 to segment real nanopore
  "squiggles" into steps.

Evaluation: match detected events to ground truth by time overlap and
compute precision / recall.
"""
import numpy as np
import pandas as pd
import ruptures as rpt


def threshold_detect(residual, sigma, fs, k_start=5.0, k_end=1.0, min_dwell_ms=0.05):
    below_start = residual < -k_start * sigma
    below_end = residual < -k_end * sigma
    min_len = max(1, int(min_dwell_ms * 1e-3 * fs))

    events = []
    i, n = 0, len(residual)
    candidates = np.flatnonzero(below_start)
    ci = 0
    while ci < len(candidates):
        i = candidates[ci]
        # walk back to where the drop began (crossed the end threshold)
        s = i
        while s > 0 and below_end[s - 1]:
            s -= 1
        # walk forward until the current recovers
        e = i
        while e < n and below_end[e]:
            e += 1
        if e - s >= min_len:
            events.append((s, e))
        # skip candidates inside this event
        ci = np.searchsorted(candidates, e)
    return pd.DataFrame(events, columns=["start", "end"])


def changepoints(segment, penalty=None, sigma=None, min_size=3):
    """Return indices where the mean level changes inside `segment` (PELT, L2 cost)."""
    if len(segment) < 2 * min_size:
        return []
    if penalty is None:
        s = sigma if sigma is not None else np.std(segment)
        penalty = 3 * s ** 2 * np.log(len(segment))   # BIC-like penalty
    algo = rpt.Pelt(model="l2", min_size=min_size, jump=1).fit(segment.reshape(-1, 1))
    return algo.predict(pen=penalty)[:-1]              # drop the final index (= len)


def pelt_chunked(x, penalty, min_size=3, chunk=1000, overlap=100):
    """
    PELT on a long signal, done in overlapping chunks.

    ruptures' PELT with jump=1 (every sample is a candidate changepoint) gets slow
    on long signals, so we segment ~1000-sample windows that overlap by 100 samples
    and keep each changepoint only from the window whose central part contains it.
    """
    n = len(x)
    if n <= chunk:
        algo = rpt.Pelt(model="l2", min_size=min_size, jump=1).fit(x.reshape(-1, 1))
        return np.array(algo.predict(pen=penalty)[:-1], dtype=int)
    half = overlap // 2
    found = []
    for s in range(0, n, chunk - overlap):
        e = min(n, s + chunk)
        algo = rpt.Pelt(model="l2", min_size=min_size, jump=1).fit(x[s:e].reshape(-1, 1))
        lo = 0 if s == 0 else s + half
        hi = n if e == n else e - half
        found.extend(c + s for c in algo.predict(pen=penalty)[:-1] if lo <= c + s < hi)
        if e == n:
            break
    found = np.unique(found)
    if len(found) > 1:                       # enforce the minimum segment length across window seams
        keep = [found[0]]
        for c in found[1:]:
            if c - keep[-1] >= min_size:
                keep.append(c)
        found = np.array(keep)
    return found.astype(int)


def match_events(detected, truth):
    """Pair each detected event with the ground-truth event it overlaps most."""
    t_start, t_end = truth["start"].to_numpy(), truth["end"].to_numpy()
    matched_truth = np.full(len(detected), -1)
    used = set()
    for k, (s, e) in enumerate(detected[["start", "end"]].to_numpy()):
        j = np.searchsorted(t_end, s)                 # first true event ending after s
        best, best_ov = -1, 0
        for jj in (j, j + 1):
            if 0 <= jj < len(truth):
                ov = min(e, t_end[jj]) - max(s, t_start[jj])
                if ov > best_ov:
                    best, best_ov = jj, ov
        if best >= 0 and best not in used:
            matched_truth[k] = best
            used.add(best)
    return matched_truth


def detection_scores(matched_truth, n_truth):
    tp = int((matched_truth >= 0).sum())
    fp = len(matched_truth) - tp
    fn = n_truth - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "precision": precision, "recall": recall}
