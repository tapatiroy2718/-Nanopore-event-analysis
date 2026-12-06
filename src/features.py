"""
features.py — describe each event with numbers a model can use.

  depth_pA        : how far the current dropped (baseline minus mean event current)
  rel_blockade    : depth / baseline  (comparable across pores and voltages)
  dwell_ms        : how long the event lasted
  log_dwell       : dwell times are roughly log-normal, so the log is better behaved
  event_sd_pA     : noise / fluctuation inside the event
  min_pA          : deepest point relative to baseline
  n_levels        : number of sub-levels found by changepoint detection
"""
import numpy as np
import pandas as pd
from detect import changepoints


def extract_features(filtered, baseline, events, fs, sigma):
    rows = []
    for s, e in events[["start", "end"]].to_numpy():
        seg = filtered[s:e]
        base = baseline[s:e].mean()
        # use the central part of the event for level estimates (edges are rounded by the filter)
        trim = max(1, (e - s) // 5) if e - s > 10 else 0
        core = seg[trim:len(seg) - trim] if trim else seg
        depth = base - core.mean()
        rows.append({
            "start": s, "end": e,
            "depth_pA": depth,
            "rel_blockade": depth / base,
            "dwell_ms": (e - s) / fs * 1e3,
            "event_sd_pA": core.std(),
            "min_pA": base - seg.min(),
            "n_levels": len(changepoints(seg, sigma=sigma)) + 1,
        })
    df = pd.DataFrame(rows)
    if len(df):
        df["log_dwell"] = np.log10(df["dwell_ms"])
    return df


FEATURE_COLUMNS = ["depth_pA", "rel_blockade", "log_dwell", "event_sd_pA", "min_pA", "n_levels"]
