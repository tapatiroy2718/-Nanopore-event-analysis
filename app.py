"""
app.py — interactive Streamlit dashboard for the nanopore event analysis project.

Run locally:   streamlit run app.py
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

from simulate import simulate_trace, MOLECULE_TYPES
from preprocess import preprocess
from detect import threshold_detect, match_events, detection_scores, pelt_chunked
from features import extract_features
from classify import gmm_cluster, gmm_scores
from load_real import load_folder, step_noise_sd

FS_SIM = 100_000
DATA = os.path.join(ROOT, "data", "real_reads")
RESULTS = os.path.join(ROOT, "results")
BLUE, ORANGE, GREY = "#2a7ab9", "#d9622b", "#9a9a9a"

st.set_page_config(page_title="Nanopore Event Analysis", layout="wide")
st.title("Nanopore event detection & segmentation")
st.caption("Detecting single-molecule events in noisy ionic-current signals — "
           "synthetic data with ground truth, and real Oxford Nanopore DNA reads.")

tab_sim, tab_real, tab_results = st.tabs(["1 · Simulator", "2 · Real DNA reads", "3 · Saved results"])


# ------------------------------------------------------------------ simulator
@st.cache_data(show_spinner="Simulating and analysing…")
def run_simulation(white_sd, k_start, event_rate, depth_a, depth_b, seed):
    MOLECULE_TYPES["A"]["depth_mean"] = depth_a
    MOLECULE_TYPES["B"]["depth_mean"] = depth_b
    t, trace, truth = simulate_trace(duration_s=3.0, fs=FS_SIM, white_sd=white_sd,
                                     event_rate_hz=event_rate, seed=seed)
    filtered, baseline, residual, sigma = preprocess(trace, FS_SIM)
    detected = threshold_detect(residual, sigma, FS_SIM, k_start=k_start)
    matched = match_events(detected, truth)
    scores = detection_scores(matched, len(truth))
    feats = extract_features(filtered, baseline, detected, FS_SIM, sigma)
    if len(feats):
        feats["true_type"] = [truth["type"].iloc[m] if m >= 0 else "noise" for m in matched]
    return t, trace, filtered, baseline, sigma, truth, feats, scores


with tab_sim:
    st.subheader("Simulate a noisy trace and detect events")
    c1, c2, c3 = st.columns(3)
    white_sd = c1.slider("Noise SD (pA)", 1.0, 20.0, 4.0, 0.5)
    k_start = c1.slider("Detection threshold (× noise SD)", 3.0, 8.0, 5.0, 0.5)
    depth_a = c2.slider("Type A depth (pA)", 5.0, 40.0, 20.0, 1.0)
    depth_b = c2.slider("Type B depth (pA)", 20.0, 70.0, 45.0, 1.0)
    event_rate = c3.slider("Events per second", 10, 100, 40, 5)
    seed = c3.number_input("Random seed", 0, 999, 0)

    t, trace, filtered, baseline, sigma, truth, feats, scores = run_simulation(
        white_sd, k_start, event_rate, depth_a, depth_b, int(seed))

    real = feats[feats["true_type"] != "noise"] if len(feats) else feats
    m = st.columns(5)
    m[0].metric("True events", len(truth))
    m[1].metric("Detected", len(feats))
    m[2].metric("Precision", f"{scores['precision']:.2f}")
    m[3].metric("Recall", f"{scores['recall']:.2f}")
    for typ, col in [("A", m[4])]:
        n_true = int((truth["type"] == typ).sum())
        n_found = int((real["true_type"] == typ).sum()) if len(real) else 0
        col.metric("Recall, type A (shallow)", f"{n_found / max(1, n_true):.2f}")

    st.markdown("**Trace (first 150 ms)** — shaded spans are detected events: blue = type A, orange = type B, red = false detection")
    n_show = int(0.15 * FS_SIM)
    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.plot(t[:n_show] * 1e3, trace[:n_show], color="#d0d0d0", lw=0.5, label="raw")
    ax.plot(t[:n_show] * 1e3, filtered[:n_show], color="#333", lw=0.8, label="filtered")
    ax.axhline(np.median(baseline) - k_start * sigma, color="green", ls="--", lw=1, label="threshold")
    if len(feats):
        for _, ev in feats[feats["start"] < n_show].iterrows():
            c = {"A": BLUE, "B": ORANGE}.get(ev["true_type"], "red")
            ax.axvspan(ev["start"] / FS_SIM * 1e3, ev["end"] / FS_SIM * 1e3, color=c, alpha=0.3)
    ax.set(xlabel="time (ms)", ylabel="current (pA)")
    ax.legend(loc="lower right", fontsize=8)
    st.pyplot(fig)
    plt.close(fig)

    left, right = st.columns(2)
    with left:
        st.markdown("**Dwell time vs blockade depth** (true types)")
        fig, ax = plt.subplots(figsize=(6, 4))
        if len(real):
            for typ, c in [("A", BLUE), ("B", ORANGE)]:
                s = real[real["true_type"] == typ]
                ax.scatter(s["dwell_ms"], s["depth_pA"], s=10, alpha=0.6, color=c, label=f"type {typ}")
            ax.set_xscale("log")
            ax.legend()
        ax.set(xlabel="dwell time (ms, log)", ylabel="blockade depth (pA)")
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.markdown("**Unsupervised clustering (Gaussian mixture)**")
        if len(real) >= 10 and real["true_type"].nunique() == 2:
            labels = gmm_cluster(real.reset_index(drop=True))
            gs = gmm_scores(real["true_type"].to_numpy(), labels)
            st.metric("GMM accuracy vs truth", f"{gs['accuracy']:.2f}")
            st.write(f"Adjusted Rand index: {gs['ARI']:.2f}")
        else:
            st.info("Too few detected events of both types to cluster.")
        st.markdown(
            "Try raising the noise or moving the type A depth closer to the threshold: "
            "shallow events disappear first, while precision stays high.")


# ------------------------------------------------------------------ real reads
@st.cache_data(show_spinner="Loading real reads…")
def get_reads():
    reads = load_folder(DATA)
    return [{k: r[k] for k in ("read_id", "signal_pA", "fs", "open_pore_pA", "kit")} for r in reads]


@st.cache_data(show_spinner="Segmenting…")
def segment_window(x, sigma, pen_mult):
    pen = pen_mult * sigma ** 2 * np.log(len(x))
    cps = pelt_chunked(x, pen, min_size=3)
    edges = np.r_[0, cps, len(x)]
    fit = np.empty_like(x)
    for a, b in zip(edges[:-1], edges[1:]):
        fit[a:b] = x[a:b].mean()
    return cps, fit


with tab_real:
    st.subheader("Segment real nanopore DNA reads into steps")
    st.caption("8 raw reads · MinION, R9.4.1 flow cell, SQK-LSK109 kit, 4 kHz · "
               "Oxford Nanopore ont_fast5_api test data (MPL-2.0)")
    reads = get_reads()
    ids = [r["read_id"][:8] for r in reads]
    c1, c2, c3 = st.columns(3)
    choice = c1.selectbox("Read", ids, index=2)
    pen_mult = c2.slider("PELT penalty multiplier", 0.5, 10.0, 3.0, 0.5)
    window_s = c3.slider("Seconds to segment", 0.5, 4.0, 2.0, 0.5)

    r = reads[ids.index(choice)]
    fs = r["fs"]
    x = r["signal_pA"][int(0.5 * fs):int((0.5 + window_s) * fs)]
    sigma = step_noise_sd(x)
    cps, fit = segment_window(x, sigma, pen_mult)
    rate = (len(cps) + 1) / (len(x) / fs)

    m = st.columns(5)
    m[0].metric("Open-pore current", f"{r['open_pore_pA']:.0f} pA")
    m[1].metric("Median with DNA", f"{np.median(x):.0f} pA")
    m[2].metric("Residual current", f"{np.median(x) / r['open_pore_pA']:.0%}")
    m[3].metric("Noise SD", f"{sigma:.2f} pA")
    m[4].metric("Steps per second", f"{rate:.0f}", delta=f"{rate - 450:+.0f} vs ~450 bases/s",
                delta_color="off")

    zoom_ms = st.slider("Zoom start (ms into the segmented window)", 0, int(window_s * 1000) - 100, 500, 50)
    a = int(zoom_ms / 1000 * fs)
    b = min(len(x), a + int(0.1 * fs))
    tt = (np.arange(a, b) / fs + 0.5) * 1e3
    fig, ax = plt.subplots(figsize=(12, 3.4))
    ax.plot(tt, x[a:b], color=GREY, lw=0.8, marker=".", ms=2, label="raw samples")
    ax.plot(tt, fit[a:b], color=ORANGE, lw=1.4, label="PELT step fit")
    ax.set(xlabel="time (ms)", ylabel="current (pA)", title="100 ms of the squiggle — each step ≈ one base in the pore")
    ax.legend(loc="upper right", fontsize=8)
    st.pyplot(fig)
    plt.close(fig)

    dwell = np.diff(np.r_[0, cps, len(x)])
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.hist(dwell, bins=np.arange(3, 41) - 0.5, color=BLUE, alpha=0.8)
    ax.axvline(fs / 450, color="k", ls="--", label="expected mean at 450 b/s")
    ax.set(xlabel="step duration (samples, 0.25 ms each)", ylabel="count")
    ax.legend(fontsize=8)
    left, right = st.columns(2)
    left.pyplot(fig)
    plt.close(fig)
    right.markdown(
        "A lower penalty finds more steps but also more false ones; a higher penalty misses "
        "small steps. In a matched simulation, the penalty used in the report (3) found "
        "**70 %** of true steps with almost no false ones, close to the **~64 %** found in the real reads.")


# ------------------------------------------------------------------ saved results
with tab_results:
    st.subheader("Results from the full analysis (`bash run_all.sh`)")
    figs = [
        ("05_noise_stress_test.png", "Part 1 — recall and precision as noise increases"),
        ("09_matched_noise_validation.png", "Part 2 — what the segmentation misses"),
        ("07_real_segment_stats.png", "Part 2 — step statistics of the real reads"),
    ]
    for name, cap in figs:
        path = os.path.join(RESULTS, "figures", name)
        if os.path.exists(path):
            st.image(path, caption=cap, width="stretch")
    for name, cap in [("part2_read_summary.csv", "Real read summary"),
                      ("stress_test.csv", "Noise stress test (all seeds)")]:
        path = os.path.join(RESULTS, name)
        if os.path.exists(path):
            st.markdown(f"**{cap}**")
            st.dataframe(pd.read_csv(path), width="stretch", hide_index=True)
