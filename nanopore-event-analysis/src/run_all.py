"""
run_all.py — full pipeline: simulate -> preprocess -> detect -> features -> classify,
then a noise stress test. Writes figures and CSVs to results/.

Usage:  python src/run_all.py
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

sys.path.insert(0, os.path.dirname(__file__))
from simulate import simulate_trace
from preprocess import preprocess
from detect import threshold_detect, match_events, detection_scores, changepoints
from features import extract_features, FEATURE_COLUMNS
from classify import gmm_cluster, random_forest_cv, gmm_scores

FS = 100_000
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
COLORS = {"A": "#2a7ab9", "B": "#d9622b"}


def run_pipeline(white_sd, seed=0, duration_s=10.0):
    t, trace, truth = simulate_trace(duration_s=duration_s, fs=FS, white_sd=white_sd, seed=seed)
    filtered, baseline, residual, sigma = preprocess(trace, FS)
    detected = threshold_detect(residual, sigma, FS)
    matched = match_events(detected, truth)
    det = detection_scores(matched, len(truth))
    feats = extract_features(filtered, baseline, detected, FS, sigma)
    feats["true_type"] = [truth["type"].iloc[m] if m >= 0 else "noise" for m in matched]
    return dict(t=t, trace=trace, filtered=filtered, baseline=baseline, sigma=sigma,
                truth=truth, detected=detected, feats=feats, det=det)


def demo(white_sd=4.0):
    r = run_pipeline(white_sd)
    feats = r["feats"]
    real = feats[feats["true_type"] != "noise"].reset_index(drop=True)
    y = real["true_type"].to_numpy()

    gmm_labels = gmm_cluster(real)
    gs = gmm_scores(y, gmm_labels)
    rf = random_forest_cv(real[FEATURE_COLUMNS].to_numpy(), y)

    print(f"\n=== Demo run (white noise SD = {white_sd} pA) ===")
    print(f"Estimated noise after filtering: {r['sigma']:.2f} pA")
    print(f"True events: {len(r['truth'])}, detected: {len(r['detected'])}")
    print("Detection:", {k: round(v, 3) if isinstance(v, float) else v for k, v in r['det'].items()})
    print(f"GMM (unsupervised) accuracy: {gs['accuracy']:.3f}, ARI: {gs['ARI']:.3f}")
    print(f"Random forest 5-fold CV accuracy: {rf['accuracy']:.3f}")
    print("Confusion matrix (rows true A,B / cols predicted A,B):\n", rf["confusion"])
    print("Feature importances:", dict(zip(FEATURE_COLUMNS, np.round(rf["importances"], 3))))
    feats.to_csv(os.path.join(OUT, "demo_event_features.csv"), index=False)

    # Figure 1: raw + filtered trace with detected events
    t, s0 = r["t"], int(0.20 * FS)
    s1 = s0 + int(0.15 * FS)
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(t[s0:s1] * 1e3, r["trace"][s0:s1], color="#c8c8c8", lw=0.5, label="raw")
    ax.plot(t[s0:s1] * 1e3, r["filtered"][s0:s1], color="#333", lw=0.8, label="filtered (10 kHz)")
    ax.plot(t[s0:s1] * 1e3, r["baseline"][s0:s1], color="green", lw=1, ls="--", label="baseline")
    for _, ev in feats.iterrows():
        if s0 <= ev["start"] < s1:
            c = COLORS.get(ev["true_type"], "red")
            ax.axvspan(t[ev["start"]] * 1e3, t[min(ev["end"], len(t) - 1)] * 1e3, color=c, alpha=0.25)
    ax.set(xlabel="time (ms)", ylabel="current (pA)",
           title="Simulated nanopore trace — shaded = detected events (blue: type A, orange: type B)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "01_trace_with_events.png"), dpi=150); plt.close(fig)

    # Figure 2: zoom on one type-B event with changepoints
    evB = real[real["true_type"] == "B"].iloc[0]
    a, b = int(evB["start"]) - 100, int(evB["end"]) + 100
    seg = r["filtered"][a:b]
    cps = changepoints(seg, sigma=r["sigma"])
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot((np.arange(a, b) - a) / FS * 1e3, seg, color="#333", lw=0.8)
    for c in cps:
        ax.axvline(c / FS * 1e3, color="purple", ls=":", lw=1.2)
    ax.set(xlabel="time (ms)", ylabel="current (pA)", title="One event with changepoints (purple) from PELT")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "02_event_changepoints.png"), dpi=150); plt.close(fig)

    # Figure 3: classic scatter — dwell time vs blockade depth
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, labels, title in [(axes[0], y, "Ground truth"),
                              (axes[1], gmm_labels, f"GMM clusters (accuracy {gs['accuracy']:.2f})")]:
        for k in ["A", "B"]:
            m = labels == k
            ax.scatter(real["dwell_ms"][m], real["depth_pA"][m], s=8, alpha=0.6, color=COLORS[k], label=f"type {k}")
        ax.set_xscale("log"); ax.set(xlabel="dwell time (ms, log scale)", title=title); ax.legend()
        ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5]); ax.set_xticklabels(["0.1", "0.2", "0.5", "1", "2", "5"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].set_ylabel("blockade depth (pA)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "03_dwell_vs_depth.png"), dpi=150); plt.close(fig)

    # Figure 4: confusion matrix
    cm = rf["confusion"]
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black", fontsize=12)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["A", "B"], yticklabels=["A", "B"],
           xlabel="predicted", ylabel="true", title=f"Random forest (CV acc {rf['accuracy']:.2f})")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "04_confusion_matrix.png"), dpi=150); plt.close(fig)


def stress_test(noise_levels=(2, 4, 6, 8, 10, 12, 15, 18), seeds=(0, 1, 2)):
    rows = []
    for sd in noise_levels:
        for seed in seeds:
            r = run_pipeline(sd, seed=seed, duration_s=5.0)
            feats = r["feats"]
            real = feats[feats["true_type"] != "noise"]
            truth = r["truth"]
            # recall per molecule type: which kind of event do we start to miss first?
            det_types = real["true_type"].value_counts()
            tot_types = truth["type"].value_counts()
            rf = random_forest_cv(real[FEATURE_COLUMNS].to_numpy(), real["true_type"].to_numpy()) if len(real) > 20 else None
            rows.append({
                "white_sd": sd, "seed": seed, "sigma_filtered": r["sigma"],
                "snr_A": 20.0 / r["sigma"],   # mean depth of A / filtered noise
                "precision": r["det"]["precision"], "recall": r["det"]["recall"],
                "recall_A": det_types.get("A", 0) / tot_types.get("A", 1),
                "recall_B": det_types.get("B", 0) / tot_types.get("B", 1),
                "rf_accuracy": rf["accuracy"] if rf else np.nan,
            })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "stress_test.csv"), index=False)
    summary = df.groupby("white_sd").mean(numeric_only=True).drop(columns="seed")
    print("\n=== Noise stress test (mean of 3 seeds) ===")
    print(summary.round(3).to_string())

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    x = summary.index
    ax.plot(x, summary["recall_A"], "o-", color=COLORS["A"], label="recall, type A (shallow)")
    ax.plot(x, summary["recall_B"], "o-", color=COLORS["B"], label="recall, type B (deep)")
    ax.plot(x, summary["precision"], "s--", color="#555", label="precision (all)")
    ax.plot(x, summary["rf_accuracy"], "^-", color="purple", label="classification accuracy")
    ax.set(xlabel="raw white-noise SD (pA)", ylabel="score", ylim=(0, 1.05),
           title="How performance falls as noise increases")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "05_noise_stress_test.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    demo()
    stress_test()
    print(f"\nFigures saved in {os.path.abspath(FIG)}")
