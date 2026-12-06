"""
load_real.py — read raw signal from Oxford Nanopore single-read .fast5 files.

The instrument stores raw ADC integers. Convert to picoamps with:
    current_pA = (raw + offset) * range / digitisation
using the values in the file's channel_id metadata.

`median_before` is the open-pore current measured just before the molecule
entered the pore — the real-data equivalent of the baseline in Part 1.
"""
import glob
import os
import numpy as np
import h5py
import vbz_h5py_plugin  # noqa: F401  registers the VBZ decompression filter with h5py


def _txt(x):
    return x.decode() if isinstance(x, bytes) else str(x)


def load_read(path):
    with h5py.File(path, "r") as h:
        read_key = list(h["Raw/Reads"].keys())[0]
        grp = h["Raw/Reads/" + read_key]
        raw = grp["Signal"][:].astype(np.float64)
        ch = h["UniqueGlobalKey/channel_id"].attrs
        ctx = h["UniqueGlobalKey/context_tags"].attrs
        pA = (raw + ch["offset"]) * ch["range"] / ch["digitisation"]
        return {
            "read_id": _txt(grp.attrs["read_id"]),
            "signal_pA": pA,
            "fs": float(ch["sampling_rate"]),
            "open_pore_pA": float(grp.attrs["median_before"]),
            "kit": _txt(ctx.get("sequencing_kit", "")),
            "sample_type": _txt(ctx.get("experiment_type", "")),
        }


def load_folder(folder):
    return [load_read(p) for p in sorted(glob.glob(os.path.join(folder, "*.fast5")))]


def step_noise_sd(x):
    """
    Noise SD for a signal made of steps: use first differences.
    Steps only affect the few samples where the level jumps, so the MAD of
    the differences is dominated by noise. Divide by sqrt(2) because the
    difference of two independent noise samples has variance 2*sigma^2.
    """
    d = np.diff(x)
    return 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)


def med_mad_normalise(x):
    """Standard nanopore normalisation: centre on the median, scale by the MAD."""
    med = np.median(x)
    mad = 1.4826 * np.median(np.abs(x - med))
    return (x - med) / mad
