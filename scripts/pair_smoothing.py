# scripts/pair_smoothing.py
# =====================================================
# Leak-free temporal smoothing for window-level evaluation.
#
# The test set (X_test.npy) is a flat list of 64-frame windows taken with
# stride 32 from many videos and many candidate pairs. Smoothing the whole
# flat array (np.convolve over everything) mixes predictions from different
# videos/pairs and, with mode='same', also looks at future windows. That
# inflates the reported numbers.
#
# This module rebuilds the original sequences instead: two windows belong to
# the same pair track when the second half of one window is exactly the first
# half of the next one (X[i][32:] == X[i+1][:32]). Smoothing is then done
# inside each track only, either
#   - causal  : average of the current window and the previous W-1 windows
#               (what a live system can actually do), or
#   - centered: average of W windows around the current one (offline review,
#               uses future windows of the same track).
# =====================================================

import numpy as np


def find_track_starts(X, stride=32):
    """Return a boolean array: True where a new pair track starts."""
    n = len(X)
    starts = np.ones(n, dtype=bool)
    if n < 2:
        return starts
    overlap = X.shape[1] - stride
    if overlap <= 0:
        return starts
    tail = X[:-1, stride:, :]
    head = X[1:, :overlap, :]
    same = np.all(np.isclose(tail, head, rtol=0.0, atol=1e-6), axis=(1, 2))
    starts[1:] = ~same
    return starts


def track_ids(X, stride=32):
    """Give every window the id of the pair track it belongs to."""
    return np.cumsum(find_track_starts(X, stride)) - 1


def smooth_within_tracks(y_prob, ids, w, causal=True):
    """Moving average of width w that never crosses a track boundary.

    Near the edges of a track only the windows that exist are averaged.
    """
    y_prob = np.asarray(y_prob, dtype=np.float64)
    out = np.empty_like(y_prob)
    boundaries = np.flatnonzero(np.diff(ids)) + 1
    for seg_start, seg_end in zip(np.r_[0, boundaries], np.r_[boundaries, len(ids)]):
        seg = y_prob[seg_start:seg_end]
        csum = np.r_[0.0, np.cumsum(seg)]
        idx = np.arange(len(seg))
        if causal:
            lo = np.maximum(idx - (w - 1), 0)
            hi = idx + 1
        else:
            half = w // 2
            lo = np.maximum(idx - half, 0)
            hi = np.minimum(idx + (w - half), len(seg))
        out[seg_start:seg_end] = (csum[hi] - csum[lo]) / (hi - lo)
    return out


def consecutive_k_within_tracks(y_pred, ids, k):
    """Alert only after k positive windows in a row inside the same track."""
    y_pred = np.asarray(y_pred).astype(int)
    out = np.zeros_like(y_pred)
    run = 0
    for i in range(len(y_pred)):
        if i > 0 and ids[i] != ids[i - 1]:
            run = 0
        run = run + 1 if y_pred[i] == 1 else 0
        out[i] = 1 if run >= k else 0
    return out
