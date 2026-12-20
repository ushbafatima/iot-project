"""Python copy of firmware/fan_monitor/fan_features.h.

Same 16 numbers, same math, same order, so a tree trained on simulated windows
is measured exactly like the real S3 measures.
"""
import numpy as np

ACC_SCALE = 1.0 / 8192.0
MIC_SCALE = 3.3 / 4095.0


def _zcr(x):
    d = x - x.mean()
    s = d >= 0
    return np.count_nonzero(s[1:] != s[:-1]) / len(x)


def accel_features(acc):
    """acc: int16 array (N, 3) of raw counts. Returns 12 floats."""
    acc = acc.astype(np.float64)
    f = np.zeros(12)
    for ax in range(3):
        x = acc[:, ax]
        f[ax] = x.std() * ACC_SCALE
        f[3 + ax] = (x.max() - x.min()) * ACC_SCALE
        f[6 + ax] = _zcr(x)
    m = np.sqrt((acc ** 2).sum(1)) * ACC_SCALE
    f[9] = m.std()
    f[10] = m.max() - m.min()
    f[11] = np.abs(np.diff(m)).mean()
    return f


def mic_features(mic):
    """mic: uint16 array of raw ADC counts. Returns 4 floats."""
    x = mic.astype(np.float64)
    return np.array([
        x.std() * MIC_SCALE,
        (x.max() - x.min()) * MIC_SCALE,
        _zcr(x),
        np.abs(np.diff(x)).mean() * MIC_SCALE,
    ])
