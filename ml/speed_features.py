"""Speed-aware numbers: the textbook fault signals, from the same 1 s of vibration.

A spinning fan shakes at its running speed (1x). An unbalanced fan shakes MORE at 1x;
a misaligned shaft adds a strong peak at twice the speed (2x). The 16 numbers the chip
computes today have no frequencies in them at all, so they can't see this directly.

Five new numbers, from one FFT of the 1 s window (1,000 readings, 1 Hz steps):

  spd_hz    the running speed, ESTIMATED from the vibration: the f0 between SPD_LO and
            SPD_HI Hz with the most power at f0 + 2 f0 + 3 f0 (so a strong 2x peak
            doesn't fool it). Our fan has no speed sensor, so nothing else is used.
  amp1      strength at 1x (g)
  amp2      strength at 2x (g)
  ratio21   amp2 / amp1: misalignment raises it. A ratio, so it hardly depends on speed
  harm      share of all vibration power that sits in the 1x, 2x and 3x peaks

On the ESP32-S3 this is one 1,024-point FFT (esp-dsp, well under 1 ms) plus a short
search: about 0.2 mJ, under 0.1% of a window's 225 mJ, so the energy model is unchanged.

MaFaulDa's speed sensor (in the window index) is used ONLY to check spd_hz
(check_speed), never as an input.
"""
import numpy as np
import pandas as pd

from sim_features import ACC_SCALE

SPEED_FEATURES = ["spd_hz", "amp1", "amp2", "ratio21", "harm"]
FS = 1000          # vibration readings per second (fan_config.h ACC_HZ)
SPD_LO, SPD_HI = 8.0, 70.0      # where a fan's running speed can be (MaFaulDa: 12-62 Hz)
BAND = 1                         # +- bins around a peak that count as the peak
EPS = 1e-12


def power_spectrum(acc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """acc: int16 (N, 3) raw counts. Power per frequency (g^2), all 3 axes added, with a
    Hann window so a peak between two bins doesn't leak far. Returns (freqs, power)."""
    x = acc.astype(np.float64) * ACC_SCALE
    x = x - x.mean(axis=0)
    win = np.hanning(len(x))[:, None]
    spec = np.abs(np.fft.rfft(x * win, axis=0)) ** 2
    scale = 2.0 / (len(x) * (win[:, 0] ** 2).sum())   # Parseval: a sine of amplitude A gives A^2/2 per peak
    return np.fft.rfftfreq(len(x), 1.0 / FS), spec.sum(axis=1) * scale


def _peak(freqs, power, f):
    """Power in the peak at f (the bins within BAND of it); 0 above the top frequency."""
    if f > freqs[-1]:
        return 0.0
    k = int(round(f / (freqs[1] - freqs[0])))
    return float(power[max(k - BAND, 0):k + BAND + 1].sum())


def estimate_speed(freqs, power) -> float:
    """The f0 in [SPD_LO, SPD_HI] with the most power at 1x + 2x + 3x, refined between
    bins with a parabola through the 1x peak."""
    step = freqs[1] - freqs[0]
    cands = freqs[(freqs >= SPD_LO) & (freqs <= SPD_HI)]
    score = [_peak(freqs, power, f) + _peak(freqs, power, 2 * f) + _peak(freqs, power, 3 * f) for f in cands]
    k = int(round(cands[int(np.argmax(score))] / step))
    a, b, c = power[k - 1], power[k], power[k + 1]
    shift = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    return float((k + np.clip(shift, -0.5, 0.5)) * step)


def window_features(acc: np.ndarray) -> np.ndarray:
    """The 5 speed-aware numbers of one window (acc: int16 (N, 3) raw counts)."""
    freqs, power = power_spectrum(acc)
    f0 = estimate_speed(freqs, power)
    p1, p2, p3 = (_peak(freqs, power, h * f0) for h in (1, 2, 3))
    amp1, amp2 = np.sqrt(2 * p1), np.sqrt(2 * p2)
    total = power[freqs >= 1.0].sum()
    return np.array([f0, amp1, amp2, amp2 / (amp1 + EPS), (p1 + p2 + p3) / (total + EPS)])


def table(vib: np.ndarray, ids=None) -> pd.DataFrame:
    """vib: int16 (windows, N, 3). One row per window: id and the 5 numbers."""
    rows = np.array([window_features(w) for w in vib])
    out = pd.DataFrame(rows, columns=SPEED_FEATURES)
    out.insert(0, "id", np.arange(len(vib)) if ids is None else np.asarray(ids))
    return out


def check_speed(feats: pd.DataFrame, index: pd.DataFrame, tol_hz: float = 1.0) -> dict:
    """How often the estimated speed is right, against MaFaulDa's speed sensor.
    'double' / 'half' count the classic mistakes (picking 2x or 0.5x)."""
    d = feats.merge(index[["id", "speed_hz"]], on="id")
    err = d["spd_hz"] - d["speed_hz"]
    return {"within_tol": float((err.abs() <= tol_hz).mean()),
            "double": float(((d["spd_hz"] - 2 * d["speed_hz"]).abs() <= tol_hz).mean()),
            "half": float(((d["spd_hz"] - d["speed_hz"] / 2).abs() <= tol_hz).mean()),
            "median_abs_err_hz": float(err.abs().median())}
