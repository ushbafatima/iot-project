"""Make lab recordings look like what our ESP32 would see, and compute the
same simple summary numbers (features) the ESP32 will compute.

The lab data (MaFaulDa) is recorded at 50,000 readings per second with
expensive sensors. Our board can't do that, so we:
  - keep one 3-axis vibration sensor (like the MPU6050 taped to the fan)
  - lower vibration to 1,000 readings per second (what the MPU6050 can do)
  - lower sound to 8,000 readings per second (a realistic ESP32 mic rate)
  - cut the recording into 1 second pieces ("windows")

Features per window (all cheap enough for the ESP32, no FFT needed):
  vibration: for each axis x, y, z -> rms, peak_to_peak, zero_cross, kurtosis  (12 numbers)
  sound:     rms, peak_to_peak, zero_cross, kurtosis                           (4 numbers)
"""
import numpy as np
from scipy import signal

LAB_RATE = 50_000          # MaFaulDa readings per second
VIB_RATE = 1_000           # MPU6050 at 1 kHz
MIC_RATE = 8_000           # ESP32 mic sampling
WINDOW_SECONDS = 1.0

FEATURE_KINDS = ["rms", "p2p", "zcr", "kurt"]
VIB_FEATURES = [f"vib_{axis}_{k}" for axis in "xyz" for k in FEATURE_KINDS]   # 12
MIC_FEATURES = [f"mic_{k}" for k in FEATURE_KINDS]                            # 4
ALL_FEATURES = VIB_FEATURES + MIC_FEATURES                                    # 16


def to_vib_rate(x: np.ndarray) -> np.ndarray:
    """50 kHz -> 1 kHz, filtering first so fast shaking doesn't fold into slow."""
    x = signal.decimate(x, 10, ftype="fir", zero_phase=True)
    return signal.decimate(x, 5, ftype="fir", zero_phase=True)


def to_mic_rate(x: np.ndarray) -> np.ndarray:
    """50 kHz -> 8 kHz (multiply rate by 4/25)."""
    return signal.resample_poly(x, 4, 25)


def summary(x: np.ndarray) -> list[float]:
    """The 4 cheap numbers for one signal piece."""
    x = x - x.mean()
    rms = float(np.sqrt(np.mean(x ** 2)))
    p2p = float(x.max() - x.min())
    zcr = float(np.mean(np.signbit(x[1:]) != np.signbit(x[:-1])))
    kurt = float(np.mean(x ** 4) / rms ** 4) if rms > 0 else 0.0
    return [rms, p2p, zcr, kurt]


def windows_features(vib_xyz: np.ndarray, mic: np.ndarray) -> np.ndarray:
    """Lab-rate signals in, one row of 16 features per 1 s window out.

    vib_xyz: shape (n, 3) at LAB_RATE. mic: shape (n,) at LAB_RATE.
    """
    vib = np.column_stack([to_vib_rate(vib_xyz[:, i]) for i in range(3)])
    snd = to_mic_rate(mic)
    v_len = int(VIB_RATE * WINDOW_SECONDS)
    m_len = int(MIC_RATE * WINDOW_SECONDS)
    n_win = min(len(vib) // v_len, len(snd) // m_len)
    rows = []
    for w in range(n_win):
        v = vib[w * v_len:(w + 1) * v_len]
        s = snd[w * m_len:(w + 1) * m_len]
        row = []
        for i in range(3):
            row += summary(v[:, i])
        row += summary(s)
        rows.append(row)
    return np.array(rows)


def speed_hz(tacho: np.ndarray, rate: int = LAB_RATE) -> float:
    """Rotation speed (turns per second) from the tachometer: one pulse per turn."""
    mid = (tacho.max() + tacho.min()) / 2
    high = tacho > mid
    rising = np.count_nonzero(high[1:] & ~high[:-1])
    return rising / (len(tacho) / rate)
