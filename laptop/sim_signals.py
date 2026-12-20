"""Makes realistic sensor windows for the 40 mm fan, so the whole system can run without hardware.

Vibration: MPU6050, 3 axes, 1,000 samples a second, raw counts at +-4 g (8,192 per g).
Sound: MAX4466 into a 12 bit ADC, 4,000 samples a second, centred near 2,048.

Each fault changes the signals the way it would on a real fan:
  normal       steady spin, small wobble at the turning speed, steady hum
  imbalance    bigger wobble at the turning speed on x and y, hum pulses once per turn
  obstruction  a knock once per turn when a blade hits the strip, loud click in the sound
  blocked      fan slows a little, more turbulence in vibration and hiss in the sound
  off          no spin, only sensor noise

`severity` (0 to 1) sets how strong the fault is. Small values are subtle and easy to confuse
with normal, which is what makes the ladder climb to the mic or the laptop.
"""
import numpy as np

ACC_HZ, ACC_N = 1000, 1000
MIC_HZ, MIC_N = 4000, 1000          # 0.25 s of sound (same as MIC_N in fan_config.h)
G = 8192.0                          # counts per g
BLADES = 7

NORMAL, IMBALANCE, OBSTRUCTION, BLOCKED, OFF = range(5)


class Fan:
    """One simulated fan. Each fan has its own speed and mounting, like two real fans would."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.rpm_hz = self.rng.uniform(80, 92)          # turns per second
        self.tilt = self.rng.normal(0, 0.03, 3)         # how the sensor is taped on
        self.mount = self.rng.uniform(0.8, 1.2)          # how firmly it's taped

    def window(self, fault, severity=None):
        """Returns (accel counts shape (1000, 3), mic counts shape (1000,))."""
        r = self.rng
        if severity is None:
            severity = r.uniform(0.15, 1.0)
        s = severity

        f = self.rpm_hz * r.normal(1, 0.01)
        if fault == BLOCKED:
            f *= 1 - 0.12 * s                            # slows under load
        spinning = fault != OFF

        # ---------- vibration ----------
        t = np.arange(ACC_N) / ACC_HZ
        ph = r.uniform(0, 2 * np.pi)
        acc = np.zeros((ACC_N, 3))
        acc[:, 2] = 1.0                                   # gravity on z
        acc += self.tilt
        noise = 0.004
        if spinning:
            a = 0.010 * self.mount
            if fault == IMBALANCE:
                a += 0.050 * s * self.mount
            acc[:, 0] += a * np.sin(2 * np.pi * f * t + ph)
            acc[:, 1] += a * np.cos(2 * np.pi * f * t + ph)
            acc[:, 2] += 0.3 * a * np.sin(2 * np.pi * 2 * f * t)
            # blade pass (7 x speed) aliases at 1 kHz sampling and the filter weakens it
            bp = 0.004 * np.sin(2 * np.pi * BLADES * f * t + r.uniform(0, 6))
            acc[:, 0] += bp
            acc[:, 2] += 0.5 * bp
            if fault == OBSTRUCTION:
                hits = np.zeros(ACC_N)
                period = ACC_HZ / f
                for k in np.arange(r.uniform(0, period), ACC_N, period):
                    if r.random() < 0.85:
                        hits[int(k)] += r.normal(1, 0.2)
                ring = np.exp(-np.arange(12) / 3.0) * np.sin(np.arange(12) * 1.9)
                knock = np.convolve(hits, ring)[:ACC_N] * 0.03 * s
                acc[:, 0] += knock
                acc[:, 1] += 0.6 * knock
                acc[:, 2] += 0.4 * knock
            if fault == BLOCKED:
                noise += 0.003 * s
        acc += r.normal(0, noise, acc.shape)
        acc_counts = np.clip(np.round(acc * G), -32768, 32767).astype(np.int16)

        # ---------- sound ----------
        tm = np.arange(MIC_N) / MIC_HZ
        snd = np.zeros(MIC_N)
        hiss = 25.0
        if spinning:
            fb = BLADES * f
            amp = 140.0
            if fault == IMBALANCE:
                amp *= 1 + 0.35 * s * np.sin(2 * np.pi * f * tm)
            snd += amp * np.sin(2 * np.pi * fb * tm + r.uniform(0, 6))
            snd += 45.0 * np.sin(2 * np.pi * 2 * fb * tm + r.uniform(0, 6))
            if fault == OBSTRUCTION:
                clicks = np.zeros(MIC_N)
                period = MIC_HZ / f
                for k in np.arange(r.uniform(0, period), MIC_N, period):
                    if r.random() < 0.85:
                        clicks[int(k)] += 1
                burst = r.normal(0, 1, 10) * np.exp(-np.arange(10) / 2.5)
                snd += np.convolve(clicks, burst)[:MIC_N] * 600 * s
            if fault == BLOCKED:
                hiss += 70.0 * s
        snd += r.normal(0, hiss, MIC_N)
        mic_counts = np.clip(np.round(2048 + snd), 0, 4095).astype(np.uint16)
        return acc_counts, mic_counts
