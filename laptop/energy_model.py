"""Energy model for the software phase.

These are ESTIMATES from the ESP32 S3, MPU6050 and MAX4466 datasheets, not measurements.
In the hardware phase, the INA219 measures the real values. Put them here and run the
simulator again, so the software and hardware results can be compared.

Charge is in mA x seconds. Energy in mJ = charge x VOLTS.
"""
VOLTS = 5.0

I_ACTIVE = 45.0        # mA: S3 awake and sampling, WiFi connected in modem sleep, MPU6050 on
T_ACCEL = 1.00         # s: one vibration window (step 1, always)

I_MIC = 45.5           # mA: same as active plus the mic board (about 0.5 mA)
T_MIC = 0.30           # s: 50 ms warm up + 0.25 s of sound (step 2)

I_TX = 300.0           # mA: WiFi radio sending
T_TX = 0.05            # s: one MQTT message
I_RX = 100.0           # mA: radio awake, waiting for the laptop's answer
T_WAIT = 0.15          # s: typical round trip on a phone hotspot (the simulator adds jitter)


def window_charge(used_mic, offloaded, wait_s=T_WAIT):
    """Charge (mA s) and time (s) for one window, not counting alerts and summaries.
    An offload costs the same with 12 numbers (v2, v3) or 16 (v4, v5)."""
    q, t = I_ACTIVE * T_ACCEL, T_ACCEL
    if used_mic:
        q += I_MIC * T_MIC
        t += T_MIC
    if offloaded:
        q += I_TX * T_TX + I_RX * wait_s
        t += T_TX + wait_s
    return q, t


def report_charge():
    """Charge (mA s) and time (s) for one small message (an alert or a summary)."""
    return I_TX * T_TX, T_TX
