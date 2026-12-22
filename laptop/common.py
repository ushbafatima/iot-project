# Shared names. Keep LABELS in the same order as firmware/fan_monitor/fan_config.h
LABELS = ["normal", "imbalance", "obstruction", "blocked", "off"]

ACC_FEATURES = [
    "sd_x", "sd_y", "sd_z",
    "p2p_x", "p2p_y", "p2p_z",
    "zcr_x", "zcr_y", "zcr_z",
    "mag_sd", "mag_p2p", "mag_jerk",
]
MIC_FEATURES = ["mic_rms", "mic_p2p", "mic_zcr", "mic_diff"]
FEATURES = ACC_FEATURES + MIC_FEATURES

FIRMWARE_DIR = "../firmware/fan_monitor"

# fan/summary always has one count per fan label (5 slots), whatever the data.
# Replay data with fewer labels (MaFaulDa has 3) leaves the last slots at 0.
N_SLOTS = len(LABELS)


def load_labels(folder="models"):
    """Label names for a models (or logs) folder: its labels.json if there, else the fan's 5 LABELS.

    Replay mode keeps its own models folder (e.g. models/mafaulda) with a labels.json, so the
    names come with the data and a misalignment is never shown as "obstruction".
    """
    import json
    import os
    path = os.path.join(folder, "labels.json")
    if not os.path.exists(path):
        return list(LABELS)
    with open(path) as fh:
        names = [str(n) for n in json.load(fh)]
    if not 1 <= len(names) <= N_SLOTS:
        raise SystemExit(f"{path} has {len(names)} labels; it must have 1 to {N_SLOTS}.")
    return names


def count_columns(names):
    """Column names for the 5 count slots of a summary: n_<label>, then n_unused<k> for empty slots."""
    return [f"n_{n}" for n in names] + [f"n_unused{k}" for k in range(len(names), N_SLOTS)]


def find_port():
    """The S3's serial port on Mac, Linux or Windows. Prefers an Espressif USB port (vendor id 0x303A)."""
    from serial.tools import list_ports
    ports = [p for p in list_ports.comports() if p.vid is not None]   # real USB devices only
    s3 = [p for p in ports if p.vid == 0x303A]
    if s3:
        return s3[0].device
    if len(ports) == 1:
        return ports[0].device
    if not ports:
        raise SystemExit("No S3 found. Plug in the USB C cable and close the Arduino Serial Monitor.")
    names = ", ".join(f"{p.device} ({p.description})" for p in ports)
    raise SystemExit(f"Several USB ports: {names}. Pick one, for example:  python record.py COM5")
