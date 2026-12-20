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


def find_port():
    import glob
    ports = (glob.glob("/dev/cu.usbmodem*") + glob.glob("/dev/cu.usbserial*")
             + glob.glob("/dev/cu.wchusbserial*") + glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))
    if not ports:
        raise SystemExit("No S3 found. Plug in the USB C cable and close the Arduino Serial Monitor.")
    return ports[0]
