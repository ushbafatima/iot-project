"""Builds the simulation viewer: one web page that replays the full-system simulation window by
window, from files that already exist. Nothing is run again and nothing is made up.
(The report numbers stay in RESULTS.md and SIMULATION.md.)

What it reads:
  laptop/logs/simulation/...            what the virtual ESP32 did, window by window (run_sim.py)
  data/windows/mafaulda_windows.npz     the real MaFaulDa windows it played (vibration and sound)
  laptop/models/replay_mafaulda/...     the models it used (to show each tree's confidence)
  results/mafaulda/simulation_story_scenario.txt   the fault story that was played

Every log row is matched to the exact window the simulator played (sim_device.py plays each
fault's windows in file order, from the start, for every version). The match is CHECKED: the
true fault must agree, and tree 1's confidence and the laptop's answer recomputed here must
agree with what the device logged. If anything disagrees, it stops.

Run (from the project folder):
    python ml/build_viewer.py

Writes results/mafaulda/simulation_viewer.html (open it in any browser, no internet needed).
"""
import base64
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import paths
from score_sim import load_logs, score_story

from replay_data import Windows                     # laptop/ (paths adds it)
import energy_model as E

LOGS = paths.LAPTOP_DIR / "logs" / "simulation"
MODELS = paths.LAPTOP_DIR / "models" / "replay_mafaulda"
NPZ = paths.DATA_DIR / "windows" / "mafaulda_windows.npz"
INDEX = paths.DATA_DIR / "windows" / "mafaulda_index.csv"
REPORT = paths.report_dir("mafaulda")
TEMPLATE = paths.ML_DIR / "viewer" / "template.html"
OUT = REPORT / "simulation_viewer.html"

ONLINE_GROUP = 4                                    # run_sim.py's default --test-group
VIB_EVERY = 5                                       # 1000 vibration readings -> 200 shown per axis
MIC_BUCKET = 5                                      # 1000 sound readings -> 200 (min, max) pairs
COUNTS_PER_G = 8192
LOG_COLS = ["id", "step", "cls", "conf", "mJ", "ms", "msgs", "fail", "alert"]


# ---------- which window each log row played ----------

def play_order(W: Windows, group: int, plan: list[tuple[int, int]]) -> np.ndarray:
    """The npz index of every window sim_device.py plays for one version, in order.
    Same rule as sim_device.next_window: each fault's windows in file order, from the start."""
    test = W.indices([group])
    pool = {k: test[W.label[test] == k] for k in range(len(W.names))}
    nxt = {k: 0 for k in pool}
    out = []
    for fault, n in plan:
        for _ in range(n):
            out.append(pool[fault][nxt[fault] % len(pool[fault])])
            nxt[fault] += 1
    return np.array(out)


def parse_plan(text: str, names: list[str]) -> list[tuple[int, int]]:
    plan = []
    for item in text.strip().split(","):
        name, n = item.split(":")
        plan.append((names.index(name.strip()), int(n)))
    return plan


def tree_outputs(models: Path, X: np.ndarray) -> dict:
    """Class and confidence of every model the ladder can use, for each window (features X)."""
    out = {}
    for key, name, n in (("t1", "tree1", 12), ("t2", "tree2", 16), ("l12", "rf12", 12), ("l16", "rf16", 16)):
        m = joblib.load(models / f"{name}.joblib")
        P = m.predict_proba(X[:, :n])
        out[key + "k"] = m.classes_[P.argmax(1)].astype(int)
        out[key + "c"] = P.max(1)
    return out


def check_match(name: str, v: int, d: pd.DataFrame, truth: np.ndarray, outs: dict) -> None:
    """Stops if the logs and the recomputed windows disagree anywhere."""
    if len(d) != len(truth):
        raise SystemExit(f"{name} V{v}: {len(d)} log rows but {len(truth)} windows in the plan.")
    if (d["truth"].to_numpy() != truth).any():
        raise SystemExit(f"{name} V{v}: the true fault doesn't match the replayed windows.")
    s1 = (d["step"] == 1).to_numpy() & (v != 2)
    if (np.abs(d["conf"].to_numpy()[s1] - outs["t1c"][s1]) > 6e-4).any():
        raise SystemExit(f"{name} V{v}: tree 1's confidence doesn't match the log.")
    s3 = (d["step"] == 3).to_numpy() & (d["fail"] == 0).to_numpy()
    lap = outs["l12k"] if v in (2, 3) else outs["l16k"]
    if (d["cls"].to_numpy()[s3] != lap[s3]).any():
        raise SystemExit(f"{name} V{v}: the laptop's answer doesn't match the log.")


# ---------- one scenario ----------

def scenario(W: Windows, key: str, title: str, folder: Path, group: int, plan, online: bool) -> dict:
    df, _ = load_logs(folder)
    order = play_order(W, group, plan)
    feats = W.features(order)
    outs = tree_outputs(MODELS / f"test_group{group}", feats)
    truth = W.label[order]
    versions = {}
    for v in range(1, 6):
        d = df[df["version"] == v].sort_values("id").reset_index(drop=True)
        check_match(key, v, d, truth, outs)
        versions[f"V{v}"] = {
            "t": float(d["t"].iloc[0]), "u": float(d["u"].iloc[0]),
            # logs from before the alert column existed have no alerts: None, never a guess
            **{c: (np.round(d[c].to_numpy(), 3).tolist() if c in d.columns else None) for c in LOG_COLS},
        }
    story = None
    if key.startswith("story"):
        s = score_story(df)
        story = {v: {k: (None if pd.isna(x) else float(x)) for k, x in row.items()}
                 for v, row in s.iterrows()}
    return {
        "key": key, "title": title, "group": group, "online": online,
        "plan": [[W.names[k], n] for k, n in plan],
        "windows": order.tolist(), "truth": truth.tolist(),
        "trees": {k: np.round(x, 3).tolist() for k, x in outs.items()},
        "versions": versions, "story": story,
    }


# ---------- the real windows (waveforms and the 16 numbers) ----------

def pack_windows(W: Windows, idx: np.ndarray) -> dict:
    """Waveforms of the windows used, made small for the page: vibration every 5th reading
    (in g, mean removed so gravity doesn't hide the shaking), sound as min/max per 5 readings
    (ADC counts around the 2048 centre). Stored as int8 with one scale per signal."""
    vib = W.vib[idx].astype(np.float32) / COUNTS_PER_G               # (n, 1000, 3) in g
    vib = vib - vib.mean(axis=1, keepdims=True)
    vib = vib[:, ::VIB_EVERY, :]                                      # (n, 200, 3)
    mic = W.mic[idx].astype(np.float32) - 2048.0
    mic = mic.reshape(len(idx), -1, MIC_BUCKET)
    mic = np.stack([mic.min(2), mic.max(2)], axis=2)                  # (n, 200, 2)
    vs, ms = float(np.abs(vib).max()), float(np.abs(mic).max())
    v8 = np.clip(np.round(vib / vs * 127), -127, 127).astype(np.int8).transpose(0, 2, 1)   # (n, 3, 200)
    m8 = np.clip(np.round(mic / ms * 127), -127, 127).astype(np.int8).transpose(0, 2, 1)   # (n, 2, 200)
    feats = W.features(idx)
    return {
        "vib": base64.b64encode(v8.tobytes()).decode(), "vib_scale": vs, "vib_n": v8.shape[2],
        "mic": base64.b64encode(m8.tobytes()).decode(), "mic_scale": ms, "mic_n": m8.shape[2],
        "feats": np.round(feats, 5).tolist(),
        "feat_mean": feats.mean(0).tolist(), "feat_sd": (feats.std(0) + 1e-12).tolist(),
    }


def window_info(idx: np.ndarray) -> dict:
    ix = pd.read_csv(INDEX).set_index("id").loc[idx]
    return {"recording": ix["recording"].tolist(), "severity": ix["severity"].astype(str).tolist(),
            "speed_hz": ix["speed_hz"].round(2).tolist()}


# ---------- the energy model ----------

def energy_numbers() -> dict:
    return {"volts": E.VOLTS, "i_active": E.I_ACTIVE, "t_accel": E.T_ACCEL, "i_mic": E.I_MIC,
            "t_mic": E.T_MIC, "i_tx": E.I_TX, "t_tx": E.T_TX, "i_rx": E.I_RX, "t_wait": E.T_WAIT,
            "timeout": 2.0}


# ---------- main ----------

def main():
    W = Windows(str(NPZ))
    names = W.names
    story_text = (REPORT / "simulation_story_scenario.txt").read_text().strip()
    story_plan = parse_plan(story_text, names)
    online_plan = [(k, int(((W.group == ONLINE_GROUP) & (W.label == k)).sum())) for k in range(len(names))]

    scenarios = []
    for g in range(5):
        folder = LOGS / "fault_story" / f"test_group{g}"
        if folder.exists():
            scenarios.append(scenario(W, f"story{g}", f"Faults appear, test {g + 1} of 5", folder, g, story_plan, True))
    for name, online in (("online", True), ("offline", False)):
        folder = LOGS / f"laptop_{name}"
        if folder.exists():
            scenarios.append(scenario(W, name, f"Laptop {name}, test group {ONLINE_GROUP} (every window)",
                                      folder, ONLINE_GROUP, online_plan, online))
    if not scenarios:
        raise SystemExit(f"No simulation logs in {LOGS}. Run python ml/run_sim.py first.")

    # every window used anywhere, stored once; scenarios point at it
    used = np.unique(np.concatenate([np.array(s["windows"]) for s in scenarios]))
    pos = {int(i): k for k, i in enumerate(used)}
    for s in scenarios:
        s["windows"] = [pos[int(i)] for i in s["windows"]]

    data = {
        "labels": names,
        "scenarios": scenarios,
        "windows": pack_windows(W, used) | window_info(used),
        "energy": energy_numbers(),
        "feature_names": ["sd x", "sd y", "sd z", "p2p x", "p2p y", "p2p z", "zcr x", "zcr y", "zcr z",
                          "mag sd", "mag p2p", "mag jerk", "mic rms", "mic p2p", "mic zcr", "mic diff"],
    }
    html = TEMPLATE.read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    OUT.write_text(html.replace("__DATA__", payload), encoding="utf-8")
    print(f"{len(scenarios)} scenarios, {len(used)} real windows, every log row matched to its window.")
    print(f"Saved {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
