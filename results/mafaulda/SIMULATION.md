# Full-system simulation on MaFaulDa: results

Last made by `python ml/run_sim.py --train` on 2026-12-22 (26 min). Don't edit by hand: run it again instead.

**What runs.** The virtual ESP32 (`laptop/sim_device.py`, the same ladder, alerts and summaries as the firmware) replays **real MaFaulDa windows** and talks over **real MQTT** (Mosquitto) to the real laptop side (`laptop/fog_server.py`). Scores come from the device's own per window logs.

- **Models:** the project's own (`ml/models.py`: boosted trees on the chip, forests on the laptop), trained without the test group, with t and u learned only on the other groups (`ml/replay_models.py`). The windows played were never seen by the models.
- **Energy:** the same estimates as the software proof (`laptop/energy_model.py`), plus alerts, summaries and a realistic random Wi-Fi delay. A failed offload costs the full 2 s the radio waits.
- **What this is:** a check that the **system** works, not a new accuracy result. The accuracy numbers to quote are the software proof's (`RESULTS.md`, 10 repeats).

## Laptop online: the system works end to end (test group 4)

| Version | Macro F1 | mJ per window | ms per window | Radio messages per 100 windows |
|---|---|---|---|---|
| V1 | 0.843 | 227 | 1001 | 2.9 |
| V2 | 0.872 | 398 | 1244 | 102.8 |
| V3 | 0.879 | 258 | 1046 | 19.6 |
| V4 | 0.961 | 240 | 1055 | 3.5 |
| V5 | 0.977 | 246 | 1084 | 2.8 |

Radio messages include alerts and summaries, so they're a little above the share of windows sent to the laptop.

**Does the system match the software proof?** The same windows, scored both ways (`ml/`: repeat 0 of `run_all.py`):

| Version | F1, simulation | F1, ml/ | Asked the laptop, simulation | Asked the laptop, ml/ |
|---|---|---|---|---|
| V1 | 0.843 | 0.843 | 0% | 0% |
| V2 | 0.872 | 0.872 | 100% | 100% |
| V3 | 0.879 | 0.879 | 17% | 17% |
| V4 | 0.961 | 0.961 | 1% | 1% |
| V5 | 0.977 | 0.977 | 0% | 0% |

Both use the same models and the same learned t and u, so differences come only from the system: the real MQTT round trips, the alert and summary messages, and the device's own float32 arithmetic.

## Laptop offline: what each version does without it

Wi-Fi and MQTT still work, but nobody answers. Each offload waits the full 2 s (radio on), then the device keeps its own answer. A window with no answer at all counts as wrong.

| Version | F1 online | F1 offline | No answer at all | Offloads that failed | mJ online | mJ offline |
|---|---|---|---|---|---|---|
| V1 | 0.843 | 0.843 | 0% | 0% | 227 | 227 |
| V2 | 0.872 | 0.000 | 100% | 100% | 398 | 1301 |
| V3 | 0.879 | 0.843 | 0% | 17% | 258 | 409 |
| V4 | 0.961 | 0.961 | 0% | 1% | 240 | 248 |
| V5 | 0.977 | 0.977 | 0% | 0% | 246 | 248 |

## Fault story: time to detect and false alarms

Every test group plays the story `normal:15,imbalance:40,normal:15,misalignment:40,normal:15` (windows of about 1 s), with models that never saw that group: 5 stories per version, 225 healthy windows (about 4 minutes of healthy running) in all, the same windows for every version. Alerts use the device's own rule (3 windows in a row must agree), so the fastest possible detection is about 3 s. The first part of each story counts the start-up: the device starts knowing nothing.

| Version | Faults detected | Mean time to detect (s) | Slowest (s) | False alarms (in 225 healthy windows) | Wrong fault named |
|---|---|---|---|---|---|
| V1 | 24 of 25 | 4.8 | 13.1 | 4 | 2 |
| V2 | 21 of 25 | 5.4 | 10.1 | 10 | 2 |
| V3 | 23 of 25 | 4.8 | 14.5 | 8 | 1 |
| V4 | 24 of 25 | 4.4 | 13.7 | 4 | 1 |
| V5 | 25 of 25 | 4.2 | 13.6 | 3 | 1 |

- **False alarm:** an alert naming a fault while the fan is really normal.
- **Wrong fault named:** an alert naming the wrong fault while the fan really has one.
- Only a few minutes of healthy running exist (normal is the rarest class), so the false alarm counts are small numbers: they compare versions, not a rate to quote per day.
