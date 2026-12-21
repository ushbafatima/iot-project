# Full-system simulation on MaFaulDa: results

Last made by `python ml/run_sim.py --report-only` on 2026-12-21 (0 min). Don't edit by hand: run it again instead.

**What runs.** The virtual ESP32 (`laptop/sim_device.py`, the same ladder, alerts and summaries as the firmware) replays **real MaFaulDa windows** and talks over **real MQTT** (Mosquitto) to the real laptop side (`laptop/fog_server.py`). Scores come from the device's own per window logs.

- **Models:** `laptop/train.py --replay`, trained without the test group (t and u learned on one of the other groups). The windows played were never seen by the models.
- **Energy:** the same estimates as the software proof (`laptop/energy_model.py`), plus alerts, summaries and a realistic random Wi-Fi delay. A failed offload costs the full 2 s the radio waits.
- **What this is:** a check that the **system** works, not a new accuracy result. The accuracy numbers to quote are the software proof's (`RESULTS.md`, 10 repeats).

## Laptop online: the system works end to end (test group 4)

| Version | Macro F1 | mJ per window | ms per window | Radio messages per 100 windows |
|---|---|---|---|---|
| V1 | 0.778 | 229 | 1003 | 5.3 |
| V2 | 0.871 | 393 | 1233 | 102.8 |
| V3 | 0.804 | 256 | 1040 | 21.3 |
| V4 | 0.840 | 249 | 1064 | 10.6 |
| V5 | 0.960 | 291 | 1183 | 23.1 |

Radio messages include alerts and summaries, so they're a little above the share of windows sent to the laptop.

**Does the system match the software proof?** The same windows, scored both ways (`ml/`: repeat 0 of `run_all.py`):

| Version | F1, simulation | F1, ml/ | Asked the laptop, simulation | Asked the laptop, ml/ |
|---|---|---|---|---|
| V1 | 0.778 | 0.749 | 0% | 0% |
| V2 | 0.871 | 0.872 | 100% | 100% |
| V3 | 0.804 | 0.882 | 16% | 28% |
| V4 | 0.840 | 0.935 | 6% | 2% |
| V5 | 0.960 | 0.964 | 20% | 23% |

The two use different model sets (`train.py` trains its trees on fewer groups), so small differences are expected. A fixed rule (V3, V4) can move a lot when the trees change; V5 learns t and u for whatever trees it has.

## Laptop offline: what each version does without it

Wi-Fi and MQTT still work, but nobody answers. Each offload waits the full 2 s (radio on), then the device keeps its own answer. A window with no answer at all counts as wrong.

| Version | F1 online | F1 offline | No answer at all | Offloads that failed | mJ online | mJ offline |
|---|---|---|---|---|---|---|
| V1 | 0.778 | 0.778 | 0% | 0% | 229 | 229 |
| V2 | 0.871 | 0.000 | 100% | 100% | 393 | 1301 |
| V3 | 0.804 | 0.778 | 0% | 16% | 256 | 401 |
| V4 | 0.840 | 0.815 | 0% | 6% | 249 | 303 |
| V5 | 0.960 | 0.878 | 0% | 20% | 291 | 476 |

## Fault story: time to detect and false alarms

Every test group plays the story `normal:15,imbalance:40,normal:15,misalignment:40,normal:15` (windows of about 1 s), with models that never saw that group: 5 stories per version, 225 healthy windows (about 4 minutes of healthy running) in all, the same windows for every version. Alerts use the device's own rule (3 windows in a row must agree), so the fastest possible detection is about 3 s. The first part of each story counts the start-up: the device starts knowing nothing.

| Version | Faults detected | Mean time to detect (s) | Slowest (s) | False alarms (in 225 healthy windows) | Wrong fault named |
|---|---|---|---|---|---|
| V1 | 23 of 25 | 5.5 | 19.1 | 4 | 7 |
| V2 | 21 of 25 | 5.8 | 15.9 | 9 | 3 |
| V3 | 22 of 25 | 4.4 | 9.2 | 6 | 4 |
| V4 | 24 of 25 | 4.7 | 14.6 | 3 | 4 |
| V5 | 25 of 25 | 5.2 | 15.0 | 4 | 3 |

- **False alarm:** an alert naming a fault while the fan is really normal.
- **Wrong fault named:** an alert naming the wrong fault while the fan really has one.
- Only a few minutes of healthy running exist (normal is the rarest class), so the false alarm counts are small numbers: they compare versions, not a rate to quote per day.
