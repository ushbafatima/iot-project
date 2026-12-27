# Learn to Offload: fan health monitor

CS-335 Internet of Things, BESE-14AB, Fall 2026.
Team: Danish Sohail, Ushba Fatima, Anoosheh Arshad, Ahmed Afzal.

**Watch the simulation online:** https://ushbafatima.github.io/iot-project/results/mafaulda/simulation_viewer.html

## The idea

A small chip (ESP32 S3) on a fan checks its health every second and names its state. Sending everything to a laptop over Wi-Fi is accurate but costs a lot of battery, so the chip climbs a **help ladder** only as far as it needs to:

1. **Vibration** (cheapest): a model on the chip decides from 12 vibration numbers.
2. **Sound:** if it's unsure, the chip listens with a microphone for 0.25 s, and a second model decides from 16 numbers.
3. **Laptop** (most expensive): if it's still unsure, the chip sends the 16 numbers over MQTT, and a Random Forest on the laptop answers.

The two "unsure" lines (**t** and **u**) are **learned** from data: they trade energy against mistakes. We compare five versions:

| Version | How it decides |
|---|---|
| V1 | Chip only (vibration) |
| V2 | Always ask the laptop |
| V3 | Chip, then the laptop if unsure (no microphone) |
| V4 | The full ladder, fixed lines t = u = 0.80 |
| **V5** | **The full ladder, learned t and u (our method)** |

## Results (software proof on a public dataset)

On MaFaulDa (579 real machine recordings, turned into what our sensors would record), tested only on recordings the models never saw, 10 repeats:

| Version | Accuracy (macro F1) | Energy per check (mJ) | Asks the laptop |
|---|---|---|---|
| V1 | 0.850 ± 0.006 | 225 | 0% |
| V2 | 0.849 ± 0.008 | 375 | 100% |
| V3 | 0.853 ± 0.008 | 247 | 15% |
| V4 | 0.928 ± 0.006 | 238 | 2% |
| **V5** | **0.954 ± 0.007** | **247** | **1%** |
| Reference: always send everything | 0.957 ± 0.005 | 443 | 100% |

- **V5 is almost as accurate as sending everything, for about 44% less energy.**
- Always asking the laptop (V2) is no better than the chip alone: the gain comes from **more information (the microphone)**, not a bigger computer.
- **Alerts** (the chip's own 3-in-a-row rule): V5 catches every fault in about 3 s, with the fewest false alarms (0.8 per 100 healthy seconds).
- **Full-system simulation:** a virtual board talks to the real laptop server over real MQTT and gives exactly the same numbers. With the laptop switched off, V5 keeps working and V2 stops.

Everything, with the checks fixed in advance and every limit stated: [results/mafaulda/RESULTS.md](results/mafaulda/RESULTS.md) and [SIMULATION.md](results/mafaulda/SIMULATION.md). To see the system run, open the [simulation online](https://ushbafatima.github.io/iot-project/results/mafaulda/simulation_viewer.html), or open [results/mafaulda/simulation_viewer.html](results/mafaulda/simulation_viewer.html) in a browser.

## What's in the repo

| Folder | What it is |
|---|---|
| [`firmware/`](firmware/README.md) | The ESP32 S3 sketch, and **how to build, wire, flash and run** the board with the laptop |
| `laptop/` | The laptop side: the MQTT server (`fog_server.py`), recording, the virtual board, the shared model settings and exporter |
| [`ml/`](ml/README.md) | The software proof (Phases 1 to 4), the model study, the simulation, and the hardware check |
| [`dashboard/`](dashboard/README.md) | The live web dashboard (and the Mosquitto config) |
| `results/` | The reports and graphs, kept in git |
| `docs/` | The project plan: [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md) wins if anything disagrees with it |

## How to run

Install once, from the project folder (Python 3.11 or newer):

```bash
pip install -r requirements.txt
```

| To | Run | Details |
|---|---|---|
| Rebuild the software proof | `python ml/run_all.py` | [ml/README.md](ml/README.md) |
| Run the full-system simulation | `python ml/run_sim.py`, then `python ml/build_viewer.py` | [ml/README.md](ml/README.md) |
| Run the tests | `python -m pytest ml/tests -q` | |
| Watch the board live | open `dashboard/index.html` | [dashboard/README.md](dashboard/README.md) |
| Build and run the hardware | | [firmware/README.md](firmware/README.md) |

The data (`data/`) isn't in git: `python ml/download_mafaulda.py` and `python ml/prepare_mafaulda.py` make it (a Kaggle API key is needed).

## Status

- **Done:** the software proof (Phases 1 to 4), alerts, the model study, the full-system simulation, the C export for the board (checked with a real ESP32 S3 compile: 79% of flash), and the dashboard.
- **Hardware demo (Phase 5):** works live with 3 states (normal, obstruction, off). Setup, findings, how to run the demo and fixes: [docs/HARDWARE_DEMO.md](docs/HARDWARE_DEMO.md).
- **Phase 5 steps:** record our own fan, rerun the proof on it (`python ml/run_all.py --dataset fan`), run the board live, and check it against the software's prediction (`ml/check_hardware.py`). The steps are in [ml/HANDOVER.md](ml/HANDOVER.md).

## Working together

- Work on a branch (`git checkout -b <task>`), push it and open a Pull Request into `main`.
- Ask before changing a file someone else owns (see the Files table in [firmware/README.md](firmware/README.md)).
- Don't commit `.venv/`, `data/`, `logs/`, `models/` or `__pycache__/`: `.gitignore` skips them.
