# Ushba's task: the live dashboard

**Time:** about 30 to 45 minutes. **Hardware:** none. **Models:** none needed.

You'll finish `laptop/dashboard.py`: a window that shows what the fan monitor is doing.

The edge only talks when it has to, so the dashboard is built from three kinds of messages:

- **alerts:** the fan's state changed
- **summaries:** sent every N windows
- **offloads:** the edge asked the laptop

You'll test with `fake_s3.py`. It sends exactly the same messages as the real edge, and answers its own offloads like the laptop would.

The MQTT part of `dashboard.py` is done. You only write the `draw()` function at the bottom.

---

## 1. Get the code

```bash
git checkout main
git pull
git checkout -b ushba/dashboard
```

## 2. Install

**Mac:**

```bash
brew install python mosquitto
cd laptop
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows:**

1. Install Python 3.9 or newer from python.org. Tick "Add Python to PATH".
2. Install Mosquitto from mosquitto.org/download.
3. In the `laptop` folder:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Run it (3 terminals, all inside `laptop/`)

| Terminal | Command |
|---|---|
| 1, the broker | Mac: `$(brew --prefix)/sbin/mosquitto -c mosquitto.conf -v`. Windows: `"C:\Program Files\mosquitto\mosquitto.exe" -c mosquitto.conf -v` |
| 2, the fake edge | `python fake_s3.py` |
| 3, your dashboard | `python dashboard.py` |

Activate the venv in terminals 2 and 3 first. You should see a window saying "Fan is normal (since window 3)". That's the starting point.

fake_s3.py runs 5 windows a second (the real edge does about 1) and sends a summary every 10 windows, so you see changes quickly. The fault changes every 40 windows.

---

## 4. What `draw(fig, d)` receives

`d` is a copy of everything the dashboard knows:

| Key | What it is |
|---|---|
| `d["alert"]` | The last alert, or `None`: `{"id": 122, "cls": 3, "conf": 0.97, "t": time}`. `cls` indexes `LABELS`: 0 normal, 1 imbalance, 2 obstruction, 3 blocked, 4 off. |
| `d["summaries"]` | The last 30 summaries, oldest first. Each one is `{"first": 61, "last": 120, "version": 4, "n": 60, "steps": [40, 15, 5], "counts": [50, 0, 10, 0, 0], "mJ": 15800.0, "fails": 0, "msgs": 7, "t": time}`. `steps` = how many windows were decided by vibration, mic, laptop. `counts` = windows per fault. `mJ` = total energy (may be `nan`). `msgs` = radio messages sent. |
| `d["offloads"]` | The last 10 offloads, oldest first: `{"id": 117, "n": 16, "t": time, "cls": 2, "conf": 0.88}`. `cls` and `conf` are `None` until the laptop answers. |
| `d["last_heard"]` | `time.time()` of the last message of any kind, or `None` |

---

## 5. What the dashboard must show

Use matplotlib. Layout is up to you. It must have:

1. **Fan state, big**, from `d["alert"]`:
   - the fault name: green for normal, red for any other fault
   - "since window N"
   - grey "Waiting for the first alert" when it's `None`
2. **Last heard:** seconds since `d["last_heard"]`. Show it as calm information, not an error. Silence means the edge is deciding by itself, which is the point of the project.
3. **Latest summary**, from the last item in `d["summaries"]`:
   - the version
   - the windows it covers
   - % decided by vibration / mic / laptop
   - energy per window (`mJ / n`, or "n/a" if `math.isnan`)
   - radio messages per 100 windows (`100 * msgs / n`)
4. **Recent offloads:** the last 5, as "window 117 → obstruction (88%)". Show "waiting for laptop..." while `cls` is `None`.
5. **A chart over the summaries:** x = `last`, y = % sent to the laptop. Bonus: energy per window on a second y axis.

Tips:
- `fig.add_gridspec(2, 3)` lets you split the window into boxes.
- `draw()` clears the figure each time, so just redraw everything.
- Handle empty lists: before the first summary, `d["summaries"]` is `[]`.

---

## 6. Test checklist

Tick every line before you push.

- [ ] The fan state matches the last "ALERT" line fake_s3.py printed, and turns red for faults and green for normal.
- [ ] The summary numbers match the last "SUMMARY" line fake_s3.py printed (laptop % and mJ per window).
- [ ] Offloads appear, and get their answer a moment later.
- [ ] `python fake_s3.py --nan`: energy shows "n/a" and nothing crashes.
- [ ] `python fake_s3.py --version 2`: the laptop share goes to 100% and the chart shows it.
- [ ] Stop fake_s3.py with Ctrl+C: the dashboard keeps showing the last state, the "last heard" time keeps counting up, and nothing crashes. Start it again and it updates.
- [ ] Start dashboard.py **before** fake_s3.py: it shows "Waiting for the first alert", then picks up the data.

Save a screenshot as `laptop/dashboard.png`.

**Optional, with the real simulator.** Run Danish's steps in README.md Phase 1:
1. `python generate_data.py`
2. `python train.py --data "data/sim_*.csv"`
3. `python fog_server.py`
4. `python sim_device.py --summary 10`

Then type `2` in sim_device.py to put an obstruction on the simulated fan, and watch the dashboard.

---

## 7. Push it

```bash
git add laptop/dashboard.py laptop/dashboard.png
git commit -m "Live dashboard"
git push -u origin ushba/dashboard
```

Then open a Pull Request from `ushba/dashboard` into `main` on GitHub.

Only change `dashboard.py` (and add the screenshot). If something else looks wrong, write it in the Pull Request.

## Stuck?

- **`Connection refused`:** Mosquitto (terminal 1) isn't running.
- **Nothing updates:** check fake_s3.py is printing lines.
- **`ModuleNotFoundError`:** activate the venv in that terminal.
