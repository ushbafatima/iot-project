# Ushba's task: the live dashboard

**Time:** about 30 to 45 minutes. **Hardware:** none. **Models:** none needed.

You'll finish `laptop/dashboard.py`: a window that shows what the fan monitor is doing.

The edge only talks when it has to, so the dashboard is built from three kinds of messages:

- **alerts:** the decided state changed (3 windows in a row agree)
- **summaries:** sent every N windows (60 on the real board, 10 in fake_s3.py)
- **offloads:** the edge asked the laptop

There is no per window status message.

### The messages (agreed contract, plain comma separated text)

| Topic | Format | Example |
|---|---|---|
| `fan/alert` | `id,cls,conf,step` | `42,1,0.910,3` |
| `fan/summary` | `first,last,version,n,step1,step2,step3,n_normal,n_imbalance,n_obstruction,n_blocked,n_off,fails,msgs,avg_mA,avg_ms` | `1,60,5,60,40,15,5,50,0,10,0,0,0,7,47.20,1310` |
| `fan/features` | `id,n,f1,...,fn` (n = 12 in v2 and v3, 16 in v4 and v5) | `42,16,0.012,...` |
| `fan/verdict` | `id,cls,conf` | `42,1,0.910` |

- `version` is 1 to 5. `step` is 1 vibration, 2 mic, 3 laptop.
- `avg_mA` can be `nan` (no INA219). `float("nan")` reads it fine.
- **Energy per window (mJ) = avg_mA × 5 × avg_ms / 1000.**

**The summary format changed.** The `on_message` parser in `dashboard.py` still reads `mJ` at position 12. In the new format that's `fails`, and the parser drops every summary (it tries `int()` on `avg_mA`). Update the parser to the table above before the rest. Positions: 0 to 3 `first,last,version,n`, 4 to 6 steps, 7 to 11 counts, 12 `fails`, 13 `msgs`, 14 `avg_mA`, 15 `avg_ms`.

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
| `d["alert"]` | The last alert, or `None`: `{"id": 122, "cls": 3, "conf": 0.97, "step": 1, "t": time}`. `cls` indexes `LABELS`: 0 normal, 1 imbalance, 2 obstruction, 3 blocked, 4 off. `step` = who decided that window. |
| `d["summaries"]` | The last 30 summaries, oldest first. Each one should be `{"first": 61, "last": 120, "version": 5, "n": 60, "steps": [40, 15, 5], "counts": [50, 0, 10, 0, 0], "fails": 0, "msgs": 7, "avg_mA": 47.2, "avg_ms": 1310.0, "t": time}`. `steps` = how many windows were decided by vibration, mic, laptop. `counts` = windows per fault. `avg_mA` may be `nan`. `msgs` = radio messages sent. |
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
   - energy per window (`avg_mA * 5 * avg_ms / 1000` mJ, or "n/a" if `math.isnan`)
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
- [ ] `python fake_s3.py --version 1` to `--version 5`: the version shown matches. v3 never shows a mic share.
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
