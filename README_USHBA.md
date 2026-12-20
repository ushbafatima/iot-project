# Ushba's task: the live dashboard

**Time:** about 30 minutes. **Hardware:** none.

You'll finish `laptop/dashboard.py`: a window that shows live what the fan monitor is doing. The real ESP32 S3 is with Danish, so you'll test with `fake_s3.py`. It sends exactly the same messages the real board sends, so if your dashboard works with the fake, it works with the real one.

The MQTT part of `dashboard.py` is already done. You only write the `draw()` function at the bottom.

---

## 1. Get the code (5 min)

Danish adds you to the GitHub repo first. Then:

```bash
git clone <repo-url>
cd <repo-folder>
git checkout -b ushba/dashboard
```

## 2. Install (5 min)

**Mac:**

```bash
brew install python mosquitto
cd laptop
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows:**

1. Install Python from python.org. Tick "Add Python to PATH".
2. Install Mosquitto from mosquitto.org/download.
3. In the `laptop` folder:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Run it (3 Terminal windows, all inside `laptop/`)

| Window | Command |
|---|---|
| 1, the broker | Mac: `$(brew --prefix)/sbin/mosquitto -c mosquitto.conf -v`. Windows: `"C:\Program Files\mosquitto\mosquitto.exe" -c mosquitto.conf -v` |
| 2, the fake board | `python fake_s3.py` |
| 3, your dashboard | `python dashboard.py` |

Activate the venv in windows 2 and 3 first. You should see a window that says "Last window: #12 normal" and updates every second. That's the starting point.

---

## 4. The message you get

Each second, one message arrives on `fan/status`. `dashboard.py` already turns it into a dict and keeps the last 60 in `data` (oldest first):

| Key | Meaning | Example |
|---|---|---|
| `id` | window number | 42 |
| `version` | 1 edge only, 2 cloud only, 3 tree 1 + laptop, 4 full ladder | 4 |
| `step` | who decided: 1 board (vibration), 2 board (+ sound), 3 laptop | 3 |
| `cls` | the fault it detected, index into `LABELS` (0 normal, 1 imbalance, 2 obstruction, 3 blocked, 4 off) | 1 |
| `conf` | how sure it was, 0 to 1 | 0.91 |
| `mA` | current drawn, or `nan` if the power meter isn't connected | 85.2 |
| `ms` | how long the window took | 2150 |
| `fail` | 1 if the laptop didn't answer in time | 0 |
| `t` | when it arrived (`time.time()`) | |

---

## 5. What the dashboard must show

Use matplotlib (already installed). Layout is up to you. It must have:

1. **Current status, big:** the fault name of the newest window.
   - Green background or text when it's `normal`.
   - Red for any other fault.
   - Grey with "No data" when nothing has arrived for **5 seconds** (use `time.time() - data[-1]["t"]`). It must not crash when `data` is empty.
2. **Who decided:** the step name from `STEP_NAMES` and the confidence, for example "Laptop, 91% sure". Add "(laptop missed)" when `fail` is 1.
3. **Version:** for example "Version 4".
4. **Offload rate:** the percentage of windows in `data` where `step == 3`.
5. **Current:** the average `mA` over the windows in `data`. Show "n/a" when it's `nan` (check with `math.isnan`).
6. **A chart of the last 60 windows:** `id` on the x axis, `step` on the y axis (1, 2 or 3), colored green for normal and red for faults.

Tip: `fig.add_gridspec` (or `fig.add_subplot(2, 2, 1)` and so on) lets you split the window into a text area and the chart. Since `draw()` clears the figure each time, just redraw everything.

---

## 6. Test checklist

Tick every line before you push.

- [ ] With fake_s3.py running, the fault name matches the last line fake_s3.py printed.
- [ ] The offload rate is close to the "offload rate so far" that fake_s3.py prints. It won't be identical, because yours covers only the last 60 windows.
- [ ] When fake_s3.py moves to a new fault (every 15 windows), the status turns red. When it's back to normal, it turns green.
- [ ] Stop fake_s3.py with Ctrl+C. Within 5 seconds the dashboard shows "No data" and doesn't crash. Start fake_s3.py again and it recovers.
- [ ] Run `python fake_s3.py --nan`. Current shows "n/a" and nothing crashes.
- [ ] Run `python fake_s3.py --version 2`. The offload rate goes to 100% and the version shows 2.
- [ ] Start dashboard.py **before** fake_s3.py. It shows "No data" and then picks up the data.

Take a screenshot of the dashboard while it's running and save it as `laptop/dashboard.png`.

---

## 7. Push it

```bash
git add laptop/dashboard.py laptop/dashboard.png
git commit -m "Live dashboard"
git push -u origin ushba/dashboard
```

Then open a Pull Request on GitHub from `ushba/dashboard` into `main` and tell Danish.

Only change `dashboard.py` (and add the screenshot). Don't edit the other files. If something else looks wrong, write it in the Pull Request description instead.

---

## Stuck?

- **`Connection refused`:** Mosquitto (window 1) isn't running.
- **The dashboard window doesn't update:** make sure fake_s3.py is printing "sent ..." lines.
- **`ModuleNotFoundError`:** activate the venv in that window first.
