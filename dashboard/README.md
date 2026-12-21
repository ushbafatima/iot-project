# Live dashboard

One page, `index.html`, that shows what the fan monitor is doing, live, in the browser. It listens to the same MQTT messages the laptop gets from the board. Nothing to install, and nothing loaded from the internet, so it works on a phone hotspot.

## What it shows (and why only this)

The board talks over Wi-Fi only when it has to, because every message costs battery (about 75 mJ, a third of a whole window's check). So the page shows exactly what the board sends, from `firmware/fan_monitor/fan_monitor.ino` and `net.h`:

| Panel | Comes from | How often |
|---|---|---|
| The fan right now (big, green or red) | `fan/alert`: the decided state changed, after 3 windows in a row agree | only when the state changes |
| On the board, battery and Wi-Fi, how the chip decided, what it saw, both charts | `fan/summary` | every 60 windows by default (`s60`), about once a minute |
| Questions to the laptop | `fan/features` (the board asks) and `fan/verdict` (`fog_server.py` answers) | only when the chip is unsure |
| Alerts | `fan/alert` | when the state changes |

- **Silence is normal.** Between summaries the board decides alone and sends nothing.
- **No power meter?** Without the INA219 the board sends `nan` for the current, so battery shows "–".
- **The board doesn't announce its version.** It shows up in each summary. When you press V1–V5, the page sends `v1`…`v5` on `fan/cmd` (the same as typing it in `fog_server.py`); the board sends a summary right away and switches, so the next summary confirms it.
- Only V1–V5 are buttons. The board also accepts `r` (record mode, which stops monitoring) and others: type those in `fog_server.py` if you ever need them.

## Run it (demo day)

The board reaches Mosquitto on port 1883 over the hotspot (`MQTT_HOST` in `fan_config.h` must be this laptop's IP). The browser needs a WebSocket port on the **same** Mosquitto, so start Mosquitto with `dashboard/mosquitto.conf` (port 1883 for the board, plus 9001 for the page). It's the project's one Mosquitto config.

1. Stop any Mosquitto that is already running (it holds port 1883). If it was installed as a Windows service, in an admin PowerShell: `net stop mosquitto`.
2. From the project folder:
   ```powershell
   & "C:\Program Files\mosquitto\mosquitto.exe" -c dashboard\mosquitto.conf -v
   ```
3. Start the laptop side as usual (`fog_server.py`, see `ml/HANDOVER.md` Step 4).
4. Open `dashboard/index.html` in Chrome or Edge (double-click works). The dot turns green when it's connected.

Options in the address bar, after `index.html`:

- `?labels=mafaulda` names the 3 MaFaulDa states (for the simulation) instead of our fan's 5
- `?ws=ws://192.168.1.20:9001` to watch from another computer on the hotspot

## Try it without the board

With Mosquitto started as above, from `laptop/`:

```powershell
python fake_s3.py --summary 10      # Danish's fake board: the real message formats, fast
```

or the full simulation (`ml/run_sim.py`), and open the page with `?labels=mafaulda`.
