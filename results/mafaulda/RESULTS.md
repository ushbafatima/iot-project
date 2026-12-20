# Software proof on MaFaulDa: results

Made by `python ml/run_all.py` on 2026-12-21 (4 min). Don't edit by hand: run it again instead.

- **Main test:** train on 4 groups, test on the 5th, every group once. Repeated **10 times** with different splits and model randomness. Numbers are **mean ± standard deviation** over the repeats.
- **Fixed between repeats:** the windows, including the sensor noise added in Phase 1.
- **Energy:** estimated from the part specs (`laptop/energy_model.py`), not measured.
- **Settings:** V3 threshold 0.80; V4 lam 1500 mJ per mistake.
- **`V2 + mic (ref)`:** software-only reference (always listen, always send). It shows the best accuracy possible; it isn't a firmware version and isn't in the checks.

## Phase 1: data

- 579 recordings → 2895 windows of 1 s (vibration 1,000 × 3 at 1 kHz, sound 0.25 s at 4 kHz)
- Clipped readings: vibration 0.000%, sound 0.072%

## Phase 2: can the ladder work? (split 0)

- **PASS**: Tree 1 is sometimes unsure. 20.0% unsure (need 5% to 60%)
- **PASS**: Tree 1 is wrong more often when unsure. wrong 52.4% when unsure vs 8.8% when sure (6.0x, need 2x)
- **PASS**: Asking for help fixes unsure windows. right on unsure windows: tree 1 47.6%, tree 2 78.2%, laptop 91.5%

![Phase 2](phase2_sure_vs_wrong.png)

## Phase 4: every version (main test)

| Version | Macro F1 | mJ per window | % decided by vibration / mic / laptop | Wi-Fi messages per 100 windows |
|---|---|---|---|---|
| V1 | 0.720 ± 0.012 | 225 ± 0 | 100 / 0 / 0 | 0.0 |
| V2 | 0.849 ± 0.008 | 375 ± 0 | 0 / 0 / 100 | 100.0 |
| V2 + mic (ref) | 0.957 ± 0.005 | 443 ± 0 | 0 / 0 / 100 | 100.0 |
| No-mic | 0.793 ± 0.019 | 256 ± 4 | 79 / 0 / 21 | 20.8 |
| V3 | 0.823 ± 0.017 | 243 ± 2 | 79 / 18 / 3 | 2.7 |
| V4 | 0.918 ± 0.015 | 275 ± 4 | 64 / 19 / 17 | 16.7 |

![Main graph](main_graph.png)

![Which step decided](steps.png)

## Success checks (docs/PROJECT_PLAN.md section 5)

| Claim | PASS in |
|---|---|
| V4 is accurate enough | 10 of 10 repeats |
| V4 saves energy | 10 of 10 repeats |
| The sound step helps | 10 of 10 repeats |
| Learning helps | 3 of 10 repeats |

**Learning helps, in detail.** V4 is compared with the fixed rule's line (V3 at every threshold) at the same energy and at the same accuracy. PASS needs at least +0.01 F1 at the same energy, or at least 5% less energy at the same accuracy.

- F1 gained at the same energy: 0.005 ± 0.008
- Energy saved at the same accuracy: 1.6% ± 3.6%
- No fixed threshold is both at least as accurate and at least as cheap as V4 in 9 of 10 repeats (a weaker claim: "not beaten", not "clearly better").

## Hard test (speed bands, run once, reported, not judged)

Test on a fifth of the speeds the models never came near.

| Version | Macro F1 | mJ per window | % to laptop |
|---|---|---|---|
| V1 | 0.626 | 225 | 0 |
| V2 | 0.669 | 375 | 100 |
| V2 + mic (ref) | 0.804 | 443 | 100 |
| No-mic | 0.658 | 250 | 16 |
| V3 | 0.701 | 240 | 2 |
| V4 | 0.717 | 256 | 3 |
