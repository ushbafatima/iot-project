"""The results report: RESULTS.md, its tables and its graphs. Only writes; computes nothing new.

Used by run_all.py (many repeats, with error bars) and learn_policy.py (one run: the same
main graph, with no error bars).

    summarize(scores)     mean and std of every metric, per version, over the repeats
    main_graph(...)       accuracy vs energy: the fixed rule's line vs V5 at every lam
    confusion_graph(...)  what each fault was called, V1 vs V5
    write_report(...)     results/<dataset>/RESULTS.md
"""
import datetime

import pandas as pd

from ladder import FIXED_T, FIXED_U
import alert_score as A
from paths import results_dir
import score_results as S

METRICS = ["macro_f1", "accuracy", "mJ_per_window", "pct_vibration", "pct_mic", "pct_laptop", "msgs_per_100",
           "extra_ms", "checks_per_charge"]
CONFUSION_VERSIONS = ("V1", "V5")      # what the ladder fixes: tree 1 alone vs the learned ladder
TITLES = {"mafaulda": "Software proof on MaFaulDa", "fan": "The same software on our fan (Phase 5c)"}


def summarize(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean and std of every metric per version (one row of `scores` per version and repeat),
    in report order. With one repeat the std is 0."""
    metrics = [m for m in METRICS if m in scores.columns]
    out = scores.groupby("version")[metrics].agg(["mean", "std"]).fillna(0)
    return out.loc[[v for v in S.ORDER if v in out.index]]


def main_graph(curves: pd.DataFrame, summary: pd.DataFrame, lam: float, path) -> None:
    """Accuracy vs energy: the fixed rule (V4 with t = u at every value) vs V5 at every lam,
    plus every version as a point. With several repeats (a "repeat" column in curves),
    lines are means and bands are ±1 std; with one run, there are no bands."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for rule, color, marker, label in (
            ("fixed", "#e0a030", "o", "fixed rule (V4), t = u at every value"),
            ("learned", "#3b6ea5", "s", "learned t and u (V5), every lam")):
        c = curves[curves["rule"].str.startswith(rule)]
        m = c.groupby("setting")[["macro_f1", "mJ_per_window"]].agg(["mean", "std"])
        m = m.sort_values(("mJ_per_window", "mean"))
        x, y, e = m[("mJ_per_window", "mean")], m[("macro_f1", "mean")], m[("macro_f1", "std")].fillna(0)
        ax.plot(x, y, marker=marker, color=color, ms=4, label=label)
        ax.fill_between(x, y - e, y + e, color=color, alpha=0.18, linewidth=0)
    for v, marker in (("V1", "v"), ("V2", "D"), ("V2MIC", "*"), ("V3", "^")):
        r = summary.loc[v]
        ax.errorbar(r[("mJ_per_window", "mean")], r[("macro_f1", "mean")], yerr=r[("macro_f1", "std")],
                    fmt=marker, color="#555555", ms=7, capsize=3, zorder=3)
        ax.annotate(S.show(v), (r[("mJ_per_window", "mean")], r[("macro_f1", "mean")]),
                    xytext=(7, -12), textcoords="offset points", fontsize=9)
    for v, txt in (("V4", f"V4 (fixed {FIXED_T:.2f}/{FIXED_U:.2f})"), ("V5", f"V5 (lam {lam:.0f})")):
        r = summary.loc[v]
        ax.scatter(r[("mJ_per_window", "mean")], r[("macro_f1", "mean")], s=160, facecolors="none",
                   edgecolors="k", zorder=4)
        ax.annotate(txt, (r[("mJ_per_window", "mean")], r[("macro_f1", "mean")]),
                    xytext=(8, 6), textcoords="offset points", fontsize=9)
    n = curves["repeat"].nunique() if "repeat" in curves.columns else 1
    ax.set_xlabel("Energy per window (mJ, from the part specs)")
    ax.set_ylabel("Macro F1 on recordings never seen")
    ax.set_title(f"Learned vs fixed t and u ({n} repeats; band = ±1 std)" if n > 1
                 else "Learned vs fixed t and u (one run)")
    ax.margins(x=0.08, y=0.08)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def confusion_graph(ds, mistakes, path):
    """Side by side: what each true fault was called, by V1 and by V5 (all repeats together)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = sorted(mistakes["true"].unique())
    names = [ds.labels.get(k, str(k)) for k in labels]
    fig, axes = plt.subplots(1, len(CONFUSION_VERSIONS), figsize=(4.2 * len(CONFUSION_VERSIONS), 4))
    for ax, v in zip(axes, CONFUSION_VERSIONS):
        c = S.confusion(mistakes, v, labels).to_numpy()
        ax.imshow(c, cmap="Blues", vmin=0, vmax=100)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, f"{c[i, j]:.0f}%", ha="center", va="center",
                        color="white" if c[i, j] > 60 else "black", fontsize=10)
        ax.set_xticks(range(len(labels)), names, rotation=30, ha="right")
        ax.set_yticks(range(len(labels)), names)
        ax.set_xlabel("Answer")
        ax.set_title(S.show(v))
    axes[0].set_ylabel("True fault")
    fig.suptitle("What each fault was called (% of that fault's windows, all repeats)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def per_fault_section(ds, rep, order):
    """Report lines: F1 per fault and version (mean ± std over the repeats), and the confusion graph."""
    pf = rep["per_fault"].groupby(["version", "label"])["f1"].agg(["mean", "std"]).fillna(0)
    labels = sorted(rep["per_fault"]["label"].unique())
    rows = [[S.show(v)] + [pm(pf.loc[(v, k), "mean"], pf.loc[(v, k), "std"]) for k in labels]
            for v in order]
    return ["## Per fault (main test)", "",
            "F1 for each fault on its own: how well each version finds it.", "",
            md_table(["Version"] + [ds.labels.get(k, str(k)) for k in labels], rows), "",
            "![What each fault was called](confusion.png)", ""]


def battery_section(summary, order):
    """Report lines: the energy as battery life and delay, so the numbers are concrete."""
    rows = []
    v2 = summary.loc["V2", ("checks_per_charge", "mean")]
    for v in order:
        r = summary.loc[v]
        rows.append([S.show(v), f"{r[('extra_ms', 'mean')]:.0f}",
                     f"{r[('checks_per_charge', 'mean')] / 1000:.0f}k",
                     f"{100 * (r[('checks_per_charge', 'mean')] / v2 - 1):+.0f}%"])
    return ["## Battery life and delay (from the energy estimates)", "",
            f"How many checks (1 s windows) one charge of a {S.BATTERY_MAH:,} mAh battery at {S.BATTERY_V} V "
            "pays for. Converter losses and sleep between checks are ignored, so these are upper bounds: "
            "the comparison between versions is what matters. Real hours depend on how often the fan is "
            "checked, which the live test (Phase 5d) measures. \"Extra wait\" is the average time after "
            "the 1 s of vibration before the answer is known (listening 0.30 s, asking the laptop about 0.20 s).",
            "",
            md_table(["Version", "Extra wait per window (ms)", "Checks per charge", "vs V2"], rows), ""]


def alert_section(rep, order, agree):
    """Report lines: what a person sees, the chip's alerts (ml/alert_score.py)."""
    a = rep["alerts"].groupby("version")
    m, s = a.mean(numeric_only=True), a.std(numeric_only=True).fillna(0)
    rows = [[S.show(v), f"{m.loc[v, 'caught']:.1f}", f"{m.loc[v, 'seconds']:.1f}",
             f"{m.loc[v, 'wrong_fault']:.1f} ± {s.loc[v, 'wrong_fault']:.1f}",
             f"{m.loc[v, 'per_second']:.1f}", f"{m.loc[v, 'false_alarms']:.1f} ± {s.loc[v, 'false_alarms']:.1f}"]
            for v in order if v in m.index]
    parts = round(m["parts"].mean())
    skipped = round(m["groups_skipped"].mean())
    return ["## What a person sees: the alerts (main test)", "",
            "The table above judges every second on its own. The chip doesn't alarm on one second: "
            f"it sends an alert only when **{agree} answers in a row** agree on a new state "
            "(`checkAlert` in the firmware, the same rule in the simulator). Here that rule is "
            "scored with the same models and answers: nothing is retrained.",
            "",
            "Each test group is replayed as one long stream: a healthy part, a fault part, a healthy "
            "part, the next fault, and so on (on MaFaulDa, whose recordings are only 5 s each: healthy "
            "10 s, fault 20 s). Every fault recording is used once (the same fault, in order of severity "
            f"and speed, so the fan changes slowly); about {parts} fault parts per repeat. Healthy recordings "
            "are fewer, so they are reused between faults. The chip's memory carries on from part to "
            "part, so the lag after every change counts."
            + (f" Test groups with no healthy recording can't be streamed and are left out: {skipped} per repeat."
               if skipped else ""),
            "",
            md_table(["Version", "Faults caught (%)", "Seconds to the alert",
                      "Alerts naming the wrong fault (% of faults)",
                      "Healthy seconds called a fault (per 100)",
                      "False alarms (per 100 healthy seconds)"], rows),
            "",
            f"- \"Seconds to the alert\": from the start of the fault; {agree} is the fastest possible.",
            "- The last two columns show what the rule does: one wrong second is no longer an alarm.",
            "- Not scored: the share of seconds where the shown state is right. The stream changes "
            "far more often than a real fan, so that number would measure the test, not the chip.",
            ""]


STUDY_NAMES = {"today": "single trees (before)", "before": "single trees (before)",
               "speed+tree": "single trees + speed numbers", "none+boost": "**boosted trees (chosen)**",
               "speed+boost": "boosted trees + speed numbers", "speed+tree_d6": "speed numbers, tree depth 6/7",
               "speed+tree_d8": "speed numbers, tree depth 8/9", "speed+forest5": "speed numbers, forest of 5 trees"}


def study_section(res_dir):
    """Report lines: the model study (ml/model_study.py), from its saved results. Empty if
    the study hasn't been run (e.g. on the fan data)."""
    final, screen = res_dir / "study_final_summary.csv", res_dir / "study_b_summary.csv"
    if not final.exists():
        return []
    f = pd.read_csv(final, index_col=0)
    name = lambda k: STUDY_NAMES.get(k, k)                                        # noqa: E731
    order = [k for k in ("today", "before", "speed+tree", "none+boost", "speed+boost") if k in f.index]
    rows = [[name(k), f"{f.loc[k, 'V5_f1']:.3f} ± {f.loc[k, 'V5_f1_sd']:.3f}", f"{f.loc[k, 'V5_normal_f1']:.3f}",
             f"{f.loc[k, 'V1_f1']:.3f}", f"{f.loc[k, 'V5_pct_laptop']:.1f}", f"{f.loc[k, 'V5_mJ']:.0f}",
             f"{f.loc[k, 'V5_false_alarms']:.2f}", f"{f.loc[k, 'V5_hard_f1']:.3f}", f"{f.loc[k, 'inner_cost']:.0f}"]
            for k in order]
    lines = ["## Model study: which model on the chip, and which numbers", "",
             "Before this study the chip used two single decision trees (depth 4 and 5): on its own "
             "(V1) it was right only about 72% of the time, and \"normal\" was the weakest class. The study "
             "tried two ways to make the **chip** better, so the laptop is needed less: speed-aware "
             "numbers (the running speed, estimated from the vibration, and the strength at 1x and 2x "
             "that speed, from one FFT: `ml/speed_features.py`) and other chip models.",
             "",
             "- **How a winner is picked:** by the project's own cost (energy + lam x mistakes) reached on "
             "the **training groups only**, never by test scores. Rules fixed in advance: keep a change only "
             "if V5 F1 goes up by at least 0.01, the laptop is not asked more, false alarms don't go up, "
             "the hard test doesn't get worse, and it fits the chip.",
             "- **Model settings** (30 rounds of depth-3 boosted trees) were fixed before the first run and "
             "never tuned.",
             "",
             "**Final check (10 repeats, main test; hard test once):**",
             "",
             md_table(["Chip setup", "V5 F1", "V5 F1 normal", "Chip alone (V1) F1", "% asked the laptop",
                       "mJ per window", "False alarms (per 100 healthy s)", "Hard test F1",
                       "Training-only cost"], rows),
             "",
             "- **The boosted trees do almost all of the work.** The speed numbers on their own change little; "
             "on top of the boosted trees they add a little on the chip alone (V1) and ask the laptop a "
             "little less, but raise false alarms slightly and lower the hard test slightly.",
             "- **The rule's pick and ours differ, and why.** The lowest training-only cost is boosted trees + "
             "speed numbers, by a hair (see the table). We chose **boosted trees without the speed numbers**: "
             "the results are a tie, and the speed numbers would need an FFT and 5 new numbers in the "
             "firmware, a new recording format for our fan and new recordings. That is a reason about the "
             "chip and the system, not about test scores; both rows are shown so the reader can judge.",
             "- **What it means for the project.** The learned rules (V5) now ask the laptop for under 1% "
             "of windows instead of about 16%, at higher accuracy. The method adapts to how good the chip "
             "is: with a weak chip it offloads more, with a strong one it offloads almost nothing. On our "
             "own fan, with different faults, the laptop may be needed more (Phase 5c).",
             ""]
    if screen.exists():
        s = pd.read_csv(screen, index_col=0)
        keep = [k for k in s.index if k not in ("today", "before")]
        rows = [[name(k).replace("**", "").replace(" (chosen)", ""), f"{s.loc[k, 'V5_f1']:.3f}", f"{s.loc[k, 'V1_f1']:.3f}", f"{s.loc[k, 'V5_pct_laptop']:.1f}",
                 f"{s.loc[k, 'V5_false_alarms']:.2f}", f"{s.loc[k, 'V5_hard_f1']:.3f}",
                 f"{s.loc[k, 'inner_cost']:.0f}"] for k in keep]
        lines += ["**Every chip model tried** (on the speed numbers, 3 repeats, sorted by training-only cost):", "",
                  md_table(["Chip model", "V5 F1", "Chip alone (V1) F1", "% asked the laptop",
                            "False alarms", "Hard test F1", "Training-only cost"], rows), ""]
    chip = res_dir / "study_final_chip.csv"
    if chip.exists():
        c = pd.read_csv(chip)
        c = c[c["setup"].isin(["today", "before", "none+boost"])]
        rows = [[name(r.setup).replace("**", ""), r.step, r.numbers, r.trees, r.nodes, f"{r.bytes:,}", r.comparisons]
                for r in c.itertuples()]
        lines += ["**Size on the chip** (trained on all the data; 10 bytes per node in flash, as "
                  "`laptop/device_export.py` stores them. A real ESP32-S3 compile with both boosted models: "
                  "79% of the 1.25 MB app space, up from 77%. A few hundred comparisons take microseconds):", "",
                  md_table(["Chip setup", "Step", "Numbers in", "Trees", "Nodes", "Bytes", "Comparisons per answer"],
                           rows), ""]
    lines += ["**The speed estimate** (only for the speed numbers): checked against MaFaulDa's speed sensor, "
              "which is never an input. " + speed_check_text(), ""]
    return lines


def speed_check_text():
    try:
        import speed_features as F
        from paths import DATA_DIR
        feats = pd.read_csv(DATA_DIR / "features" / "mafaulda_speed.csv")
        index = pd.read_csv(DATA_DIR / "windows" / "mafaulda_index.csv")
        c1, c2 = F.check_speed(feats, index, 1.0), F.check_speed(feats, index, 2.0)
        return (f"Within 1 Hz for {100 * c1['within_tol']:.0f}% of windows, within 2 Hz for "
                f"{100 * c2['within_tol']:.0f}%; it never took 2x for the speed ({100 * c2['double']:.0f}%). "
                "One second of data gives 1 Hz steps, which limits it.")
    except FileNotFoundError:
        return "(not computed: run ml/model_study.py)"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def pm(mean, std, nd=3):
    return f"{mean:.{nd}f} ± {std:.{nd}f}"


TITLES = {"mafaulda": "Software proof on MaFaulDa", "fan": "The same software on our fan (Phase 5c)"}


def write_report(ds, cmd, report, data_lines, p2_checks, summary, rep, lam, device, others, n, minutes):
    """Write report/RESULTS.md. rep: the tables from run_all.phase4_repeats."""
    checks, beaten, learned = rep["checks"], rep["beaten"], rep["learned"]
    report.mkdir(parents=True, exist_ok=True)
    order = [v for v in S.ORDER if v in summary.index]
    changes = ("different splits and model randomness" if ds.repeats_change_split
               else "different model randomness (the test groups stay the same)")
    lines = [
        f"# {TITLES.get(ds.name, ds.name)}: results",
        "",
        f"Made by `{cmd}` on {datetime.date.today()} ({minutes:.0f} min). "
        "Don't edit by hand: run it again instead.",
        "",
        f"- **Main test:** {ds.test_text['main']}. Train on all test groups but one, test on that one, "
        f"every group once. Repeated **{n} times** with {changes}. "
        "Numbers are **mean ± standard deviation** over the repeats.",
        "- **Energy:** estimated from the part specs (`laptop/energy_model.py`), not measured.",
        f"- **Versions:** V1 tree 1 only; V2 everything to the laptop (12 vibration numbers); "
        f"V3 tree 1, laptop if unsure (no mic); V4 the full ladder with fixed t = u = {FIXED_T:.2f}; "
        f"V5 the full ladder with t and u learned at lam {lam:.0f} mJ per mistake "
        "(Danish's `laptop/ladder.py` decides the route for every version).",
        "- **`V2 + mic (ref)`:** software-only reference (always listen, always send). "
        "It shows the best accuracy possible; it isn't a firmware version and isn't in the checks.",
        "",
        "## Data",
        "",
        *data_lines,
        "",
        "## Phase 2: can the ladder work? (repeat 0)",
        "",
    ]
    lines += [f"- **{'PASS' if ok else 'FAIL'}**: {claim}. {why}" for claim, ok, why in p2_checks]
    lines += ["", "![Phase 2](phase2_sure_vs_wrong.png)", "",
              "## Phase 4: every version (main test)", ""]
    rows = []
    for v in order:
        r = summary.loc[v]
        rows.append([S.show(v), pm(r[("macro_f1", "mean")], r[("macro_f1", "std")]),
                     f"{r[('mJ_per_window', 'mean')]:.0f} ± {r[('mJ_per_window', 'std')]:.0f}",
                     f"{r[('pct_vibration', 'mean')]:.0f} / {r[('pct_mic', 'mean')]:.0f} / "
                     f"{r[('pct_laptop', 'mean')]:.0f}",
                     f"{r[('msgs_per_100', 'mean')]:.1f}"])
    lines.append(md_table(["Version", "Macro F1", "mJ per window", "% decided by vibration / mic / laptop",
                           "Wi-Fi messages per 100 windows"], rows))
    lines += ["", "![Main graph](main_graph.png)", "", "![Which step decided](steps.png)", ""]
    lines += per_fault_section(ds, rep, order)
    lines += battery_section(summary, order)
    if "alerts" in rep:
        lines += alert_section(rep, order, A.firmware_agree())
    lines += study_section(results_dir(ds.name))
    lines += ["## Success checks (docs/PROJECT_PLAN.md section 5)", ""]
    rows = []
    for claim, d in checks.groupby("claim", sort=False):
        k = (d["result"] == "PASS").sum()
        rows.append([claim, f"{k} of {len(d)} repeats"])
    lines.append(md_table(["Claim", "PASS in"], rows))
    b = beaten
    lines += ["",
              "**Learning helps, in detail.** V5 is compared with the fixed rule's line (V4 with "
              "t = u at every value) at the same energy and at the same accuracy. PASS needs at least "
              f"+{S.SAME_F1} F1 at the same energy, or at least {100 * S.SAME_MJ:.0f}% less energy at "
              "the same accuracy.",
              "",
              f"- F1 gained at the same energy: {pm(b['f1_gain'].mean(), b['f1_gain'].std())}",
              f"- Energy saved at the same accuracy: {100 * b['energy_saved'].mean():.1f}% ± "
              f"{100 * b['energy_saved'].std():.1f}%",
              f"- No fixed setting is both at least as accurate and at least as cheap as V5 in "
              f"{int(b['not_beaten'].sum())} of {len(b)} repeats (a weaker claim: \"not beaten\", "
              "not \"clearly better\").",
              "",
              f"**The learned t and u (lam {lam:.0f}).** Learned again for every test group of every "
              f"repeat ({len(learned)} times), only from the training groups:",
              "",
              f"- t (listen if tree 1's confidence is below t): {pm(learned['t'].mean(), learned['t'].std(), 2)}"
              f" (from {learned['t'].min():.2f} to {learned['t'].max():.2f})",
              f"- u (ask the laptop if tree 2's confidence is below u): {pm(learned['u'].mean(), learned['u'].std(), 2)}"
              f" (from {learned['u'].min():.2f} to {learned['u'].max():.2f})",
              "",
              "## Device files",
              "",
              f"Tree 1, tree 2 and t = {device[0]:.2f}, u = {device[1]:.2f}, learned on all the data and "
              "written by `laptop/device_export.py` into "
              f"`{device[2]}` (not in git: run this command to make them)."]
    for name, s in others.items():
        lines += ["", f"## {name.capitalize()} test (run once, reported, not judged)", "",
                  ds.test_text[name][0].upper() + ds.test_text[name][1:] + ".", ""]
        rows = [[S.show(v), f"{s.loc[v, 'macro_f1']:.3f}", f"{s.loc[v, 'mJ_per_window']:.0f}",
                 f"{s.loc[v, 'pct_laptop']:.0f}"] for v in order if v in s.index]
        lines.append(md_table(["Version", "Macro F1", "mJ per window", "% to laptop"], rows))
    lines.append("")
    (report / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
