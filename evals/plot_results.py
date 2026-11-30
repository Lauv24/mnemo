"""Render README charts from eval results, in light and dark variants.

    python evals/plot_results.py      # reads evals/results/latest.json and recall.json -> docs/

Colours: validated categorical palette slots 1-3 (fixed order), selected per mode.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
DOCS = ROOT.parent / "docs"
MODES = {
    "light": {"series": ["#2a78d6", "#eb6834", "#1baf7a"], "surface": "#ffffff", "ink": "#0b0b0b",
              "secondary": "#52514e", "muted": "#898781", "grid": "#e1e0d9", "axis": "#c3c2b7"},
    "dark": {"series": ["#3987e5", "#d95926", "#199e70"], "surface": "#0d1117", "ink": "#f0efec",
             "secondary": "#c3c2b7", "muted": "#898781", "grid": "#2c2c2a", "axis": "#383835"},
}
CATEGORIES = ["update", "time", "extraction", "precision", "safety"]
CAT_LABELS = {"update": "Updates &\ncorrections", "time": "Time &\nhistory", "extraction": "Extraction",
              "precision": "Ignoring\nnoise", "safety": "Safety"}
LABELS = {"smart:openai/gpt-oss-120b": "Mnemo, gpt-oss-120b",
          "smart:openai/gpt-oss-20b": "Mnemo, gpt-oss-20b",
          "naive:openai/gpt-oss-120b": "Naive baseline, gpt-oss-120b"}


def _axes(ax, p):
    fig = ax.figure
    fig.patch.set_facecolor(p["surface"])
    ax.set_facecolor(p["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(p["axis"])
    ax.tick_params(colors=p["muted"], labelsize=9, length=0)
    ax.yaxis.grid(True, color=p["grid"], linewidth=0.6)
    ax.set_axisbelow(True)


def eval_chart(entries: list[dict], judge: str, mode: str) -> None:
    """entries: one summary per configuration, each with by_category {"cat": "passed/total"}."""
    p = MODES[mode]
    fig, ax = plt.subplots(figsize=(8.4, 3.6), dpi=200)
    _axes(ax, p)
    n = len(entries)
    width = 0.8 / n
    for i, s in enumerate(entries):
        rates = []
        for cat in CATEGORIES:
            passed, total = (int(x) for x in s["by_category"].get(cat, "0/0").split("/"))
            rates.append(100 * passed / total if total else 0)
        xs = [c + (i - (n - 1) / 2) * width for c in range(len(CATEGORIES))]
        ax.bar(xs, rates, width=width, color=p["series"][i], edgecolor=p["surface"], linewidth=1.5,
               label=f"{LABELS.get(s['config'], s['config'])}  ({s['scenarios_passed']}/{s['scenarios']})")
        for x, rate in zip(xs, rates):
            if rate == 0:  # a zero bar is invisible; say so explicitly
                ax.text(x, 2, "0%", ha="center", va="bottom", color=p["secondary"], fontsize=8)
    ax.set_xticks(range(len(CATEGORIES)), [CAT_LABELS[c] for c in CATEGORIES], color=p["secondary"])
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_title("Scenarios passed by category", loc="left", color=p["ink"], fontsize=11,
                 fontweight="bold", pad=26)
    ax.text(0, 1.04, f"{entries[0]['scenarios']} multi-turn scenarios, judged by {judge} "
            "(a different model family)", transform=ax.transAxes, color=p["secondary"], fontsize=8.5)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=n, frameon=False, fontsize=8.5,
                    handlelength=1, handleheight=1)
    for t in leg.get_texts():
        t.set_color(p["ink"])
    fig.tight_layout()
    fig.savefig(DOCS / f"eval_results_{mode}.png", facecolor=p["surface"])
    plt.close(fig)


def recall_chart(data: dict, mode: str, cutoff: float = 0.50) -> None:
    p = MODES[mode]
    sweep = data["instructed"]["sweep"]
    fig, ax = plt.subplots(figsize=(8.4, 3.2), dpi=200)
    _axes(ax, p)
    xs = [s["threshold"] for s in sweep]
    for i, (key, label) in enumerate([("precision", "Precision"), ("recall", "Recall")]):
        ys = [100 * s[key] for s in sweep]
        ax.plot(xs, ys, color=p["series"][i], linewidth=2)
        ax.text(xs[-1] + 0.008, ys[-1], label, color=p["ink"], fontsize=8.5, va="center")
    ax.axvline(cutoff, color=p["muted"], linewidth=1, linestyle=(0, (4, 4)))
    ax.text(cutoff + 0.006, 6, f"chosen cut-off {cutoff:.2f}", color=p["secondary"], fontsize=8.5)
    ax.set_xlim(xs[0], xs[-1] + 0.06)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Minimum similarity to recall a memory", color=p["muted"], fontsize=9)
    ax.set_title("Recall cut-off: precision vs recall", loc="left", color=p["ink"], fontsize=11,
                 fontweight="bold", pad=26)
    ax.text(0, 1.04, "16-memory profile, 20 labelled questions (5 unrelated), BGE query instruction",
            transform=ax.transAxes, color=p["secondary"], fontsize=8.5)
    fig.tight_layout()
    fig.savefig(DOCS / f"recall_cutoff_{mode}.png", facecolor=p["surface"])
    plt.close(fig)


def main() -> None:
    """Charts the published comparison (evals/results_2026-11-30.json) by default, or a fresh
    run with --run evals/results/latest.json."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="results file written by run_evals.py")
    args = ap.parse_args()
    DOCS.mkdir(exist_ok=True)
    if args.run:
        run = json.loads(Path(args.run).read_text())
        entries, judge = [r["summary"] | {"config": r["config"]} for r in run["results"]], run["judge"]
    else:
        pub = json.loads((ROOT / "results_2026-11-30.json").read_text())
        entries, judge = pub["comparison"], pub["judge"]
    recall = json.loads((ROOT / "results" / "recall.json").read_text())
    for mode in MODES:
        eval_chart(entries, judge, mode)
        recall_chart(recall, mode)
    print("charts written to", DOCS)


if __name__ == "__main__":
    main()
