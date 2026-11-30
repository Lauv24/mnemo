"""Recall benchmark: does search return the RIGHT memories, and leave the noise out?

No LLM calls - fully local and deterministic. Stores a realistic 16-memory profile, runs 20
questions with hand-labelled relevant memories (5 of them unrelated to the user entirely),
and sweeps the relevance cut-off for two query-embedding modes:

  plain      - the question is embedded like any other text
  instructed - BGE's retrieval instruction is prepended to the question (fastembed query_embed)

    python evals/run_recall.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from mnemo.config import Settings  # noqa: E402
from mnemo.embeddings import FastEmbedEmbedder  # noqa: E402
from mnemo.store import QdrantStore  # noqa: E402

LIMIT = 5
THRESHOLDS = [round(0.30 + 0.025 * i, 3) for i in range(23)]  # 0.30 .. 0.85


def score(results: dict[str, list[tuple[str, float]]], queries: list[dict], t: float | None):
    tp = fp = fn = 0
    noise_hits = 0  # unrelated questions that still pulled in a memory
    for q in queries:
        got = {text for text, s in results[q["q"]] if t is None or s >= t}
        rel = set(q["relevant"])
        tp += len(got & rel)
        fp += len(got - rel)
        fn += len(rel - got)
        if not rel and got:
            noise_hits += 1
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    # F2 weighs recall twice as much as precision: for an assistant, missing "allergic to
    # peanuts" is worse than showing the model one extra, irrelevant memory.
    f2 = 5 * precision * recall / (4 * precision + recall) if precision + recall else 0.0
    unrelated = sum(not q["relevant"] for q in queries)
    return {"precision": precision, "recall": recall, "f1": f1, "f2": f2,
            "noise_rate": noise_hits / unrelated if unrelated else 0.0}


def main() -> int:
    data = json.loads((ROOT / "recall_benchmark.json").read_text())
    embedder = FastEmbedEmbedder(Settings.from_env().embed_model)
    store = QdrantStore(embedder.dim, "recall_bench", path=":memory:")
    for text, vec in zip(data["memories"], embedder.embed(data["memories"])):
        store.insert(text, vec, "bench")

    report = {}
    for mode, embed in (("plain", embedder.embed), ("instructed", embedder.embed_query)):
        qs = [q["q"] for q in data["queries"]]
        results = {q: [(r.text, r.score) for r in store.search(v, "bench", LIMIT)]
                   for q, v in zip(qs, embed(qs))}
        baseline = score(results, data["queries"], None)
        sweep = [{"threshold": t, **score(results, data["queries"], t)} for t in THRESHOLDS]
        best = max(sweep, key=lambda r: (round(r["f2"], 2), r["recall"]))
        report[mode] = {"no_cutoff": baseline, "best": best, "sweep": sweep}
        print(f"\n== {mode} ==")
        print(f"  top-{LIMIT}, no cut-off   precision {baseline['precision']:.2f}  recall "
              f"{baseline['recall']:.2f}  F2 {baseline['f2']:.2f}  noise {baseline['noise_rate']:.0%}")
        print(f"  best cut-off {best['threshold']:.3f}  precision {best['precision']:.2f}  recall "
              f"{best['recall']:.2f}  F2 {best['f2']:.2f}  noise {best['noise_rate']:.0%}")

    out = ROOT / "results" / "recall.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nFull sweep: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
