"""Score memory quality on scripted multi-turn scenarios.

Each scenario feeds user turns into a fresh, in-memory store, then an LLM judge checks the
final memories against expectations (and `max_memories` is checked exactly). Both the
`smart` pipeline and the `naive` add-only baseline are run so the update step is measured.

    python evals/run_evals.py                      # both strategies, all scenarios
    python evals/run_evals.py --strategy smart -k pizza
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from mnemo import prompts  # noqa: E402
from mnemo.config import Settings  # noqa: E402
from mnemo.embeddings import FastEmbedEmbedder  # noqa: E402
from mnemo.history import HistoryLog  # noqa: E402
from mnemo.llm import OpenAICompatibleLLM, parse_json  # noqa: E402
from mnemo.memory import Memory  # noqa: E402
from mnemo.store import QdrantStore  # noqa: E402


def judge(llm, memories: list[str], checks: list[str]) -> list[dict]:
    if not checks:
        return []
    raw = llm.complete(
        [
            {"role": "system", "content": prompts.JUDGE},
            {"role": "user", "content": f"MEMORIES:\n{json.dumps(memories)}\n\nCHECKS:\n{json.dumps(checks)}"},
        ],
        json_mode=True,
    )
    results = parse_json(raw).get("results", [])
    by_check = {r.get("check"): r for r in results if isinstance(r, dict)}
    out = []
    for i, check in enumerate(checks):
        r = by_check.get(check) or (results[i] if i < len(results) and isinstance(results[i], dict) else {})
        out.append({"check": check, "pass": bool(r.get("pass")), "reason": r.get("reason", "")})
    return out


def run_scenario(scenario: dict, strategy: str, llm, embedder, pause: float) -> dict:
    store = QdrantStore(embedder.dim, f"eval_{scenario['name']}_{strategy}", path=":memory:")
    memory = Memory(llm, embedder, store, HistoryLog(":memory:"), strategy=strategy)
    for turn in scenario["turns"]:
        messages = [m if isinstance(m, dict) else {"role": "user", "content": m} for m in turn]
        memory.add(messages, "eval")
        time.sleep(pause)

    final = [r.text for r in memory.get_all("eval")]
    results = judge(llm, final, scenario.get("checks", []))
    if "max_memories" in scenario:
        limit = scenario["max_memories"]
        results.append({
            "check": f"At most {limit} memories stored",
            "pass": len(final) <= limit,
            "reason": f"{len(final)} stored",
        })
    return {
        "scenario": scenario["name"],
        "strategy": strategy,
        "memories": final,
        "results": results,
        "passed": all(r["pass"] for r in results),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", choices=["smart", "naive", "both"], default="both")
    parser.add_argument("-k", default="", help="only scenarios whose name contains this")
    parser.add_argument("--pause", type=float, default=1.0, help="seconds between calls (free-tier rate limits)")
    args = parser.parse_args()

    settings = Settings.from_env()
    llm = OpenAICompatibleLLM(settings.llm_base_url, settings.llm_api_key, settings.llm_model)
    embedder = FastEmbedEmbedder(settings.embed_model)
    scenarios = [s for s in json.loads((ROOT / "scenarios.json").read_text()) if args.k in s["name"]]
    strategies = ["smart", "naive"] if args.strategy == "both" else [args.strategy]

    runs = []
    for strategy in strategies:
        print(f"\n== strategy: {strategy} ==")
        for s in scenarios:
            run = run_scenario(s, strategy, llm, embedder, args.pause)
            runs.append(run)
            mark = "PASS" if run["passed"] else "FAIL"
            print(f"  [{mark}] {s['name']:<24} memories={run['memories']}")
            for r in run["results"]:
                if not r["pass"]:
                    print(f"         x {r['check']} ({r['reason']})")

    print("\n== summary ==")
    summary = {}
    for strategy in strategies:
        mine = [r for r in runs if r["strategy"] == strategy]
        checks = [c for r in mine for c in r["results"]]
        summary[strategy] = {
            "scenarios_passed": sum(r["passed"] for r in mine),
            "scenarios": len(mine),
            "checks_passed": sum(c["pass"] for c in checks),
            "checks": len(checks),
        }
        s = summary[strategy]
        print(f"  {strategy:<6} scenarios {s['scenarios_passed']}/{s['scenarios']}   "
              f"checks {s['checks_passed']}/{s['checks']}")

    out = ROOT / "results" / "latest.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"model": settings.llm_model, "summary": summary, "runs": runs}, indent=2))
    print(f"\nFull results: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
