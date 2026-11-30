"""Score memory quality on scripted multi-turn scenarios.

Each scenario feeds turns into a fresh, in-memory store. A judge LLM - a different model
family from the one under test, so the pipeline never grades its own work - checks the final
memories against expectations, and `max_memories` is checked exactly.

Several configurations run in parallel (each Groq model has its own free-tier quota):

    python evals/run_evals.py
    python evals/run_evals.py --configs smart:openai/gpt-oss-120b -k cork
    python evals/run_evals.py --judge qwen/qwen3.8-27b
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from mnemo import prompts  # noqa: E402
from mnemo.config import Settings  # noqa: E402
from mnemo.embeddings import FastEmbedEmbedder  # noqa: E402
from mnemo.history import HistoryLog  # noqa: E402
from mnemo.llm import OpenAICompatibleLLM, parse_json, take_tokens  # noqa: E402
from mnemo.memory import Memory  # noqa: E402
from mnemo.store import QdrantStore  # noqa: E402

DEFAULT_CONFIGS = "smart:openai/gpt-oss-120b,smart:openai/gpt-oss-20b,naive:openai/gpt-oss-120b"
DEFAULT_JUDGE = "qwen/qwen3.8-27b"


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


def run_scenario(scenario, strategy, llm, judge_llm, embedder) -> dict:
    store = QdrantStore(embedder.dim, f"eval_{scenario['name']}", path=":memory:")
    memory = Memory(llm, embedder, store, HistoryLog(":memory:"), strategy=strategy)
    take_tokens(llm)
    add_ms = []
    for turn in scenario["turns"]:
        messages = [m if isinstance(m, dict) else {"role": "user", "content": m} for m in turn]
        t = time.perf_counter()
        memory.add(messages, "eval")
        add_ms.append((time.perf_counter() - t) * 1000)
    tokens = take_tokens(llm)

    final = [r.text for r in memory.get_all("eval")]
    results = judge(judge_llm, final, scenario.get("checks", []))
    if "max_memories" in scenario:
        limit = scenario["max_memories"]
        results.append({"check": f"At most {limit} memories stored",
                        "pass": len(final) <= limit, "reason": f"{len(final)} stored"})
    return {
        "scenario": scenario["name"],
        "category": scenario.get("category", "other"),
        "memories": final,
        "results": results,
        "passed": all(r["pass"] for r in results),
        "tokens": tokens,
        "add_ms": add_ms,
    }


def run_config(config: str, scenarios, settings, judge_llm, embedder) -> dict:
    strategy, model = config.split(":", 1)
    llm = OpenAICompatibleLLM(settings.llm_base_url, settings.llm_api_key, model, max_retries=12)
    runs = []
    for s in scenarios:
        try:
            runs.append(run_scenario(s, strategy, llm, judge_llm, embedder))
        except Exception as exc:  # keep going; an errored scenario counts as a failure
            runs.append({"scenario": s["name"], "category": s.get("category", "other"), "memories": [],
                         "results": [{"check": "scenario ran", "pass": False, "reason": repr(exc)[:200]}],
                         "passed": False, "tokens": 0, "add_ms": []})
        print(f"  [{config}] {'PASS' if runs[-1]['passed'] else 'FAIL'} {s['name']}", flush=True)
    return {"config": config, "strategy": strategy, "model": model, "runs": runs}


def summarise(result: dict) -> dict:
    runs = result["runs"]
    checks = [c for r in runs for c in r["results"]]
    all_ms = [ms for r in runs for ms in r["add_ms"]]
    turns = sum(len(r["add_ms"]) for r in runs)
    cats: dict[str, list[bool]] = {}
    for r in runs:
        cats.setdefault(r["category"], []).append(r["passed"])
    return {
        "scenarios_passed": sum(r["passed"] for r in runs),
        "scenarios": len(runs),
        "checks_passed": sum(c["pass"] for c in checks),
        "checks": len(checks),
        "median_add_ms": round(statistics.median(all_ms)) if all_ms else None,
        "tokens_per_turn": round(sum(r["tokens"] for r in runs) / turns) if turns else None,
        "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(cats.items())},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", default=DEFAULT_CONFIGS, help="comma list of strategy:model")
    parser.add_argument("--judge", default=DEFAULT_JUDGE, help="judge model (use a different family)")
    parser.add_argument("-k", default="", help="only scenarios whose name contains this")
    parser.add_argument("--out", default="latest.json")
    args = parser.parse_args()

    settings = Settings.from_env()
    judge_llm = OpenAICompatibleLLM(settings.llm_base_url, settings.llm_api_key, args.judge, max_retries=12)
    embedder = FastEmbedEmbedder(settings.embed_model)
    scenarios = [s for s in json.loads((ROOT / "scenarios.json").read_text(encoding="utf-8"))
                 if args.k in s["name"]]
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    print(f"{len(scenarios)} scenarios x {len(configs)} configs, judge {args.judge}\n", flush=True)

    with ThreadPoolExecutor(max_workers=len(configs)) as pool:
        results = list(pool.map(lambda c: run_config(c, scenarios, settings, judge_llm, embedder), configs))

    print("\n== failures ==")
    for res in results:
        for r in res["runs"]:
            for c in r["results"]:
                if not c["pass"]:
                    print(f"  [{res['config']}] {r['scenario']}: {c['check']} -- {c['reason']}")
                    print(f"      memories: {r['memories']}")

    print("\n== summary ==")
    for res in results:
        res["summary"] = summarise(res)
        s = res["summary"]
        print(f"  {res['config']:<32} scenarios {s['scenarios_passed']:>2}/{s['scenarios']}  "
              f"checks {s['checks_passed']:>2}/{s['checks']}  median {s['median_add_ms']} ms/turn  "
              f"{s['tokens_per_turn']} tokens/turn")
        print(f"  {'':<32} {s['by_category']}")

    out = ROOT / "results" / args.out
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"judge": args.judge, "date": time.strftime("%Y-%m-%d"),
                               "results": results}, indent=2))
    print(f"\nFull results: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
