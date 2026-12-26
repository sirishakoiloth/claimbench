"""Turn run files into a leaderboard with breakdowns.

    python -m claimbench.report          # writes results/LEADERBOARD.md

Set PRICES_PER_MTOK to add cost per claim: model=input/output in USD per million tokens, comma-separated,
e.g. PRICES_PER_MTOK="model-a=2/10,model-b=0.10/0.50". Models without a price show no cost.
"""

import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from claimbench.generate import DIFFICULTIES, SCENARIOS


def _rows(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def model_prices() -> dict[str, tuple[float, float]]:
    prices = {}
    for item in filter(None, (s.strip() for s in os.getenv("PRICES_PER_MTOK", "").split(","))):
        try:
            model, rates = item.split("=")
            pin, pout = rates.split("/")
            prices[model.strip()] = (float(pin), float(pout))
        except ValueError:
            raise ValueError(f"PRICES_PER_MTOK: expected model=input/output, got {item!r}") from None
    return prices


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    pin, pout = model_prices().get(rows[0]["model"], (0, 0))
    cost = [(r["usage"].get("input_tokens", 0) * pin + r["usage"].get("output_tokens", 0) * pout) / 1e6 for r in rows]
    by = lambda key, vals: {v: [r for r in rows if r[key] == v] for v in vals}  # noqa: E731
    return {
        "run": f"{rows[0]['agent']} / {rows[0]['model']} / {rows[0]['toolset']}", "n": n,
        "score": mean(r["score"] for r in rows), "exact": mean(r["exact"] for r in rows),
        "decision": mean(r["decision"] for r in rows), "fields": mean(r["fields"] for r in rows),
        "reasons_f1": mean(r["reasons"] for r in rows), "citations_f1": mean(r["citations"] for r in rows),
        "submitted": mean(r["submitted"] for r in rows), "errors": sum(1 for r in rows if r["error"]),
        "avg_steps": mean(r["steps"] for r in rows), "avg_seconds": mean(r["seconds"] for r in rows),
        "avg_cost_usd": mean(cost) if any(cost) else None,
        "decision_by_scenario": {k: mean(r["decision"] for r in v) for k, v in by("scenario", SCENARIOS).items() if v},
        "fields_by_difficulty": {k: mean(r["fields"] for r in v) for k, v in by("difficulty", DIFFICULTIES).items() if v},
        "exact_by_difficulty": {k: mean(r["exact"] for r in v) for k, v in by("difficulty", DIFFICULTIES).items() if v},
        "field_errors": Counter(e for r in rows for e in r["field_errors"]).most_common(),
    }


def summarize_file(path: Path) -> dict:
    s = summarize(_rows(path))
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}


def pct(x) -> str:
    return "–" if x is None else f"{100 * x:.0f}%"


def build(runs_dir: Path = Path("results/runs")) -> str:
    sums = sorted((summarize(_rows(p)) for p in runs_dir.glob("*.jsonl") if p.stat().st_size),
                  key=lambda s: -s["score"])
    if not sums:
        return "# Leaderboard\n\nNo runs yet.\n"
    out = ["# Leaderboard", "",
           "| Agent / model / input | n | Score | Exact | Decision | Fields | Reasons F1 | Steps | Sec/claim | $/claim |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for s in sums:
        cost = f"${s['avg_cost_usd']:.4f}" if s["avg_cost_usd"] is not None else "–"
        out.append(f"| {s['run']} | {s['n']} | {s['score']:.3f} | {pct(s['exact'])} | {pct(s['decision'])} | "
                   f"{pct(s['fields'])} | {s['reasons_f1']:.2f} | {s['avg_steps']:.1f} | {s['avg_seconds']:.1f} | {cost} |")

    out += ["", "## Decision accuracy by scenario", "", "| Scenario | " + " | ".join(s["run"] for s in sums) + " |",
            "|---|" + "---|" * len(sums)]
    for sc in SCENARIOS:
        out.append(f"| {sc} | " + " | ".join(pct(s["decision_by_scenario"].get(sc)) for s in sums) + " |")

    out += ["", "## By scan difficulty (field accuracy / exact)", "",
            "| Difficulty | " + " | ".join(s["run"] for s in sums) + " |", "|---|" + "---|" * len(sums)]
    for d in DIFFICULTIES:
        out.append(f"| {d} | " + " | ".join(f"{pct(s['fields_by_difficulty'].get(d))} / {pct(s['exact_by_difficulty'].get(d))}"
                                            for s in sums) + " |")

    out += ["", "## Most-missed fields", ""]
    for s in sums:
        errs = ", ".join(f"{f} ({c})" for f, c in s["field_errors"][:5]) or "none"
        out.append(f"- **{s['run']}**: {errs}")
    return "\n".join(out) + "\n"


def main() -> None:
    md = build()
    Path("results").mkdir(exist_ok=True)
    Path("results/LEADERBOARD.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
