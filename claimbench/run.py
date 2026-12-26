"""Run an agent over the benchmark and record graded results.

    python -m claimbench.run --agent rules                              # OCR + regex baseline, no API key
    python -m claimbench.run --agent claude --toolset vision            # model reads the image
    python -m claimbench.run --agent claude --toolset ocr               # model reads OCR text
    python -m claimbench.run --agent claude --toolset fields            # model gets true fields (judgment only)
    python -m claimbench.run --agent claude --model claude-haiku-5-5 --limit 20

Results go to results/runs/<agent>__<model>__<toolset>.jsonl, one line per task.
Reruns skip tasks already graded, so an interrupted run picks up where it stopped. Tasks that hit an error
(an API outage, say) are dropped from the file and tried again.
"""

import argparse
import json
import os
import time
from itertools import zip_longest
from pathlib import Path

from claimbench.agents import OracleAgent, RulesAgent
from claimbench.env import TOOLSETS, Episode, load_tasks
from claimbench.grade import grade


def make_agent(name: str, model: str | None):
    if name == "rules":
        return RulesAgent()
    if name == "oracle":
        return OracleAgent()
    if name == "claude":
        from claimbench.agents.claude import ClaudeAgent
        return ClaudeAgent(model)
    raise ValueError(name)


def sample_tasks(tasks: list, limit: int | None) -> list:
    """The first `limit` tasks, taken evenly across scenarios and difficulties.

    The index is grouped by scenario, so a plain slice would be all clean claims. The order is fixed and
    a smaller limit is a prefix of a larger one, so raising the limit reuses finished tasks.
    """
    if not limit:
        return tasks
    groups: dict[str, list] = {}
    for t in tasks:
        groups.setdefault(t.meta["scenario"], []).append(t)
    # Difficulty cycles within a scenario, so starting each group one task later mixes difficulties too.
    rotated = [g[i % len(g):] + g[:i % len(g)] for i, g in enumerate(groups.values())]
    return [t for round_ in zip_longest(*rotated) for t in round_ if t is not None][:limit]


def finished_tasks(out: Path) -> set[str]:
    """IDs already graded in a run file. Rows that ended in an error are removed so those tasks run again."""
    if not out.exists():
        return set()
    lines = [ln for ln in out.read_text().splitlines() if ln.strip()]
    rows = [json.loads(ln) for ln in lines]
    keep = [ln for ln, r in zip(lines, rows) if not r.get("error")]
    if len(keep) < len(lines):
        tmp = out.with_suffix(".tmp")  # replace in one step, so an interruption can't lose finished rows
        tmp.write_text("".join(ln + "\n" for ln in keep))
        tmp.replace(out)
    return {r["task_id"] for r in rows if not r.get("error")}


def run(agent, data: Path, toolset: str, out_dir: Path, limit: int | None = None, max_steps: int = 15) -> Path:
    tasks = sample_tasks(load_tasks(data), limit)
    registry = json.loads((data / "registry.json").read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{agent.name}__{agent.model.replace('/', '_')}__{toolset}.jsonl"
    done = finished_tasks(out)

    with out.open("a") as fh:
        for i, task in enumerate(tasks, 1):
            if task.id in done:
                continue
            ep = Episode(task, registry, toolset=toolset, max_steps=max_steps)
            t0, error = time.perf_counter(), None
            try:
                agent.run(ep)
            except Exception as e:  # noqa: BLE001  an API failure is recorded, not fatal to the run
                error = f"{type(e).__name__}: {e}"[:300]
            g = grade(ep.submission, task.answer())
            row = {"task_id": task.id, "scenario": task.meta["scenario"], "difficulty": task.meta["difficulty"],
                   "agent": agent.name, "model": agent.model, "toolset": toolset, **g,
                   "steps": ep.steps, "seconds": round(time.perf_counter() - t0, 2), "usage": agent.usage(),
                   "error": error, "submission": ep.submission, "trajectory": ep.trajectory}
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            mark = "ok " if g["exact"] else "   "
            print(f"[{i:3d}/{len(tasks)}] {mark}{task.id} {task.meta['scenario']:22s} {task.meta['difficulty']:6s} "
                  f"score {g['score']:.2f}{'  ' + error if error else ''}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="rules", choices=["rules", "claude", "oracle"])
    ap.add_argument("--model", default=os.getenv("CLAIMBENCH_MODEL"))
    ap.add_argument("--toolset", default=None, choices=list(TOOLSETS))
    ap.add_argument("--data", default="data/bench")
    ap.add_argument("--out", default="results/runs")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-steps", type=int, default=15)
    args = ap.parse_args()

    toolset = args.toolset or ("ocr" if args.agent == "rules" else "vision")
    agent = make_agent(args.agent, args.model)
    path = run(agent, Path(args.data), toolset, Path(args.out), args.limit, args.max_steps)
    from claimbench.report import summarize_file
    print("\n" + json.dumps(summarize_file(path), indent=2))


if __name__ == "__main__":
    main()
