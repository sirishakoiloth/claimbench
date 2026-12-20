"""Run an agent over the benchmark and record graded results.

    python -m claimbench.run --agent rules                              # OCR + regex baseline, no API key
    python -m claimbench.run --agent claude --toolset vision            # model reads the image
    python -m claimbench.run --agent claude --toolset ocr               # model reads OCR text
    python -m claimbench.run --agent claude --toolset fields            # model gets true fields (judgment only)
    python -m claimbench.run --agent claude --model claude-haiku-5-5 --limit 20

Results go to results/runs/<agent>__<model>__<toolset>.jsonl, one line per task.
Reruns skip tasks already in the file, so an interrupted run picks up where it stopped.
"""

import argparse
import json
import os
import time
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


def run(agent, data: Path, toolset: str, out_dir: Path, limit: int | None = None, max_steps: int = 15) -> Path:
    tasks = load_tasks(data)[:limit] if limit else load_tasks(data)
    registry = json.loads((data / "registry.json").read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{agent.name}__{agent.model.replace('/', '_')}__{toolset}.jsonl"
    done = {json.loads(ln)["task_id"] for ln in out.read_text().splitlines()} if out.exists() else set()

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
