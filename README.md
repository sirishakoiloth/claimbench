# ClaimBench

A benchmark environment for AI agents that read scanned health insurance claims and decide whether to pay them.

Each task is one claim form. The agent has to read it, check it against the plan's rules using a set of tools (NPI validation, provider registry, member eligibility, policy lookup), and submit the extracted fields plus a decision: approve, deny, or pend, with reasons and policy citations. A deterministic grader scores the result against a hidden answer key.

> All claims, people, providers, and identifiers are synthetic. No real health data is used.

| Easy scan | Hard scan |
|---|---|
| <img src="docs/example_easy.jpg" width="380"> | <img src="docs/example_hard.jpg" width="380"> |

## Why

Claims adjudication is a good test for document agents because both halves have to be right. Reading has to be exact (one wrong digit in an NPI or a date changes the outcome), and so does judgment (a claim can have two problems, and the examiner has to catch both). Most agent demos only show one half, and only on clean inputs.

I work with health plan claims data day to day, so I built the benchmark I'd want before trusting an agent with this work.

## What's in it

**96 tasks:** 8 scenarios × 3 scan difficulties, 4 of each.

| Scenario | Correct decision | Policy |
|---|---|---|
| `clean` | approve | |
| `invalid_npi` (check digit fails) | deny | 2.1 |
| `provider_not_enrolled` | deny | 2.2 |
| `member_not_eligible` on the date of service | deny | 3.1 |
| `timely_filing` (received after 90 days) | deny | 4.1 |
| `missing_prior_auth` for advanced imaging | deny | 5.1 |
| `missing_diagnosis` on a service line | pend | 6.1 |
| `total_mismatch` | pend | 6.2 |

Six hard tasks stack a second, pend-level problem on top of a deny-level one, to check whether an agent reports every reason or stops at the first.

**Difficulty changes only how hard the scan is to read, never the content.** Easy is a clean typed form. Medium adds skew, scanner noise, and blur. Hard adds a hand-filled look, more skew, uneven lighting, heavy JPEG compression, and a faded RECEIVED stamp.

**Tools** (`claimbench/env.py`): `view_document`, `ocr_document`, `get_fields`, `check_npi`, `lookup_provider`, `check_eligibility`, `search_policy`, and `submit`. Episodes are capped at 15 tool calls.

**Three input modes**, which isolate where an agent's errors come from:

| Mode | Agent reads the claim with | What it measures |
|---|---|---|
| `vision` | the form image | reading + judgment, end to end |
| `ocr` | Tesseract's OCR text | reading from noisy text + judgment |
| `fields` | the true field values | judgment only |

The gap between `vision` and `fields` for the same model is how much of its error comes from reading, not reasoning.

**Grading** (`claimbench/grade.py`) is exact matching after normalization, with no LLM judge:

| Component | Weight |
|---|---|
| Field accuracy (10 header fields + service lines) | 0.30 |
| Decision | 0.40 |
| Reason codes, F1 | 0.20 |
| Policy citations, F1 | 0.10 |

**Exact** means the decision and the full set of reasons are both right. That's the number that matters for real use.

## Baseline: OCR + regex + rules (no LLM)

The repo includes one completed run, in `results/runs/`. The baseline runs Tesseract, pulls fields out with regular expressions, and applies the policy as if-statements. Its judgment is perfect by construction, since the rules are the policy, so every point it loses is a reading error. That makes it a floor any LLM agent should beat.

| Agent / input | Score | Exact | Decision | Fields | Reasons F1 |
|---|---|---|---|---|---|
| Rules + Tesseract / ocr | 0.753 | 45% | 76% | 83% | 0.67 |

What the run log shows:

- **The rotated RECEIVED stamp defeats OCR.** The received date was missed on 54 of 96 claims, so the baseline caught only a third of timely filing denials.
- **Dropped characters turn into false problems.** OCR lost diagnosis codes or charges on clean claims, and the rules then flagged them, so half the clean claims got pended instead of paid.
- **Scan quality is most of the story.** Exact accuracy falls from 75% on easy scans to 22% on hard ones, with the same rules and the same content.

LLM agents run with the same commands (see "Run it"), and `python -m claimbench.report` puts every run side by side in `results/LEADERBOARD.md`.

## Design decisions

**Synthetic, with a known answer for every task.** Real claims are protected health information, and real data doesn't come with ground truth anyway. Generating claims from scenarios means every task has exactly one correct answer, and every failure can be traced to a cause.

**The answer key stays out of the agent's reach.** Agents only touch the claim through `Episode.step()`. The answer file is read only at grading time, and `get_fields` is only available in the judgment-only mode, where it's the point.

**No LLM judge.** Every check is an exact comparison after normalizing formats, like `09/25/2026` vs. `2026-09-25` or `$1,150.00` vs. `1150.0`. Scores are reproducible and can't drift with a judge model.

**Separate the reading from the judging.** The same agent can run on the image, on OCR text, or on the true fields. Without that split, a low score doesn't tell you what to fix.

**Realistic traps, not adversarial ones.** An invalid NPI is a one-digit typo on a real enrolled provider, so it looks right and the name matches the registry. Lapsed coverage only shows up when you check eligibility against the date of service. These are the mistakes real claims contain.

## Run it

Requires Python 3.10+ and Tesseract (`brew install tesseract` on macOS).

```bash
pip install -r requirements.txt
pytest -q                                                  # 34 tests

python -m claimbench.run --agent rules                     # baseline, no API key needed

export ANTHROPIC_API_KEY=...
python -m claimbench.run --agent claude --toolset vision   # reads the form image
python -m claimbench.run --agent claude --toolset ocr      # reads OCR text
python -m claimbench.run --agent claude --toolset fields   # judgment only
python -m claimbench.run --agent claude --model claude-haiku-5-5 --toolset vision

python -m claimbench.report                                # writes results/LEADERBOARD.md
```

Use `--limit 10` for a quick first pass; it samples evenly across scenarios. Runs resume where they left off, and tasks that hit an API error are tried again. Set `PRICES_PER_MTOK` (`model=input/output` in USD per million tokens, comma-separated) to add cost per claim to the leaderboard.

To regenerate the dataset, or make a bigger one:

```bash
python -m claimbench.generate --out data/bench --n-per-scenario 12 --seed 7
```

## Adding to it

- **A new agent:** subclass `Agent` in `claimbench/agents/`, drive the episode with `ep.step(tool, args)`, and finish with `submit`.
- **A new scenario:** add a reason code and policy section in `reference.py`, and the condition that creates it in `generate.make_claim`.

## Limitations

- The form is a simplified CMS-1500, with one date of service per claim and the diagnosis written on each line instead of the form's pointer system.
- "Hand-filled" is an oblique font with jitter, not real handwriting.
- The policy is a simplified version of real adjudication rules, with seven checks instead of thousands.
- 96 tasks is enough to compare agents and see failure patterns, but differences of a few points between close runs aren't meaningful.

## Layout

```
claimbench/
  reference.py    Codes, policy text, decision rule
  generate.py     Scenario-based claim generator and NPI check digit
  render.py       Form drawing and scan degradation
  env.py          Episode, tools, toolsets
  grade.py        Deterministic grader
  agents/         Rules + OCR baseline, Claude tool-use agent, oracle
  run.py          Runs an agent over the benchmark
  report.py       Leaderboard and breakdowns
data/bench/       The 96-task benchmark (images, answer keys, registry)
results/          Run logs and leaderboard
```