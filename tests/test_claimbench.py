import json
import random
import shutil
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from claimbench.agents import OracleAgent, RulesAgent
from claimbench.agents.claude import ClaudeAgent
from claimbench.env import Episode, load_tasks, normalize_date
from claimbench.generate import (SCENARIOS, build_registries, corrupt_npi, generate, make_claim, make_npi,
                                 npi_is_valid)
from claimbench.grade import grade
from claimbench.reference import PRIOR_AUTH_REQUIRED, TIMELY_FILING_DAYS
from claimbench.report import summarize
from claimbench.run import run, sample_tasks


@pytest.fixture(scope="module")
def bench(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("bench")
    generate(root, n_per_scenario=3, seed=3)
    return root


def test_npi_check_digit():
    assert npi_is_valid("1234567893")  # the worked example in the CMS NPI check-digit spec
    assert not npi_is_valid("1234567890")
    rng = random.Random(0)
    for _ in range(50):
        npi = make_npi(rng)
        assert npi_is_valid(npi) and not npi_is_valid(corrupt_npi(npi))


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_each_scenario_produces_its_problem(scenario):
    rng = random.Random(11)
    reg = build_registries(rng)
    enrolled = {p["npi"] for p in reg["providers"]}
    for k in range(20):
        meta, ans = make_claim(rng, reg, scenario, "easy", k)
        f = ans["fields"]
        gap = (date.fromisoformat(f["date_received"]) - date.fromisoformat(f["date_of_service"])).days
        line_sum = round(sum(ln["charge"] for ln in f["lines"]), 2)
        assert (gap > TIMELY_FILING_DAYS) == (scenario == "timely_filing")
        assert npi_is_valid(f["provider_npi"]) == (scenario != "invalid_npi")
        assert (f["provider_npi"] in enrolled) == (scenario not in ("invalid_npi", "provider_not_enrolled"))
        assert (line_sum != f["total_charge"]) == (scenario == "total_mismatch")
        assert any(not ln["icd"] for ln in f["lines"]) == (scenario == "missing_diagnosis")
        needs_pa = any(ln["cpt"] in PRIOR_AUTH_REQUIRED for ln in f["lines"])
        assert (needs_pa and not f["prior_auth"]) == (scenario == "missing_prior_auth")
        assert ans["decision"] == ("approve" if scenario == "clean" else ans["decision"])
        assert ans["reasons"] == ([] if scenario == "clean" else [scenario])


def test_generation_is_deterministic(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    generate(a, 2, seed=5, render_images=False)
    generate(b, 2, seed=5, render_images=False)
    for t in json.loads((a / "index.json").read_text()):
        tid = t["task_id"]
        assert (a / "tasks" / tid / "answer.json").read_text() == (b / "tasks" / tid / "answer.json").read_text()


def test_oracle_scores_perfectly(bench):
    reg = json.loads((bench / "registry.json").read_text())
    for task in load_tasks(bench):
        ep = Episode(task, reg, toolset="fields")
        OracleAgent().run(ep)
        g = grade(ep.submission, task.answer())
        assert g["score"] == 1.0 and g["exact"]


def test_grader_partial_credit_and_normalization(bench):
    task = load_tasks(bench)[0]
    ans = task.answer()
    sub = json.loads(json.dumps(ans))
    f = sub["fields"]
    f["date_of_service"] = date.fromisoformat(f["date_of_service"]).strftime("%m/%d/%Y")  # format differences are fine
    f["patient_name"] = f["patient_name"].upper()
    f["total_charge"] = f"${f['total_charge']:,.2f}"
    assert grade(sub, ans)["score"] == 1.0
    sub["decision"] = "pend" if ans["decision"] != "pend" else "deny"
    sub["fields"]["member_id"] = "HHP000000000"
    g = grade(sub, ans)
    assert g["decision"] == 0 and "member_id" in g["field_errors"] and 0 < g["score"] < 0.7
    assert grade(None, ans)["score"] == 0


def test_tools_and_limits(bench):
    reg = json.loads((bench / "registry.json").read_text())
    task = load_tasks(bench)[0]
    ep = Episode(task, reg, toolset="ocr", max_steps=4)
    assert ep.step("view_document")["is_error"]  # not in the OCR toolset
    p = reg["providers"][0]
    assert p["name"] in ep.step("lookup_provider", {"npi": p["npi"]})["text"]
    assert "INVALID" in ep.step("check_npi", {"npi": corrupt_npi(p["npi"])})["text"]
    assert "Timely filing" in ep.step("search_policy", {"query": "4.1"})["text"]
    assert ep.done and ep.submission is None  # out of steps without submitting
    assert ep.step("submit", {})["is_error"]


def test_eligibility_by_date(bench):
    reg = json.loads((bench / "registry.json").read_text())
    m = next(m for m in reg["members"] if m["coverage_end"] < "2027")
    ep = Episode(load_tasks(bench)[0], reg, toolset="fields")
    after_end = json.loads(ep.step("check_eligibility", {"member_id": m["member_id"], "date_of_service": "12/31/2026"})["text"])
    on_start = json.loads(ep.step("check_eligibility", {"member_id": m["member_id"], "date_of_service": m["coverage_start"]})["text"])
    assert after_end["active_on_date"] is False and on_start["active_on_date"] is True


def test_normalize_date_formats():
    assert normalize_date("03/04/2026") == normalize_date("2026-03-04") == normalize_date("MAR 04 2026") == "2026-03-04"


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")
def test_rules_baseline_reads_easy_claims(bench):
    reg = json.loads((bench / "registry.json").read_text())
    easy = [t for t in load_tasks(bench) if t.meta["difficulty"] == "easy"]
    scores = []
    for task in easy:
        ep = Episode(task, reg, toolset="ocr")
        RulesAgent().run(ep)
        scores.append(grade(ep.submission, task.answer())["fields"])
    assert sum(scores) / len(scores) > 0.7


class FakeClient:
    """Plays a scripted model: view the form, then submit the answer key."""

    def __init__(self, answer):
        self.answer, self.requests = answer, []
        self.messages = self

    def create(self, **kw):
        self.requests.append({**kw, "messages": list(kw["messages"])})  # snapshot; the agent keeps appending
        u = SimpleNamespace(input_tokens=1500, output_tokens=200)
        if len(self.requests) == 1:
            return SimpleNamespace(content=[SimpleNamespace(type="tool_use", id="t1", name="view_document", input={})], usage=u)
        a = self.answer
        sub = {"fields": a["fields"], "decision": a["decision"], "reasons": a["reasons"], "citations": a["citations"]}
        return SimpleNamespace(content=[SimpleNamespace(type="tool_use", id="t2", name="submit", input=sub)], usage=u)


def test_claude_agent_loop_sends_image_and_submits(bench):
    reg = json.loads((bench / "registry.json").read_text())
    task = load_tasks(bench)[0]
    client = FakeClient(task.answer())
    agent = ClaudeAgent(model="test-model", client=client)
    ep = Episode(task, reg, toolset="vision")
    agent.run(ep)
    assert grade(ep.submission, task.answer())["score"] == 1.0
    image_block = client.requests[1]["messages"][-1]["content"][0]["content"][0]
    assert image_block["type"] == "image" and image_block["source"]["media_type"] == "image/jpeg"
    assert agent.usage()["calls"] == 2 and agent.usage()["input_tokens"] == 3000
    for req in client.requests:  # current Claude models reject sampling parameters with a 400
        assert not {"temperature", "top_p", "top_k"} & set(req)
        assert req["max_tokens"] >= 16000  # thinking counts toward the limit


@pytest.mark.parametrize("bad", ["2026-13-45", "13/45/2026", "2026-02-30"])
def test_impossible_date_is_wrong_not_a_crash(bench, bad):
    assert normalize_date(bad) == bad
    task = load_tasks(bench)[0]
    sub = task.answer()
    sub["fields"]["date_of_service"] = bad
    assert grade(sub, task.answer())["field_errors"] == ["date_of_service"]
    ep = Episode(task, json.loads((bench / "registry.json").read_text()), toolset="fields")
    obs = ep.step("check_eligibility", {"member_id": task.answer()["fields"]["member_id"], "date_of_service": bad})
    assert obs["is_error"]


@pytest.mark.parametrize("lines", [["x"], "x", 5, [None], [["99213"]], {"cpt": "99213"}, [{"units": [1]}],
                                   [{"units": "inf"}], [{"charge": {}}]])
def test_malformed_lines_score_zero_for_lines(bench, lines):
    task = load_tasks(bench)[0]
    sub = task.answer()
    sub["fields"]["lines"] = lines
    g = grade(sub, task.answer())
    assert g["field_errors"] == ["lines"] and g["fields"] == round(10 / 11, 4)


def test_malformed_submission_is_graded(bench):
    task = next(t for t in load_tasks(bench) if t.meta["scenario"] == "timely_filing")
    for junk in ("x", 5, ["x"], [{"a": 1}], None):
        g = grade({"fields": junk, "decision": junk, "reasons": junk, "citations": junk}, task.answer())
        # a claim with no prior auth still matches a missing one; nothing else earns credit
        assert set(g["field_errors"]) >= {"member_id", "date_of_service", "lines"}
        assert g["decision"] == g["reasons"] == g["citations"] == 0 and not g["exact"]
    # an extra junk line lowers the score instead of being ignored
    sub = task.answer()
    sub["fields"]["lines"].append("junk")
    assert grade(sub, task.answer())["field_errors"] == ["lines"]


def test_exact_ignores_reason_code_case(bench):
    task = next(t for t in load_tasks(bench) if t.meta["scenario"] == "timely_filing")
    sub = task.answer()
    sub["reasons"] = [f" {r.upper()} " for r in sub["reasons"]]
    g = grade(sub, task.answer())
    assert g["reasons"] == 1.0 and g["exact"]
    sub["reasons"].append("invalid_npi")
    assert not grade(sub, task.answer())["exact"]


def test_limit_samples_across_scenarios():
    tasks = load_tasks(Path(__file__).parent.parent / "data" / "bench")
    ten = sample_tasks(tasks, 10)
    assert len(ten) == 10
    assert {t.meta["scenario"] for t in ten} == set(SCENARIOS)
    assert {t.meta["difficulty"] for t in ten} == {"easy", "medium", "hard"}
    assert sample_tasks(tasks, 20)[:10] == ten  # raising the limit keeps the tasks already done
    assert sample_tasks(tasks, None) == tasks
    everything = sample_tasks(tasks, 1000)
    assert len(everything) == len(tasks) and {t.id for t in everything} == {t.id for t in tasks}


class FlakyAgent(OracleAgent):
    """Fails on chosen tasks, like an API outage."""

    def __init__(self, failing):
        self.failing, self.ran = set(failing), []

    def run(self, ep):
        self.ran.append(ep.task.id)
        if ep.task.id in self.failing:
            raise RuntimeError("overloaded")
        super().run(ep)


def test_rerun_retries_errors_and_keeps_finished_tasks(bench, tmp_path):
    ids = [t.id for t in sample_tasks(load_tasks(bench), 3)]
    out = run(FlakyAgent(ids[:2]), bench, "fields", tmp_path, limit=3)
    rows = [json.loads(ln) for ln in out.read_text().splitlines()]
    assert [bool(r["error"]) for r in rows] == [True, True, False]

    second = FlakyAgent([ids[1]])
    run(second, bench, "fields", tmp_path, limit=3)
    assert second.ran == ids[:2]  # the finished task isn't run again
    rows = {r["task_id"]: r for r in map(json.loads, out.read_text().splitlines())}
    assert len(out.read_text().splitlines()) == len(rows) == 3  # retries replace rows, not duplicate them
    assert rows[ids[0]]["score"] == 1.0 and rows[ids[1]]["error"] and rows[ids[2]]["score"] == 1.0


def test_cost_uses_each_models_own_price(bench, tmp_path, monkeypatch):
    rows = [json.loads(ln) for ln in run(OracleAgent(), bench, "fields", tmp_path, limit=2).read_text().splitlines()]

    def cost(model):
        usage = {"input_tokens": 1_000_000, "output_tokens": 100_000}
        return summarize([{**r, "model": model, "usage": usage} for r in rows])["avg_cost_usd"]

    monkeypatch.setenv("PRICES_PER_MTOK", "model-a=2/10, model-b=0.10/0.50")
    assert cost("model-a") == pytest.approx(3.0) and cost("model-b") == pytest.approx(0.15)
    assert cost("unpriced") is None
    monkeypatch.setenv("PRICES_PER_MTOK", "model-a=2")
    with pytest.raises(ValueError, match="model=input/output"):
        cost("model-a")
