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
