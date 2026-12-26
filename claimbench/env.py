"""The environment: one claim per episode, a fixed set of tools, a step limit, and a submit action.

Agents interact only through `Episode.step(tool, args)`. The answer key never
leaves the task folder until grading, so an agent can't see it through any tool.

Tool sets (what the agent is allowed to use) decide what's being measured:
  vision   view_document + the lookup tools: read the image directly
  ocr      ocr_document + the lookup tools: read Tesseract's text output
  fields   get_fields + the lookup tools: given the true field values, so only
           judgment is tested. The gap between this and the other two is how
           much of an agent's error comes from reading vs. reasoning.
"""

import json
import re
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from pathlib import Path

from claimbench.generate import npi_is_valid
from claimbench.reference import POLICY_TEXT, policy_sections

LOOKUP_TOOLS = ["check_npi", "lookup_provider", "check_eligibility", "search_policy", "submit"]
TOOLSETS = {
    "vision": ["view_document", *LOOKUP_TOOLS],
    "ocr": ["ocr_document", *LOOKUP_TOOLS],
    "fields": ["get_fields", *LOOKUP_TOOLS],
}

FIELD_PROPS = {
    "patient_name": {"type": "string", "description": "As written, 'LAST, FIRST'"},
    "patient_dob": {"type": "string", "description": "YYYY-MM-DD"},
    "member_id": {"type": "string"},
    "provider_name": {"type": "string"},
    "provider_npi": {"type": "string"},
    "tax_id": {"type": "string"},
    "date_of_service": {"type": "string", "description": "YYYY-MM-DD"},
    "date_received": {"type": "string", "description": "YYYY-MM-DD, from the RECEIVED stamp"},
    "prior_auth": {"type": "string", "description": "Empty string if none"},
    "total_charge": {"type": "number"},
    "lines": {"type": "array", "items": {"type": "object", "properties": {
        "cpt": {"type": "string"}, "icd": {"type": "string", "description": "Empty string if missing"},
        "charge": {"type": "number"}, "units": {"type": "integer"}}}},
}

TOOL_SPECS = {
    "view_document": {"description": "Return the scanned claim form as an image.",
                      "input_schema": {"type": "object", "properties": {}}},
    "ocr_document": {"description": "Return the text of the scanned claim form from OCR (Tesseract). May contain errors.",
                     "input_schema": {"type": "object", "properties": {}}},
    "get_fields": {"description": "Return the claim's field values as JSON.",
                   "input_schema": {"type": "object", "properties": {}}},
    "check_npi": {"description": "Check whether an NPI is well-formed and its check digit is valid.",
                  "input_schema": {"type": "object", "properties": {"npi": {"type": "string"}}, "required": ["npi"]}},
    "lookup_provider": {"description": "Look up an NPI in the plan's enrolled provider registry.",
                        "input_schema": {"type": "object", "properties": {"npi": {"type": "string"}}, "required": ["npi"]}},
    "check_eligibility": {"description": "Check a member's coverage on a date of service.",
                          "input_schema": {"type": "object", "required": ["member_id", "date_of_service"], "properties": {
                              "member_id": {"type": "string"},
                              "date_of_service": {"type": "string", "description": "YYYY-MM-DD"}}}},
    "search_policy": {"description": "Search the plan's adjudication policy. Pass a section number (e.g. '4.1') "
                                     "or keywords. An empty query returns the whole policy.",
                      "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}}},
    "submit": {"description": "Submit the extracted fields and the adjudication decision. Ends the episode.",
               "input_schema": {"type": "object", "required": ["fields", "decision", "reasons", "citations"], "properties": {
                   "fields": {"type": "object", "properties": FIELD_PROPS},
                   "decision": {"type": "string", "enum": ["approve", "deny", "pend"]},
                   "reasons": {"type": "array", "items": {"type": "string"},
                               "description": "Reason codes from the policy, empty if approved"},
                   "citations": {"type": "array", "items": {"type": "string"},
                                 "description": "Policy section numbers supporting the decision"}}}},
}


def tool_specs(toolset: str) -> list[dict]:
    return [{"name": n, **TOOL_SPECS[n]} for n in TOOLSETS[toolset]]


@dataclass
class Task:
    dir: Path
    meta: dict

    @property
    def id(self) -> str:
        return self.meta["task_id"]

    @property
    def image(self) -> Path:
        return self.dir / "claim.jpg"

    def answer(self) -> dict:
        return json.loads((self.dir / "answer.json").read_text())


def load_tasks(root: Path, split: str | None = None) -> list[Task]:
    index = json.loads((root / "index.json").read_text())
    return [Task(root / "tasks" / m["task_id"], m) for m in index if not split or m.get("split", "test") == split]


@lru_cache(maxsize=512)
def ocr_text(image_path: str) -> str:
    import pytesseract
    from PIL import Image

    return pytesseract.image_to_string(Image.open(image_path), config="--psm 4")


@dataclass
class Episode:
    task: Task
    registry: dict
    toolset: str = "vision"
    max_steps: int = 15
    steps: int = 0
    submission: dict | None = None
    trajectory: list = field(default_factory=list)

    @property
    def done(self) -> bool:
        return self.submission is not None or self.steps >= self.max_steps

    def step(self, tool: str, args: dict | None = None) -> dict:
        """Run one tool call. Returns {"type": "text"|"image", ...} and never raises for agent mistakes."""
        args = args or {}
        if self.done:
            return {"type": "text", "text": "Episode is over.", "is_error": True}
        self.steps += 1
        if tool not in TOOLSETS[self.toolset]:
            obs = {"type": "text", "text": f"Tool {tool!r} is not available. Available: {TOOLSETS[self.toolset]}",
                   "is_error": True}
        else:
            try:
                obs = getattr(self, f"_t_{tool}")(**args)
            except TypeError as e:
                obs = {"type": "text", "text": f"Bad arguments for {tool}: {e}", "is_error": True}
        logged = obs if obs["type"] == "text" else {"type": "image", "path": obs["path"]}
        self.trajectory.append({"step": self.steps, "tool": tool, "args": args, "obs": logged})
        return obs

    # --- tools -----------------------------------------------------------------------------------
    def _t_view_document(self) -> dict:
        return {"type": "image", "path": str(self.task.image), "media_type": "image/jpeg"}

    def _t_ocr_document(self) -> dict:
        return {"type": "text", "text": ocr_text(str(self.task.image))}

    def _t_get_fields(self) -> dict:
        return {"type": "text", "text": json.dumps(self.task.answer()["fields"])}

    def _t_check_npi(self, npi: str) -> dict:
        npi = re.sub(r"\D", "", str(npi))
        if len(npi) != 10:
            return {"type": "text", "text": f"NPI {npi!r} is not 10 digits."}
        ok = npi_is_valid(npi)
        return {"type": "text", "text": f"NPI {npi}: check digit {'valid' if ok else 'INVALID'}."}

    def _t_lookup_provider(self, npi: str) -> dict:
        npi = re.sub(r"\D", "", str(npi))
        p = next((p for p in self.registry["providers"] if p["npi"] == npi), None)
        if not p:
            return {"type": "text", "text": f"No enrolled provider with NPI {npi}."}
        return {"type": "text", "text": json.dumps({k: p[k] for k in ("npi", "name", "tax_id", "enrolled")})}

    def _t_check_eligibility(self, member_id: str, date_of_service: str) -> dict:
        mid = re.sub(r"\s", "", str(member_id)).upper()
        m = next((m for m in self.registry["members"] if m["member_id"] == mid), None)
        if not m:
            return {"type": "text", "text": f"No member with ID {mid}."}
        try:
            d = date.fromisoformat(normalize_date(date_of_service))
        except ValueError:
            return {"type": "text", "text": f"Could not read date {date_of_service!r}. Use YYYY-MM-DD.", "is_error": True}
        active = date.fromisoformat(m["coverage_start"]) <= d <= date.fromisoformat(m["coverage_end"])
        return {"type": "text", "text": json.dumps({"member_id": mid, "coverage_start": m["coverage_start"],
                                                    "coverage_end": m["coverage_end"], "date_of_service": d.isoformat(),
                                                    "active_on_date": active})}

    def _t_search_policy(self, query: str = "") -> dict:
        sections = policy_sections()
        q = (query or "").strip()
        if not q:
            return {"type": "text", "text": POLICY_TEXT}
        if q in sections:
            return {"type": "text", "text": sections[q]}
        words = {w for w in re.findall(r"[a-z0-9]+", q.lower()) if len(w) > 2}
        scored = sorted(((sum(w in s.lower() for w in words), k) for k, s in sections.items()), reverse=True)
        hits = [sections[k] for score, k in scored[:2] if score > 0]
        return {"type": "text", "text": "\n\n".join(hits) or "No matching policy section. Try an empty query to see all."}

    def _t_submit(self, fields: dict, decision: str, reasons: list, citations: list) -> dict:
        self.submission = {"fields": fields, "decision": decision, "reasons": reasons, "citations": citations}
        return {"type": "text", "text": "Submitted."}


def normalize_date(s: str) -> str:
    s = str(s).strip()
    for pat, order in ((r"^(\d{4})-(\d{1,2})-(\d{1,2})$", "ymd"), (r"^(\d{1,2})/(\d{1,2})/(\d{4})$", "mdy"),
                       (r"^(\d{1,2})-(\d{1,2})-(\d{4})$", "mdy")):
        m = re.match(pat, s)
        if m:
            a, b, c = (int(x) for x in m.groups())
            y, mo, d = (a, b, c) if order == "ymd" else (c, a, b)
            try:
                return date(y, mo, d).isoformat()
            except ValueError:  # right shape, impossible date (month 13): leave it as written, so it grades as wrong
                return s
    from datetime import datetime
    for fmt in ("%b %d %Y", "%B %d %Y", "%b %d, %Y", "%B %d, %Y"):
        try:
            return datetime.strptime(s.title(), fmt).date().isoformat()
        except ValueError:
            pass
    return s
