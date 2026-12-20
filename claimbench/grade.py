"""Deterministic grading. No LLM judge: every check is exact after normalization.

Score per task (0 to 1):
  0.30  field accuracy   11 items: 10 header fields + the service lines as a group
  0.40  decision          approve / deny / pend, exact
  0.20  reasons F1        reason codes vs. the answer key
  0.10  citations F1      policy sections vs. the answer key

"Exact" means the decision and the full set of reasons are both right, which is
the bar a claims examiner would be held to.
"""

import re
from collections import Counter

from claimbench.env import normalize_date

SCALAR_FIELDS = ["patient_name", "patient_dob", "member_id", "provider_name", "provider_npi", "tax_id",
                 "date_of_service", "date_received", "prior_auth", "total_charge"]
WEIGHTS = {"fields": 0.30, "decision": 0.40, "reasons": 0.20, "citations": 0.10}


def _norm(field: str, v) -> str:
    if v is None:
        return ""
    if field in ("patient_dob", "date_of_service", "date_received"):
        return normalize_date(v)
    if field in ("total_charge", "charge"):
        try:
            return f"{float(str(v).replace(',', '').replace('$', '')):.2f}"
        except ValueError:
            return str(v)
    if field in ("patient_name", "provider_name"):
        return re.sub(r"\s+", " ", re.sub(r"\s*,\s*", ", ", str(v).strip().upper()))
    if field == "units":
        try:
            return str(int(float(v)))
        except ValueError:
            return str(v)
    return re.sub(r"[\s\-]", "", str(v).upper()) if field in ("provider_npi", "member_id", "prior_auth", "cpt", "icd") \
        else str(v).strip().upper()


def _line_key(ln: dict) -> tuple:
    return tuple(_norm(k, ln.get(k)) for k in ("cpt", "icd", "charge", "units"))


def f1(pred: list, gold: list) -> float:
    p, g = set(map(str, pred or [])), set(map(str, gold or []))
    if not p and not g:
        return 1.0
    tp = len(p & g)
    return 0.0 if tp == 0 else 2 * tp / (len(p) + len(g))


def grade(submission: dict | None, answer: dict) -> dict:
    if not submission:
        return {"score": 0.0, "exact": False, "submitted": False, "fields": 0.0, "decision": 0.0,
                "reasons": 0.0, "citations": 0.0, "field_errors": SCALAR_FIELDS + ["lines"]}
    pf, gf = submission.get("fields") or {}, answer["fields"]
    errors = [f for f in SCALAR_FIELDS if _norm(f, pf.get(f)) != _norm(f, gf.get(f))]
    pl, gl = Counter(map(_line_key, pf.get("lines") or [])), Counter(map(_line_key, gf["lines"]))
    lines_score = sum((pl & gl).values()) / max(sum(pl.values()), sum(gl.values()))
    if lines_score < 1:
        errors.append("lines")
    fields = (len(SCALAR_FIELDS) - len([e for e in errors if e != "lines"]) + lines_score) / (len(SCALAR_FIELDS) + 1)

    decision = float(str(submission.get("decision", "")).lower() == answer["decision"])
    reasons = f1([str(r).lower() for r in submission.get("reasons") or []], answer["reasons"])
    citations = f1([str(c).strip().lstrip("§") for c in submission.get("citations") or []], answer["citations"])
    parts = {"fields": fields, "decision": decision, "reasons": reasons, "citations": citations}
    return {"score": round(sum(WEIGHTS[k] * v for k, v in parts.items()), 4),
            "exact": bool(decision and set(submission.get("reasons") or []) == set(answer["reasons"])),
            "submitted": True, **{k: round(v, 4) for k, v in parts.items()}, "field_errors": errors}
