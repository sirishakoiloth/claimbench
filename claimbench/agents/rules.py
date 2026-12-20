"""Baseline with no LLM: Tesseract OCR, regex field extraction, and the policy written as if-statements.

Its judgment is perfect by construction, since the rules are the policy. So every
point it loses comes from reading the document. That makes it a useful floor:
an LLM agent should at least read better than regex over OCR.
"""

import re
from collections import Counter
from datetime import date

from claimbench.agents.base import Agent
from claimbench.env import Episode, normalize_date
from claimbench.reference import PRIOR_AUTH_REQUIRED, PROCEDURES, REASONS, TIMELY_FILING_DAYS, decide

MONEY = r"(?<![A-Z\d.,])\d{1,3}(?:,\d{3})*\.\d{2}(?!\d)"  # not the "54.50" inside ICD code M54.50
MDY = r"(\d{2})/(\d{2})/(\d{4})"
ICD = r"\b([A-Z]\d{2}(?:\.\d{1,2})?)\b"
MONTHS = "JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC"


def parse_ocr(text: str) -> dict:
    up = text.upper()
    f: dict = {}

    m = re.search(r"HHP\s*([\d\s]{9,12})", up)
    f["member_id"] = "HHP" + re.sub(r"\D", "", m.group(1))[:9] if m else ""
    m = re.search(r"\bPA\s*(\d{7})\b", up)
    f["prior_auth"] = "PA" + m.group(1) if m else ""

    dates = [(normalize_date(f"{a}/{b}/{c}"), int(c)) for a, b, c in re.findall(MDY, up)]
    old = [d for d, y in dates if y < 2015]
    recent = Counter(d for d, y in dates if y >= 2015)
    f["patient_dob"] = old[0] if old else ""
    f["date_of_service"] = recent.most_common(1)[0][0] if recent else ""
    m = re.search(rf"\b({MONTHS})[A-Z]*\s+(\d{{1,2}})\s+(\d{{4}})", up)
    f["date_received"] = normalize_date(f"{m.group(1)} {m.group(2)} {m.group(3)}") if m else ""

    m = re.search(r"\b(\d{2}-\d{7})\b", up)
    f["tax_id"] = m.group(1) if m else ""
    npis = re.findall(r"(?<!\d)(\d{10})(?!\d)", up)
    f["provider_npi"] = npis[-1] if npis else ""

    f["patient_name"] = ""
    for ln in up.splitlines():  # "LAST, FIRST" on its own, skipping the form's header line
        m = re.search(r"\b([A-Z][A-Z'\-]+),\s*([A-Z][A-Z'\-]+)\b", ln)
        if m and "DOCUMENT" not in ln and "LAST, FIRST" not in ln:
            f["patient_name"] = f"{m.group(1)}, {m.group(2)}"
            break

    f["provider_name"] = ""
    lines = [ln.strip(" |[]:;") for ln in up.splitlines()]
    for i, ln in enumerate(lines):
        if "PROVIDER INFO" in ln:
            for cand in lines[i + 1:i + 4]:
                cand = re.sub(r"[^A-Z \-']", "", cand).strip()
                if len(cand.split()) >= 2 and "NPI" not in cand:
                    f["provider_name"] = cand
                    break
            break

    service, line_money = [], set()
    for ln in lines:
        cpt = next((c for c in re.findall(r"\b(\d{5})\b", ln) if c in PROCEDURES), None)
        if not cpt or not re.search(MDY, ln):
            continue
        after = ln.split(cpt, 1)[1]
        icd = re.search(ICD, after)
        money = re.findall(MONEY, after)
        tail = after.split(money[-1], 1)[1] if money else ""
        units = re.search(r"\b(\d)\b", tail)
        charge = float(money[0].replace(",", "")) if money else 0.0
        if money:
            line_money.add(money[0])
        service.append({"cpt": cpt, "icd": icd.group(1) if icd else "", "charge": charge,
                        "units": int(units.group(1)) if units else 1})
    f["lines"] = service

    others = [x for x in re.findall(MONEY, up) if x not in line_money]
    f["total_charge"] = float(others[-1].replace(",", "")) if others else round(sum(s["charge"] for s in service), 2)
    return f


class RulesAgent(Agent):
    name = "rules-ocr"
    model = "tesseract"

    def run(self, ep: Episode) -> None:
        f = parse_ocr(ep.step("ocr_document")["text"])
        reasons = []
        if "INVALID" in ep.step("check_npi", {"npi": f["provider_npi"]})["text"] or len(f["provider_npi"]) != 10:
            reasons.append("invalid_npi")
        elif "No enrolled provider" in ep.step("lookup_provider", {"npi": f["provider_npi"]})["text"]:
            reasons.append("provider_not_enrolled")
        if f["member_id"] and f["date_of_service"]:
            if '"active_on_date": false' in ep.step("check_eligibility", {"member_id": f["member_id"],
                                                                         "date_of_service": f["date_of_service"]})["text"]:
                reasons.append("member_not_eligible")
        try:
            gap = (date.fromisoformat(f["date_received"]) - date.fromisoformat(f["date_of_service"])).days
            if gap > TIMELY_FILING_DAYS:
                reasons.append("timely_filing")
        except ValueError:
            pass
        if any(s["cpt"] in PRIOR_AUTH_REQUIRED for s in f["lines"]) and not f["prior_auth"]:
            reasons.append("missing_prior_auth")
        if any(not s["icd"] for s in f["lines"]):
            reasons.append("missing_diagnosis")
        if abs(sum(s["charge"] for s in f["lines"]) - f["total_charge"]) > 0.005:
            reasons.append("total_mismatch")
        ep.step("submit", {"fields": f, "decision": decide(reasons), "reasons": sorted(reasons),
                           "citations": sorted({REASONS[r][1] for r in reasons})})
