"""Generate synthetic claims with known answers.

Each claim is built from one scenario (clean, or one specific problem). The
scenario decides the answer key, so every task has exactly one correct decision
and set of reasons. Hard tasks sometimes stack a second, pend-level problem on
top of a deny-level one, which tests whether an agent lists every reason or
stops at the first.

    python -m claimbench.generate --out data/bench --n-per-scenario 15 --seed 7
"""

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path

from claimbench.reference import (DIAGNOSES, PRIOR_AUTH_REQUIRED, PROCEDURES, REASONS, TIMELY_FILING_DAYS,
                                  VISIT_PATTERNS, decide)

SCENARIOS = ["clean", *REASONS]
DIFFICULTIES = ["easy", "medium", "hard"]
BASE_DATE = date(2026, 11, 30)  # latest possible received date in the generated set

FIRST = ["Maria", "James", "Aisha", "Wei", "Daniel", "Priya", "Carlos", "Emily", "Kwame", "Sofia", "Ethan",
         "Hannah", "Luis", "Grace", "Omar", "Chloe", "Ravi", "Nora", "Samuel", "Leah", "Mateo", "Zoe"]
LAST = ["Alvarez", "Brennan", "Chen", "Dimitrov", "Esposito", "Fischer", "Gupta", "Hollis", "Ibrahim",
        "Jansen", "Kowalski", "Lindqvist", "Moreau", "Nakamura", "Okafor", "Pereira", "Quinn", "Romero",
        "Sato", "Thornton", "Underwood", "Vasquez", "Whitaker", "Yilmaz"]
PRACTICE_A = ["Maple Grove", "Riverside", "Cedar Point", "Lakeview", "North Hills", "Summit", "Willow Creek",
              "Harbor", "Prairie", "Stonebridge", "Oak Park", "Bayside"]
PRACTICE_B = ["Family Medicine", "Internal Medicine", "Imaging Center", "Primary Care", "Medical Group",
              "Health Clinic", "Physical Therapy", "Diagnostic Imaging"]


def luhn_check_digit(npi9: str) -> str:
    """NPI check digit: Luhn over '80840' + the first nine digits (CMS NPI standard)."""
    digits = [int(d) for d in "80840" + npi9]
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 0:  # positions that get doubled once the check digit is appended
            d *= 2
            d = d - 9 if d > 9 else d
        total += d
    return str((10 - total % 10) % 10)


def npi_is_valid(npi: str) -> bool:
    return len(npi) == 10 and npi.isdigit() and luhn_check_digit(npi[:9]) == npi[9]


def make_npi(rng: random.Random) -> str:
    base = str(rng.choice([1, 2])) + "".join(str(rng.randint(0, 9)) for _ in range(8))
    return base + luhn_check_digit(base)


def corrupt_npi(npi: str) -> str:
    """A one-digit typo in the check digit, so the NPI looks right but fails validation."""
    return npi[:9] + str((int(npi[9]) + 3) % 10)


def build_registries(rng: random.Random, n_providers: int = 24, n_members: int = 80) -> dict:
    providers, used = [], set()
    while len(providers) < n_providers:
        name = f"{rng.choice(PRACTICE_A)} {rng.choice(PRACTICE_B)}"
        if name in used:
            continue
        used.add(name)
        providers.append({"npi": make_npi(rng), "name": name,
                          "tax_id": f"{rng.randint(10, 99)}-{rng.randint(1000000, 9999999)}", "enrolled": True})
    members = []
    for i in range(n_members):
        start = BASE_DATE - timedelta(days=rng.randint(400, 1500))
        # A third of members have coverage that already ended, so eligibility has to be checked by date.
        end = BASE_DATE - timedelta(days=rng.randint(60, 300)) if i % 3 == 0 else date(2027, 12, 31)
        dob = date(rng.randint(1945, 2004), rng.randint(1, 12), rng.randint(1, 28))
        members.append({"member_id": f"HHP{rng.randint(100000000, 999999999)}",
                        "name": f"{rng.choice(LAST)}, {rng.choice(FIRST)}", "dob": dob.isoformat(),
                        "coverage_start": start.isoformat(), "coverage_end": end.isoformat()})
    return {"providers": providers, "members": members}


def _active(m: dict, d: date) -> bool:
    return date.fromisoformat(m["coverage_start"]) <= d <= date.fromisoformat(m["coverage_end"])


def make_claim(rng: random.Random, reg: dict, scenario: str, difficulty: str, idx: int) -> tuple[dict, dict]:
    reasons = [] if scenario == "clean" else [scenario]
    # Hard tasks sometimes carry a second, pend-level problem on top of a deny-level one.
    if difficulty == "hard" and REASONS.get(scenario, ("",))[0] == "deny" and rng.random() < 0.4:
        reasons.append(rng.choice(["missing_diagnosis", "total_mismatch"]))

    if "missing_prior_auth" in reasons:
        pattern = rng.choice([p for p in VISIT_PATTERNS if PRIOR_AUTH_REQUIRED & set(p[0])])
    else:
        pattern = rng.choice(VISIT_PATTERNS)
    cpts, dxs = pattern

    received = BASE_DATE - timedelta(days=rng.randint(0, 25))
    if "timely_filing" in reasons:
        dos = received - timedelta(days=rng.randint(TIMELY_FILING_DAYS + 1, TIMELY_FILING_DAYS + 120))
    else:
        dos = received - timedelta(days=rng.randint(3, TIMELY_FILING_DAYS))

    eligible = [m for m in reg["members"] if _active(m, dos)]
    ineligible = [m for m in reg["members"] if not _active(m, dos)]
    member = rng.choice(ineligible if "member_not_eligible" in reasons else eligible)

    provider = dict(rng.choice(reg["providers"]))
    if "invalid_npi" in reasons:
        provider["npi"] = corrupt_npi(provider["npi"])
    elif "provider_not_enrolled" in reasons:
        enrolled = {p["npi"] for p in reg["providers"]}
        npi = make_npi(rng)
        while npi in enrolled:
            npi = make_npi(rng)
        provider = {"npi": npi, "name": f"{rng.choice(PRACTICE_A)} {rng.choice(PRACTICE_B)}",
                    "tax_id": f"{rng.randint(10, 99)}-{rng.randint(1000000, 9999999)}"}

    lines = []
    for cpt in cpts:
        units = 2 if cpt == "97110" and rng.random() < 0.5 else 1
        lines.append({"cpt": cpt, "icd": rng.choice(dxs), "units": units,
                      "charge": round(PROCEDURES[cpt][1] * units, 2)})
    if "missing_diagnosis" in reasons:
        rng.choice(lines)["icd"] = ""
    total = round(sum(ln["charge"] for ln in lines), 2)
    if "total_mismatch" in reasons:
        total = round(total + rng.choice([10, 25, 50, 100, -15, -30]), 2)

    needs_pa = bool(PRIOR_AUTH_REQUIRED & set(cpts))
    prior_auth = "" if "missing_prior_auth" in reasons or not needs_pa else f"PA{rng.randint(1000000, 9999999)}"

    fields = {
        "patient_name": member["name"], "patient_dob": member["dob"], "member_id": member["member_id"],
        "provider_name": provider["name"], "provider_npi": provider["npi"], "tax_id": provider["tax_id"],
        "date_of_service": dos.isoformat(), "date_received": received.isoformat(),
        "prior_auth": prior_auth, "total_charge": total, "lines": lines,
    }
    answer = {"fields": fields, "decision": decide(reasons), "reasons": sorted(reasons),
              "citations": sorted({REASONS[r][1] for r in reasons})}
    meta = {"task_id": f"CB-{idx:04d}", "scenario": scenario, "difficulty": difficulty,
            "issues": sorted(reasons)}
    return meta, answer


def generate(out: Path, n_per_scenario: int, seed: int, render_images: bool = True) -> list[dict]:
    from claimbench.render import render_claim

    rng = random.Random(seed)
    out.mkdir(parents=True, exist_ok=True)
    reg = build_registries(rng)
    (out / "registry.json").write_text(json.dumps(reg, indent=1))
    index, idx = [], 0
    for scenario in SCENARIOS:
        for k in range(n_per_scenario):
            difficulty = DIFFICULTIES[k % 3]
            idx += 1
            meta, answer = make_claim(rng, reg, scenario, difficulty, idx)
            tdir = out / "tasks" / meta["task_id"]
            tdir.mkdir(parents=True, exist_ok=True)
            if render_images:
                render_claim(answer["fields"], difficulty, rng.randint(0, 2**31), tdir / "claim.jpg")
            (tdir / "answer.json").write_text(json.dumps(answer, indent=1))
            (tdir / "meta.json").write_text(json.dumps(meta, indent=1))
            index.append(meta)
    (out / "index.json").write_text(json.dumps(index, indent=1))
    return index


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/bench")
    ap.add_argument("--n-per-scenario", type=int, default=15)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    index = generate(Path(args.out), args.n_per_scenario, args.seed)
    print(f"wrote {len(index)} tasks to {args.out}")


if __name__ == "__main__":
    main()
